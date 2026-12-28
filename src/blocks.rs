use crate::fourier::{C, Fft2, Spectrum, V, Work, even_fast_size};
use crate::grid::{Grid, Pixel};
use crate::parallel::each;

const CACHED: usize = 640 * 640;
const UNCACHED_COST: f64 = 1.3;

pub enum Filter {
    Complex(Spectrum),
    Real(Vec<V>),
}

pub struct Blocks {
    ny: usize,
    nx: usize,
    threads: usize,
    pub fft: Fft2,
    step: (usize, usize),
    lead: usize,
}

struct Tile<'a, Q> {
    y: usize,
    x: usize,
    rows: Vec<&'a mut [Q]>,
}

impl Blocks {
    pub fn new(threads: usize, ny: usize, nx: usize, reach: usize) -> Blocks {
        let cost = |n0: usize, n1: usize, blocks: usize| {
            let pixels = (n0 * n1) as f64;
            let slow = if n0 * n1 > CACHED { UNCACHED_COST } else { 1.0 };
            blocks.div_ceil(threads) as f64 * pixels * pixels.log2() * slow
        };
        let whole = (even_fast_size(ny + reach), even_fast_size(nx + reach));
        let mut least = cost(whole.0, whole.1, 1);
        let mut best = (whole, (ny, nx), 0);
        let mut side = even_fast_size(4 * reach + 32);
        while side < whole.0.max(whole.1) {
            let step = side - 2 * reach;
            let cost = cost(side, side, ny.div_ceil(step) * nx.div_ceil(step));
            if cost < least {
                least = cost;
                best = ((side, side), (step, step), reach);
            }
            side = even_fast_size(side + 1);
        }
        let (grid, step, lead) = best;
        Blocks {
            ny,
            nx,
            threads,
            fft: Fft2::new(grid.0, grid.1),
            step,
            lead,
        }
    }

    pub fn whole(threads: usize, ny: usize, nx: usize, pad: usize) -> Blocks {
        Blocks {
            ny,
            nx,
            threads,
            fft: Fft2::new(even_fast_size(ny + pad), even_fast_size(nx + pad)),
            step: (ny, nx),
            lead: 0,
        }
    }

    pub fn convolve<P: Pixel, Q: Pixel>(&self, parts: &[(&Grid<P>, &Filter)]) -> Grid<Q> {
        if self.step == (self.ny, self.nx) && self.threads > 1 {
            return self.convolve_at_once(parts);
        }
        let mut out = Grid::filled(self.ny, self.nx, Q::from_value(0.0));
        let mut tiles: Vec<Tile<Q>> = Vec::new();
        for (i, band) in out.data.chunks_mut(self.step.0 * self.nx).enumerate() {
            let first = tiles.len();
            for x in (0..self.nx).step_by(self.step.1) {
                tiles.push(Tile {
                    y: i * self.step.0,
                    x,
                    rows: Vec::new(),
                });
            }
            for row in band.chunks_exact_mut(self.nx) {
                for (j, part) in row.chunks_mut(self.step.1).enumerate() {
                    tiles[first + j].rows.push(part);
                }
            }
        }
        each(
            self.threads,
            tiles,
            || (self.fft.work(), Vec::new(), Vec::new()),
            |(work, sum, part): &mut (Work, Spectrum, Spectrum), _, mut tile| {
                let mut empty = true;
                for (image, filter) in parts {
                    if empty {
                        if self.block(image, tile.y, tile.x, sum, work) {
                            multiply(sum, filter);
                            empty = false;
                        }
                    } else if self.block(image, tile.y, tile.x, part, work) {
                        multiply(part, filter);
                        add(sum, part);
                    }
                }
                if empty {
                    return;
                }
                let lead = self.lead;
                self.fft.inverse_rows(sum, work, |y, row| {
                    if y >= lead && y - lead < tile.rows.len() {
                        let out = &mut tile.rows[y - lead];
                        for (out, v) in out.iter_mut().zip(&row[lead..]) {
                            *out = Q::from_value(*v);
                        }
                    }
                });
            },
        );
        out
    }

    fn convolve_at_once<P: Pixel, Q: Pixel>(&self, parts: &[(&Grid<P>, &Filter)]) -> Grid<Q> {
        let mut sum: Spectrum = Vec::new();
        for (image, filter) in parts {
            let mut part = self.fft.forward(self.threads, |y, row| {
                if y >= image.ny {
                    return false;
                }
                for (r, v) in row.iter_mut().zip(image.row(y)) {
                    *r = v.value();
                }
                row[image.nx..].fill(0.0);
                true
            });
            multiply(&mut part, filter);
            if sum.is_empty() {
                sum = part;
            } else {
                add(&mut sum, &part);
            }
        }
        let image = self.fft.inverse(self.threads, sum);
        let mut out = Grid::filled(self.ny, self.nx, Q::from_value(0.0));
        for y in 0..self.ny {
            for (out, v) in out.row_mut(y).iter_mut().zip(image.row(y)) {
                *out = Q::from_value(*v);
            }
        }
        out
    }

    fn block<P: Pixel>(
        &self,
        image: &Grid<P>,
        y: usize,
        x: usize,
        spectrum: &mut Spectrum,
        work: &mut Work,
    ) -> bool {
        let (first_y, first_x) = (y.saturating_sub(self.lead), x.saturating_sub(self.lead));
        let last_y = (y + self.fft.n0 - self.lead).min(self.ny);
        let last_x = (x + self.fft.n1 - self.lead).min(self.nx);
        let (top, left) = (first_y + self.lead - y, first_x + self.lead - x);
        let is_lit = |y: usize| {
            let row = &image.row(y)[first_x..last_x];
            row.iter().any(|v| v.value() != 0.0)
        };
        if !(first_y..last_y).any(is_lit) {
            return false;
        }
        self.fft.forward_rows(spectrum, work, |y, row| {
            if y < top || y - top >= last_y - first_y {
                return false;
            }
            let from = &image.row(first_y + y - top)[first_x..last_x];
            let (before, rest) = row.split_at_mut(left);
            let (here, after) = rest.split_at_mut(from.len());
            before.fill(0.0);
            after.fill(0.0);
            for (r, v) in here.iter_mut().zip(from) {
                *r = v.value();
            }
            true
        });
        true
    }
}

pub fn multiply(spectrum: &mut [C], filter: &Filter) {
    match filter {
        Filter::Complex(filter) => {
            for (v, f) in spectrum.iter_mut().zip(filter) {
                *v = v.times(*f).swapped();
            }
        }
        Filter::Real(filter) => {
            for (v, f) in spectrum.iter_mut().zip(filter) {
                *v = v.scaled(*f).swapped();
            }
        }
    }
}

fn add(sum: &mut [C], part: &[C]) {
    for (s, v) in sum.iter_mut().zip(part) {
        *s = s.plus(*v);
    }
}
