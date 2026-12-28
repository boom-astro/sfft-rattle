use std::simd::StdFloat;

use crate::blocks::{Blocks, Filter, multiply};
use crate::fourier::{C, Fft2, Spectrum, V};
use crate::grid::{Grid, Pixel};
use crate::missing::{fill_in_place, keep_missing};

const PROBE: usize = 256;
const MAX_REACH: usize = 96;
const NEGLIGIBLE: f64 = 1e-10;
const FILL_DEPTH: usize = 8;
const FLOOR: f64 = 1e-5;

pub struct NoisePart<'a> {
    pub sigma: f64,
    pub kernel: &'a Grid<f64>,
}

pub struct Decorrelation {
    ny: usize,
    nx: usize,
    threads: usize,
    blocks: Blocks,
    filter: Filter,
    squares: Vec<Grid<f64>>,
}

impl Decorrelation {
    pub fn new(threads: usize, ny: usize, nx: usize, parts: &[NoisePart]) -> Decorrelation {
        let reach = filter_reach(parts);
        let blocks = if reach <= MAX_REACH {
            Blocks::new(threads, ny, nx, reach)
        } else {
            Blocks::whole(threads, ny, nx, reach.next_multiple_of(PROBE / 2))
        };
        let filter = filter(&blocks.fft, threads, parts);
        let mut squares = Vec::new();
        for part in parts {
            let spectrum = blocks.fft.kernel(threads, part.kernel);
            let mut image = filtered(&blocks.fft, threads, spectrum, &filter);
            for v in &mut image.data {
                *v *= *v;
            }
            squares.push(image);
        }
        Decorrelation {
            ny,
            nx,
            threads,
            blocks,
            filter,
            squares,
        }
    }

    pub fn image<P: Pixel>(&self, mut image: Grid<f64>) -> Grid<P> {
        let missing = fill_missing(&mut image);
        let mut out = self.blocks.convolve(&[(&image, &self.filter)]);
        if let Some(missing) = missing {
            keep_missing(&mut out, &missing);
        }
        out
    }

    pub fn variance(&self, mut parts: Vec<Grid<f32>>) -> Grid<f32> {
        let mut far = 0;
        for square in &self.squares {
            far = far.max(reach(square));
        }
        let threads = self.threads;
        let own;
        let mut filters = Vec::new();
        let blocks = if 4 * far > self.ny.min(self.nx) {
            for square in &self.squares {
                filters.push(Filter::Complex(self.blocks.fft.image(threads, square)));
            }
            &self.blocks
        } else {
            own = Blocks::new(threads, self.ny, self.nx, far);
            for square in &self.squares {
                let stamp = stamp(square, 2 * far + 1);
                filters.push(Filter::Complex(own.fft.kernel(threads, &stamp)));
            }
            &own
        };
        let mut missing = Vec::new();
        for part in &mut parts {
            missing.push(fill_missing(part));
        }
        let pairs: Vec<(&Grid<f32>, &Filter)> = parts.iter().zip(&filters).collect();
        let mut out = blocks.convolve(&pairs);
        for missing in missing.iter().flatten() {
            keep_missing(&mut out, missing);
        }
        out
    }
}

fn fill_missing<P: Pixel>(image: &mut Grid<P>) -> Option<Grid<bool>> {
    if image.data.iter().all(|v| v.value().is_finite()) {
        None
    } else {
        Some(fill_in_place(image, FILL_DEPTH))
    }
}

fn filter_reach(parts: &[NoisePart]) -> usize {
    let wide = |part: &NoisePart| part.kernel.ny.max(part.kernel.nx) >= PROBE / 2;
    if parts.iter().any(wide) {
        return PROBE;
    }
    let fft = Fft2::new(PROBE, PROBE);
    let filter = filter(&fft, 1, parts);
    let one = C {
        re: V::splat(1.0),
        im: V::splat(0.0),
    };
    let ones = vec![one; fft.groups * fft.n0];
    reach(&filtered(&fft, 1, ones, &filter))
}

fn filter(fft: &Fft2, threads: usize, parts: &[NoisePart]) -> Filter {
    let mut power = vec![V::splat(0.0); fft.groups * fft.n0];
    let mut total = 0.0;
    for part in parts {
        let weight = V::splat(part.sigma * part.sigma);
        let spectrum = fft.kernel(threads, part.kernel);
        for (p, k) in power.iter_mut().zip(&spectrum) {
            *p += weight * (k.re * k.re + k.im * k.im);
        }
        total += part.sigma;
    }
    let floor = (FLOOR * total) * (FLOOR * total);
    let zero = V::splat((power[0][0] + floor).sqrt());
    let floor = V::splat(floor);
    for p in &mut power {
        *p = zero / (*p + floor).sqrt();
    }
    Filter::Real(power)
}

fn filtered(fft: &Fft2, threads: usize, mut spectrum: Spectrum, filter: &Filter) -> Grid<f64> {
    multiply(&mut spectrum, filter);
    fft.inverse(threads, spectrum)
}

fn stamp(grid: &Grid<f64>, side: usize) -> Grid<f64> {
    let half = side / 2;
    let mut out = Grid::filled(side, side, 0.0);
    for y in 0..side {
        for x in 0..side {
            let from_y = (y + grid.ny - half) % grid.ny;
            out.set(y, x, grid.at(from_y, (x + grid.nx - half) % grid.nx));
        }
    }
    out
}

fn reach(filter: &Grid<f64>) -> usize {
    let least = NEGLIGIBLE * filter.at(0, 0).abs();
    let mut far = 0;
    for y in 0..filter.ny {
        for (x, v) in filter.row(y).iter().enumerate() {
            if v.abs() > least {
                far = far.max(y.min(filter.ny - y)).max(x.min(filter.nx - x));
            }
        }
    }
    far
}

pub fn convolve_filled<P: Pixel>(
    threads: usize,
    image: &Grid<P>,
    kernel: &Grid<f64>,
) -> Grid<f64> {
    let half = kernel.ny.max(kernel.nx) / 2;
    let blocks = Blocks::new(threads, image.ny, image.nx, half);
    let spectrum = Filter::Complex(blocks.fft.kernel(threads, kernel));
    blocks.convolve(&[(image, &spectrum)])
}
