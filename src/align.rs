use std::f64::consts::FRAC_PI_3;

use crate::grid::{Grid, Pixel};
use crate::missing::fill_in_place;
use crate::parallel::each;

const STEP: usize = 16;
const NEGLIGIBLE: f64 = 1e-6;

#[derive(Clone, Copy, PartialEq)]
pub enum Interpolation {
    Bilinear,
    Lanczos3,
}

#[derive(Clone, Copy, PartialEq)]
enum Outside {
    Zero,
    Edge,
}

struct Weights {
    values: [f64; 6],
    count: usize,
    before: usize,
}

impl Interpolation {
    fn weights(self, t: f64) -> Weights {
        if self == Interpolation::Bilinear {
            return Weights {
                values: [1.0 - t, t, 0.0, 0.0, 0.0, 0.0],
                count: 2,
                before: 0,
            };
        }
        // The nearest pixel's distance is the one whose sine must be exact.
        let nearest = t.round();
        let near = t - nearest;
        let mut values = [0.0; 6];
        if near.abs() < f64::EPSILON {
            values[2 + nearest as usize] = 1.0;
            return Weights {
                values,
                count: 6,
                before: 2,
            };
        }
        // Up to a shared factor, the others' are thirds of a turn away.
        let (sin, cos) = (near * FRAC_PI_3).sin_cos();
        let (half, side) = (-0.5 * sin, 0.866_025_403_784_438_6 * cos);
        let sines = [sin, half - side, half + side];
        let mut sum = 0.0;
        for i in 0..6 {
            let pixels = 2 + nearest as usize + 3 - i;
            let d = near + pixels as f64 - 3.0;
            values[i] = sines[pixels % 3] / (d * d);
            sum += values[i];
        }
        for w in &mut values {
            *w /= sum;
        }
        Weights {
            values,
            count: 6,
            before: 2,
        }
    }
}

pub struct Mapping {
    pub ny: usize,
    pub nx: usize,
    pub lattice: Grid<[f64; 2]>,
}

pub struct Aligned {
    pub image: Grid<f32>,
    pub variance: Grid<f32>,
    pub sources: Grid<bool>,
}

impl Mapping {
    pub fn at(&self, y: f64, x: f64) -> [f64; 2] {
        let (first_y, wy) = cubic(y, self.lattice.ny);
        let (first_x, wx) = cubic(x, self.lattice.nx);
        let mut out = [0.0; 2];
        for i in 0..4 {
            for j in 0..4 {
                let node = self.lattice.at(first_y + i, first_x + j);
                out[0] += wy[i] * wx[j] * node[0];
                out[1] += wy[i] * wx[j] * node[1];
            }
        }
        out
    }

    pub fn resample_exposure(
        &self,
        threads: usize,
        image: &Grid<f32>,
        variance: &Grid<f32>,
        sources: &Grid<bool>,
        interpolation: Interpolation,
        share: f64,
    ) -> Aligned {
        let (ny, nx) = (self.ny, self.nx);
        let mut out = Aligned {
            image: Grid::filled(ny, nx, 0.0),
            variance: Grid::filled(ny, nx, 0.0),
            sources: Grid::filled(ny, nx, false),
        };
        let mut filled = image.clone();
        if interpolation == Interpolation::Lanczos3 {
            fill_in_place(&mut filled, 3);
        }
        let columns: Vec<(usize, [f64; 4])> =
            (0..nx).map(|x| cubic(x as f64, self.lattice.nx)).collect();
        let rows: Vec<((&mut [f32], &mut [f32]), &mut [bool])> = out
            .image
            .data
            .chunks_exact_mut(nx)
            .zip(out.variance.data.chunks_exact_mut(nx))
            .zip(out.sources.data.chunks_exact_mut(nx))
            .collect();
        each(
            threads,
            rows,
            || vec![[0.0; 2]; self.lattice.nx],
            |line, y, ((image_row, variance_row), sources_row)| {
                let (first, wy) = cubic(y as f64, self.lattice.ny);
                for (j, node) in line.iter_mut().enumerate() {
                    *node = [0.0; 2];
                    for i in 0..4 {
                        let from = self.lattice.at(first + i, j);
                        node[0] += wy[i] * from[0];
                        node[1] += wy[i] * from[1];
                    }
                }
                for (x, (first, wx)) in columns.iter().enumerate() {
                    let nodes = &line[*first..*first + 4];
                    let mut at = [0.0; 2];
                    for (node, w) in nodes.iter().zip(wx) {
                        at[0] += *w * node[0];
                        at[1] += *w * node[1];
                    }
                    let value = bilinear(image, at, |v| v as f64);
                    image_row[x] = if interpolation == Interpolation::Lanczos3 && !value.is_nan() {
                        interpolate(&filled, at, interpolation, Outside::Edge) as f32
                    } else {
                        value as f32
                    };
                    variance_row[x] = bilinear(variance, at, |v| v as f64) as f32;
                    let light = bilinear(sources, at, |s| if s { 1.0 } else { 0.0 });
                    sources_row[x] = light >= share;
                }
            },
        );
        out
    }

    pub fn resample_psf(
        &self,
        psf: &Grid<f64>,
        y: f64,
        x: f64,
        interpolation: Interpolation,
    ) -> Grid<f64> {
        let (up, down) = (self.at(y - 0.5, x), self.at(y + 0.5, x));
        let (left, right) = (self.at(y, x - 0.5), self.at(y, x + 0.5));
        let (a, c) = (down[0] - up[0], down[1] - up[1]);
        let (b, d) = (right[0] - left[0], right[1] - left[1]);
        let area = (a * d - b * c).abs();
        let center = [(psf.ny as f64 - 1.0) / 2.0, (psf.nx as f64 - 1.0) / 2.0];
        let mut out = Grid::filled(psf.ny, psf.nx, 0.0);
        for y in 0..psf.ny {
            for x in 0..psf.nx {
                let (dy, dx) = (y as f64 - center[0], x as f64 - center[1]);
                let there = [center[0] + a * dy + b * dx, center[1] + c * dy + d * dx];
                let value = interpolate(psf, there, interpolation, Outside::Zero);
                out.set(y, x, area * value);
            }
        }
        out
    }
}

fn cubic(position: f64, nodes: usize) -> (usize, [f64; 4]) {
    let cells = position / STEP as f64;
    let first = (cells.floor().max(0.0) as usize).min(nodes - 4);
    let t = cells - first as f64;
    let weights = [
        -t * (t - 1.0) * (t - 2.0) / 6.0,
        (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
        -(t + 1.0) * t * (t - 2.0) / 2.0,
        (t + 1.0) * t * (t - 1.0) / 6.0,
    ];
    (first, weights)
}

fn bilinear<T: Copy>(image: &Grid<T>, at: [f64; 2], value: impl Fn(T) -> f64) -> f64 {
    let [y, x] = at;
    let (top, left) = (y.floor(), x.floor());
    let (ty, tx) = (y - top, x - left);
    let weights = [
        (1.0 - ty) * (1.0 - tx),
        (1.0 - ty) * tx,
        ty * (1.0 - tx),
        ty * tx,
    ];
    let (last_y, last_x) = (image.ny as f64 - 1.0, image.nx as f64 - 1.0);
    if top >= 0.0 && left >= 0.0 && y < last_y && x < last_x {
        let (y, x) = (top as usize, left as usize);
        let (upper, lower) = (&image.row(y)[x..x + 2], &image.row(y + 1)[x..x + 2]);
        let sum = weights[0] * value(upper[0])
            + weights[1] * value(upper[1])
            + weights[2] * value(lower[0])
            + weights[3] * value(lower[1]);
        if sum.is_finite() {
            return sum;
        }
    }
    let (mut sum, mut total) = (0.0, 0.0);
    for k in 0..4 {
        let (y, x) = (top + (k / 2) as f64, left + (k % 2) as f64);
        let mut v = f64::NAN;
        if y >= 0.0 && x >= 0.0 && y <= last_y && x <= last_x {
            v = value(image.at(y as usize, x as usize));
        }
        if v.is_finite() {
            sum += weights[k] * v;
            total += weights[k];
        } else if !(weights[k] <= NEGLIGIBLE) {
            return f64::NAN;
        }
    }
    sum / total
}

fn interpolate<P: Pixel>(
    image: &Grid<P>,
    at: [f64; 2],
    interpolation: Interpolation,
    outside: Outside,
) -> f64 {
    let corner = [at[0].floor(), at[1].floor()];
    let wy = interpolation.weights(at[0] - corner[0]);
    let wx = interpolation.weights(at[1] - corner[1]);
    let first_y = corner[0] as i64 - wy.before as i64;
    let first_x = corner[1] as i64 - wx.before as i64;
    let mut sum = 0.0;
    let is_inside = first_x >= 0 && first_x as usize + wx.count <= image.nx;
    for i in 0..wy.count {
        let Some(y) = place(first_y + i as i64, image.ny, outside) else {
            continue;
        };
        let row = image.row(y);
        if is_inside {
            let first = first_x as usize;
            for (wx, v) in wx.values[..wx.count].iter().zip(&row[first..first + wx.count]) {
                sum += wy.values[i] * *wx * v.value();
            }
            continue;
        }
        for j in 0..wx.count {
            if let Some(x) = place(first_x + j as i64, image.nx, outside) {
                sum += wy.values[i] * wx.values[j] * row[x].value();
            }
        }
    }
    sum
}

fn place(p: i64, size: usize, outside: Outside) -> Option<usize> {
    let inside = p.clamp(0, size as i64 - 1);
    if outside == Outside::Edge || inside == p {
        Some(inside as usize)
    } else {
        None
    }
}
