use std::f64::consts::PI;
use std::simd::StdFloat;

use crate::fourier::V;
use crate::grid::{Grid, sum, sum_of_squares};
use crate::parallel::{each, each_row};

pub fn psf_radius(psf: &Grid<f64>) -> f64 {
    let light = sum(&psf.data);
    (light * light / sum_of_squares(&psf.data) / PI).sqrt()
}

pub fn taper(sigma: f64) -> Vec<f64> {
    let half = (3.0 * sigma).ceil();
    let mut values = Vec::new();
    for i in 0..2 * half as usize + 1 {
        let t = (i as f64 - half) / sigma;
        values.push((-(t * t) / 2.0).exp());
    }
    let total = sum(&values);
    for v in &mut values {
        *v /= total;
    }
    values
}

pub fn smoothed(
    threads: usize,
    image: &Grid<f64>,
    keep: &Grid<bool>,
    taper: &[f64],
) -> Grid<f32> {
    let (ny, nx) = (image.ny, image.nx);
    let half = taper.len() / 2;
    let mut kept = Grid::filled(ny, nx, 0.0);
    each_row(threads, &mut kept.data, nx, |y, out| {
        for ((out, v), keep) in out.iter_mut().zip(image.row(y)).zip(keep.row(y)) {
            if *keep {
                *out = *v;
            }
        }
    });
    let mut out = Grid::filled(ny, nx, 0.0f32);
    let rows: Vec<&mut [f32]> = out.data.chunks_exact_mut(nx).collect();
    each(
        threads,
        rows,
        || (vec![0.0; nx + 2 * half], vec![0.0; nx]),
        |(line, sums): &mut (Vec<f64>, Vec<f64>), y, out| {
            line.fill(0.0);
            for (i, t) in taper.iter().enumerate() {
                if y + i >= half && y + i - half < ny {
                    add_scaled(&mut line[half..half + nx], kept.row(y + i - half), *t);
                }
            }
            sums.fill(0.0);
            for (i, t) in taper.iter().enumerate() {
                add_scaled(sums, &line[i..i + nx], *t);
            }
            for (out, v) in out.iter_mut().zip(sums.iter()) {
                *out = *v as f32;
            }
        },
    );
    out
}

fn add_scaled(out: &mut [f64], from: &[f64], by: f64) {
    let splat = V::splat(by);
    let whole = out.len() / 4 * 4;
    let (fours, rest) = out.split_at_mut(whole);
    let (from_fours, from_rest) = from.split_at(whole);
    for (out, from) in fours.chunks_exact_mut(4).zip(from_fours.chunks_exact(4)) {
        let sum = V::from_slice(from).mul_add(splat, V::from_slice(out));
        sum.copy_to_slice(out);
    }
    for (out, from) in rest.iter_mut().zip(from_rest) {
        *out += by * *from;
    }
}

pub fn grow(threads: usize, mask: &Grid<bool>, radius: usize) -> Grid<bool> {
    let (ny, nx) = (mask.ny, mask.nx);
    let half_widths: Vec<usize> = (0..radius + 1)
        .map(|dy| (radius * radius - dy * dy).isqrt())
        .collect();
    let mut set: Vec<Vec<usize>> = Vec::new();
    for y in 0..ny {
        let mut here = Vec::new();
        for (x, set) in mask.row(y).iter().enumerate() {
            if *set {
                here.push(x);
            }
        }
        set.push(here);
    }
    let mut out = Grid::filled(ny, nx, false);
    each_row(threads, &mut out.data, nx, |y, row| {
        for from in y.saturating_sub(radius)..(y + radius + 1).min(ny) {
            let half = half_widths[from.abs_diff(y)];
            let mut done = 0;
            for x in &set[from] {
                let end = (*x + half + 1).min(nx);
                let start = x.saturating_sub(half).max(done);
                if start < end {
                    row[start..end].fill(true);
                }
                done = done.max(end);
            }
        }
    });
    out
}
