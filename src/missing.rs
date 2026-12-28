use crate::grid::{Grid, Pixel};

pub fn keep_missing<P: Pixel>(out: &mut Grid<P>, missing: &Grid<bool>) {
    let nan = P::from_value(f64::NAN);
    for (out, missing) in out.data.iter_mut().zip(&missing.data) {
        if *missing {
            *out = nan;
        }
    }
}

pub fn fill_in_place<P: Pixel>(out: &mut Grid<P>, depth: usize) -> Grid<bool> {
    let (ny, nx) = (out.ny, out.nx);
    let mut missing = Grid::filled(ny, nx, false);
    let mut edge: Vec<usize> = Vec::new();
    for (gone, v) in missing.data.iter_mut().zip(&out.data) {
        *gone = !v.value().is_finite();
    }
    for y in 0..ny {
        for (x, gone) in missing.row(y).iter().enumerate() {
            if *gone && mean_around(out, y, x).is_some() {
                edge.push(y * nx + x);
            }
        }
    }
    for _ in 0..depth {
        let means: Vec<Option<f64>> = edge
            .iter()
            .map(|p| mean_around(out, *p / nx, *p % nx))
            .collect();
        for (p, mean) in edge.iter().zip(means) {
            if let Some(mean) = mean {
                out.data[*p] = P::from_value(mean);
            }
        }
        let mut next = Vec::new();
        for p in &edge {
            let (y, x) = (*p / nx, *p % nx);
            for y in y.saturating_sub(1)..(y + 2).min(ny) {
                for x in x.saturating_sub(1)..(x + 2).min(nx) {
                    if !out.at(y, x).value().is_finite() {
                        next.push(y * nx + x);
                    }
                }
            }
        }
        next.sort_unstable();
        next.dedup();
        edge = next;
    }
    let zero = P::from_value(0.0);
    for v in &mut out.data {
        if !v.value().is_finite() {
            *v = zero;
        }
    }
    missing
}

fn mean_around<P: Pixel>(image: &Grid<P>, y: usize, x: usize) -> Option<f64> {
    let (mut sum, mut n) = (0.0, 0);
    for y in y.saturating_sub(1)..(y + 2).min(image.ny) {
        for x in x.saturating_sub(1)..(x + 2).min(image.nx) {
            let v = image.at(y, x).value();
            if v.is_finite() {
                sum += v;
                n += 1;
            }
        }
    }
    if n == 0 { None } else { Some(sum / n as f64) }
}
