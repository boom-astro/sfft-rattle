use crate::align::{Aligned, Interpolation, Mapping};
use crate::fit::{Model, Solution};
use crate::grid::{Grid, compose, sum, sum_of_squares};
use crate::missing::{fill_in_place, keep_missing};
use crate::noise::{Decorrelation, NoisePart, convolve_filled};
use crate::parallel::{each, each_row};
use crate::sources::{grow, psf_radius, smoothed, taper};

const SOURCE_SHARE: f64 = 0.1;
const REPEATS: usize = 5;
const UNUSUAL: f64 = 3.0;
const BRIGHT: f64 = 20.0;

pub struct Exposure {
    pub image: Grid<f32>,
    pub variance: Grid<f32>,
    pub psf: Grid<f64>,
    pub sky_sigma: f64,
    pub sources: Grid<bool>,
}

pub struct Changes {
    pub sigma: f64,
    pub share: f64,
}

pub struct PairDifference {
    pub image: Grid<f32>,
    pub variance: Grid<f32>,
    pub science: Grid<f32>,
    pub solution: Solution,
    pub fitted: usize,
    pub changed: usize,
}

struct Difference {
    image: Grid<f64>,
    solution: Solution,
    fitted: usize,
}

pub fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let middle = values.len() / 2;
    let (_, median, _) = values.select_nth_unstable_by(middle, |a, b| a.total_cmp(b));
    Some(*median)
}

pub fn residual(difference: &PairDifference, sources: &Grid<bool>) -> Option<f64> {
    let mut shares = Vec::new();
    for p in 0..sources.data.len() {
        let d = difference.image.data[p] as f64;
        let light = difference.science.data[p] as f64;
        let noise = (difference.variance.data[p] as f64).sqrt();
        if sources.data[p] && d.is_finite() && light > BRIGHT * noise {
            shares.push((d / light).abs());
        }
    }
    median(&mut shares)
}

fn half(psf: &Grid<f64>) -> usize {
    psf.ny.max(psf.nx) / 2
}

fn normalized(psf: &Grid<f64>) -> Grid<f64> {
    let total = sum(&psf.data);
    let mut out = psf.clone();
    for v in &mut out.data {
        *v /= total;
    }
    out
}

fn clear<T: Copy>(image: &mut Grid<T>, border: usize, value: T) {
    let (ny, nx) = (image.ny, image.nx);
    for y in 0..ny {
        let row = image.row_mut(y);
        if y < border || y + border >= ny || 2 * border >= nx {
            row.fill(value);
        } else {
            row[..border].fill(value);
            row[nx - border..].fill(value);
        }
    }
}

pub fn subtract_pair(
    threads: usize,
    model: &Model,
    science: &Exposure,
    reference: &Exposure,
    to_reference: &Mapping,
    interpolation: Interpolation,
    changes: &Changes,
) -> Result<PairDifference, String> {
    let (ny, nx) = (science.image.ny, science.image.nx);
    let (center_y, center_x) = ((ny as f64 - 1.0) / 2.0, (nx as f64 - 1.0) / 2.0);
    let Aligned {
        image: mut filled_reference,
        variance,
        sources,
    } = to_reference.resample_exposure(
        threads,
        &reference.image,
        &reference.variance,
        &reference.sources,
        interpolation,
        SOURCE_SHARE,
    );
    let science_psf = normalized(&science.psf);
    let resampled = to_reference.resample_psf(&reference.psf, center_y, center_x, interpolation);
    let reference_psf = normalized(&resampled);

    let mut filled_science = science.image.clone();
    let missing_science = fill_in_place(&mut filled_science, half(&reference_psf));
    let mut missing = fill_in_place(&mut filled_reference, half(&science_psf));
    let border = half(&science_psf) + model.half_width;
    clear(&mut filled_science, border, 0.0);
    clear(&mut filled_reference, border, 0.0);
    let edge = border + half(&science_psf);

    let ratio = brightness_ratio(
        [&filled_science, &filled_reference],
        [&missing_science, &missing],
        [&science.sources, &sources],
    );
    let in_science = Assumed::new(&missing_science, &filled_science, &filled_reference, ratio);
    let in_reference = Assumed::new(&missing, &filled_reference, &filled_science, 1.0 / ratio);
    let matched_science = convolve_filled(threads, &filled_science, &reference_psf);
    let matched_reference = convolve_filled(threads, &filled_reference, &science_psf);

    let mut fit_pixels = Grid::filled(ny, nx, false);
    let rows: Vec<&mut [bool]> = fit_pixels.data.chunks_exact_mut(nx).collect();
    each(
        threads,
        rows,
        || (vec![0.0; nx], vec![0.0; nx], vec![0; nx]),
        |(light_science, light_reference, reach): &mut (Vec<f64>, Vec<f64>, Vec<usize>),
         y,
         row| {
            if y < edge || y + edge >= ny || 2 * edge >= nx {
                return;
            }
            let mut last = 0;
            reach.fill(0);
            let (ours, theirs) = (science.sources.row(y), sources.row(y));
            for x in edge..nx - edge {
                row[x] = ours[x] && theirs[x];
                if row[x] {
                    last = x + 1;
                }
                reach[x] = last;
            }
            if last == 0 {
                return;
            }
            reach[nx - edge..].fill(last);
            in_science.row(&reference_psf, y, reach, light_science);
            in_reference.row(&science_psf, y, reach, light_reference);
            for x in edge..last {
                if !(light_science[x] < science.sky_sigma)
                    || !(light_reference[x] < reference.sky_sigma)
                {
                    row[x] = false;
                }
            }
        },
    );

    let fit = |pixels: &Grid<bool>| -> Result<Difference, String> {
        let mut inside = pixels.clone();
        clear(&mut inside, model.half_width, false);
        let solution = model.fit(threads, &matched_reference, &matched_science, &inside)?;
        Ok(Difference {
            image: solution.subtract(threads, &matched_reference, &matched_science),
            solution,
            fitted: inside.data.iter().filter(|fit| **fit).count(),
        })
    };
    let kernel = |solution: &Solution| {
        compose(&science_psf, &solution.kernel_at(center_y, center_x))
    };
    let mut d = fit(&fit_pixels)?;
    let usable = d.fitted;

    let search = Search::new(changes, &science_psf, &reference_psf);
    let light = smoothed(threads, &matched_science, &fit_pixels, &search.taper);
    let mut fitted = fit_pixels.clone();
    for round in 0..REPEATS {
        let limits = search.variances(&reference_psf, &kernel(&d.solution));
        let differences = smoothed(threads, &d.image, &fit_pixels, &search.taper);
        let noise = |p: usize| {
            limits[0] * science.variance.data[p] as f64 + limits[1] * variance.data[p] as f64
        };
        let mut shares = Vec::new();
        for (p, fit) in fit_pixels.data.iter().enumerate() {
            if *fit {
                let light = light.data[p] as f64;
                if search.share * light * light > noise(p) {
                    shares.push(differences.data[p] as f64 / light);
                }
            }
        }
        let (usual, share) = search.usual(&mut shares, usable);
        let mut changed = Grid::filled(ny, nx, false);
        each_row(threads, &mut changed.data, nx, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let p = y * nx + x;
                let light = light.data[p] as f64;
                let off = differences.data[p] as f64 - usual * light;
                *out = off * off > noise(p) + share * light * light;
            }
        });
        let mut kept = grow(threads, &changed, search.reach);
        let (mut left, mut differ) = (0, 0);
        for ((near, fit), fitted) in kept
            .data
            .iter_mut()
            .zip(&fit_pixels.data)
            .zip(&fitted.data)
        {
            *near = *fit && !*near;
            if *near {
                left += 1;
            }
            if *near != *fitted {
                differ += 1;
            }
        }
        let settled = if round == 0 { 0 } else { usable / 1000 };
        if differ <= settled || 2 * left < usable {
            break;
        }
        d = fit(&kept)?;
        fitted = kept;
    }
    drop(matched_reference);
    for (a, b) in missing.data.iter_mut().zip(&missing_science.data) {
        *a = *a || *b;
    }
    clear(&mut missing, edge, true);

    let reference_kernel = kernel(&d.solution);
    let parts = [
        NoisePart {
            sigma: science.sky_sigma,
            kernel: &reference_psf,
        },
        NoisePart {
            sigma: reference.sky_sigma,
            kernel: &reference_kernel,
        },
    ];
    let decorrelation = Decorrelation::new(threads, ny, nx, &parts);
    let mut image = decorrelation.image(d.image);
    keep_missing(&mut image, &missing);
    let mut filtered_science = decorrelation.image(matched_science);
    keep_missing(&mut filtered_science, &missing_science);
    Ok(PairDifference {
        image,
        variance: decorrelation.variance(vec![science.variance.clone(), variance]),
        science: filtered_science,
        solution: d.solution,
        fitted: d.fitted,
        changed: usable - d.fitted,
    })
}

struct Search {
    taper: Vec<f64>,
    sigma: f64,
    share: f64,
    reach: usize,
}

impl Search {
    fn new(changes: &Changes, science_psf: &Grid<f64>, reference_psf: &Grid<f64>) -> Search {
        let radius = psf_radius(&compose(science_psf, reference_psf));
        Search {
            taper: taper(radius / 2.0),
            sigma: changes.sigma * changes.sigma,
            share: changes.share * changes.share,
            reach: radius.ceil() as usize,
        }
    }

    fn variances(&self, science: &Grid<f64>, reference: &Grid<f64>) -> [f64; 2] {
        let n = self.taper.len();
        let mut square = Grid::filled(n, n, 0.0);
        for y in 0..n {
            for (out, v) in square.row_mut(y).iter_mut().zip(&self.taper) {
                *out = self.taper[y] * *v;
            }
        }
        [
            self.sigma * sum_of_squares(&compose(science, &square).data),
            self.sigma * sum_of_squares(&compose(reference, &square).data),
        ]
    }

    fn usual(&self, residuals: &mut [f64], pixels: usize) -> (f64, f64) {
        if residuals.len() <= pixels / 100 {
            return (0.0, self.share);
        }
        let Some(usual) = median(residuals) else {
            return (0.0, self.share);
        };
        for v in residuals.iter_mut() {
            *v = (*v - usual).abs();
        }
        let scatter = UNUSUAL * median(residuals).unwrap_or(0.0);
        (usual, self.share.max(scatter * scatter))
    }
}

fn brightness_ratio(
    images: [&Grid<f32>; 2],
    missing: [&Grid<bool>; 2],
    sources: [&Grid<bool>; 2],
) -> f64 {
    let mut light = [0.0; 2];
    for p in 0..images[0].data.len() {
        let is_source = sources[0].data[p] && sources[1].data[p];
        if is_source && !missing[0].data[p] && !missing[1].data[p] {
            light[0] += images[0].data[p] as f64;
            light[1] += images[1].data[p] as f64;
        }
    }
    if light[0] > 0.0 && light[1] > 0.0 {
        light[0] / light[1]
    } else {
        1.0
    }
}

struct Assumed {
    rows: Vec<Vec<(usize, f64)>>,
}

impl Assumed {
    fn new(
        missing: &Grid<bool>,
        filled: &Grid<f32>,
        other: &Grid<f32>,
        factor: f64,
    ) -> Assumed {
        let mut rows = Vec::new();
        for y in 0..missing.ny {
            let mut values = Vec::new();
            for (x, missing) in missing.row(y).iter().enumerate() {
                if *missing {
                    let there = factor * other.at(y, x) as f64;
                    let light = (filled.at(y, x) as f64).abs().max(there.abs());
                    if light != 0.0 {
                        values.push((x, light));
                    }
                }
            }
            rows.push(values);
        }
        Assumed { rows }
    }

    fn row(&self, psf: &Grid<f64>, y: usize, reach: &[usize], out: &mut [f64]) {
        out.fill(0.0);
        let (above, left) = (psf.ny / 2, psf.nx / 2);
        for i in 0..psf.ny.min(y + above + 1) {
            let from = y + above - i;
            if from >= self.rows.len() {
                continue;
            }
            for (x, value) in &self.rows[from] {
                let first = x.saturating_sub(left);
                if reach[(*x + left).min(out.len() - 1)] <= first {
                    continue;
                }
                let taps = &psf.row(i)[first + left - *x..];
                for (out, tap) in out[first..].iter_mut().zip(taps) {
                    *out += *value * *tap;
                }
            }
        }
    }
}
