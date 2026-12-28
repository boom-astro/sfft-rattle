use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

mod align;
mod blocks;
mod fit;
mod fourier;
mod grid;
mod missing;
mod noise;
mod pair;
mod parallel;
mod sources;

use align::{Interpolation, Mapping};
use fit::Model;
use grid::Grid;
use pair::{Changes, Exposure, PairDifference, residual, subtract_pair};

struct Input {
    bytes: Vec<u8>,
    at: usize,
}

impl Input {
    fn eight(&mut self) -> [u8; 8] {
        let mut word = [0; 8];
        word.copy_from_slice(&self.bytes[self.at..self.at + 8]);
        self.at += 8;
        word
    }

    fn count(&mut self) -> usize {
        u64::from_le_bytes(self.eight()) as usize
    }

    fn number(&mut self) -> f64 {
        f64::from_le_bytes(self.eight())
    }

    fn numbers(&mut self) -> Grid<f64> {
        let (ny, nx) = (self.count(), self.count());
        let mut grid = Grid::filled(ny, nx, 0.0);
        for v in &mut grid.data {
            *v = self.number();
        }
        grid
    }

    fn image(&mut self) -> Grid<f32> {
        let (ny, nx) = (self.count(), self.count());
        let mut grid = Grid::filled(ny, nx, 0.0);
        let bytes = &self.bytes[self.at..self.at + 4 * ny * nx];
        for (v, b) in grid.data.iter_mut().zip(bytes.chunks_exact(4)) {
            *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        self.at += 4 * ny * nx;
        grid
    }

    fn mask(&mut self) -> Grid<bool> {
        let (ny, nx) = (self.count(), self.count());
        let mut grid = Grid::filled(ny, nx, false);
        let bytes = &self.bytes[self.at..self.at + ny * nx];
        for (v, b) in grid.data.iter_mut().zip(bytes) {
            *v = *b != 0;
        }
        self.at += ny * nx;
        grid
    }

    fn exposure(&mut self) -> Exposure {
        Exposure {
            sky_sigma: self.number(),
            image: self.image(),
            variance: self.image(),
            psf: self.numbers(),
            sources: self.mask(),
        }
    }

    fn mapping(&mut self) -> Mapping {
        let (ny, nx) = (self.count(), self.count());
        let (rows, columns) = (self.count(), self.count());
        let mut lattice = Grid::filled(rows, columns, [0.0; 2]);
        for node in &mut lattice.data {
            *node = [self.number(), self.number()];
        }
        Mapping { ny, nx, lattice }
    }
}

fn write(path: &str, d: &PairDifference) -> bool {
    let mut bytes = Vec::with_capacity(12 * d.image.data.len());
    for image in [&d.image, &d.variance, &d.science] {
        for v in &image.data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, &bytes).is_ok()
}

fn run(from: &str, to: &str, threads: usize, repeat: usize) -> Result<(), String> {
    let Ok(bytes) = fs::read(from) else {
        return Err(format!("cannot read {from}"));
    };
    let mut input = Input { bytes, at: 0 };
    let model = Model {
        half_width: input.count(),
        degree: input.count(),
    };
    let interpolation = if input.count() == 0 {
        Interpolation::Bilinear
    } else {
        Interpolation::Lanczos3
    };
    let map = input.mapping();
    let (science, reference) = (input.exposure(), input.exposure());
    let changes = Changes {
        sigma: 5.0,
        share: 0.05,
    };
    for _ in 0..repeat {
        let start = Instant::now();
        let d = subtract_pair(
            threads,
            &model,
            &science,
            &reference,
            &map,
            interpolation,
            &changes,
        )?;
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "{from} seconds {seconds} residual {} scale {} fitted {} changed {}",
            residual(&d, &science.sources).unwrap_or(-1.0),
            d.solution.scale(),
            d.fitted,
            d.changed
        );
        if to != "-" && !write(to, &d) {
            return Err(format!("cannot write {to}"));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!("sfft-rattle PAIR OUT|- THREADS REPEAT");
        return ExitCode::from(2);
    }
    let (Ok(threads), Ok(repeat)) = (args[3].parse::<usize>(), args[4].parse::<usize>()) else {
        eprintln!("THREADS and REPEAT are numbers");
        return ExitCode::from(2);
    };
    match run(&args[1], &args[2], threads, repeat) {
        Ok(()) => ExitCode::from(0),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(1)
        }
    }
}
