use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ndarray::{Array2, ArrayView2};
use phot::{Exposure, Image, Tie};
use skydiff::{Basis, Changes, Fits, Interpolation, Mapping, Model, Scaling, residual, subtract_pair};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const HALF_WIDTH: usize = 5;
const STEP: usize = 16;

fn find(dir: &Path, end: &str) -> Res<PathBuf> {
    fs::read_dir(dir)?
        .filter_map(|f| Some(f.ok()?.path()))
        .find(|p| p.to_string_lossy().ends_with(end))
        .ok_or_else(|| format!("no {end} in {dir:?}").into())
}

struct Out(Vec<u8>);

impl Out {
    fn count(&mut self, n: usize) {
        self.0.extend((n as u64).to_le_bytes());
    }
    fn number(&mut self, v: f64) {
        self.0.extend(v.to_le_bytes());
    }
    fn shape(&mut self, (ny, nx): (usize, usize)) {
        self.count(ny);
        self.count(nx);
    }
    fn image(&mut self, image: ArrayView2<f32>) {
        self.shape(image.dim());
        image.iter().for_each(|v| self.0.extend(v.to_le_bytes()));
    }
    fn exposure(&mut self, e: &Exposure) {
        self.number(e.noise);
        self.image(e.image.view());
        self.image(e.error.mapv(|e| e * e).view());
        let psf = e.psf.stamp([0.0; 2]);
        self.shape(psf.dim());
        psf.iter().for_each(|v| self.number(*v));
        self.shape(e.fit.dim());
        self.0.extend(e.fit.iter().map(|v| u8::from(*v)));
    }
}

fn dump(dir: &Path, to: &Path) -> Res<()> {
    let (science, reference) = (find(dir, "_sciimg.fits")?, find(dir, "_refimg.fits")?);
    let fits = Fits::open(&science)?;
    let header = fits.headers().iter().find(|h| h.shape().is_some());
    let header = header.ok_or("no image")?;
    let at = [header.number("CRVAL1")?, header.number("CRVAL2")?];
    let read = |path: &Path| -> Res<Exposure> {
        let mut image = Image::open(path, at)?;
        image.camera.cutout = usize::MAX;
        Ok(Exposure::new(image, at)?)
    };
    let (s, r) = (read(&science)?, read(&reference)?);
    let shift = Tie::between(&s, &r).ok_or("no stars in common")?.shift;
    let mut out = Out(Vec::new());
    out.count(HALF_WIDTH);
    out.count(0);
    out.count(usize::from(s.camera.interpolation == Interpolation::Lanczos3));
    let shape = s.image.dim();
    let nodes = |n: usize| (n - 1) / STEP + 4;
    out.shape(shape);
    out.shape((nodes(shape.0), nodes(shape.1)));
    let pixel = |node: usize| (node * STEP) as f64 - STEP as f64;
    for i in 0..nodes(shape.0) {
        for j in 0..nodes(shape.1) {
            let there = r.wcs.locate(s.wcs.direction([pixel(i), pixel(j)]));
            let there = there.unwrap_or([f64::NAN; 2]);
            out.number(there[0] + shift[0]);
            out.number(there[1] + shift[1]);
        }
    }
    out.exposure(&s);
    out.exposure(&r);
    Ok(fs::write(to, out.0)?)
}

struct Input {
    bytes: Vec<u8>,
    at: usize,
}

struct Side {
    sky_sigma: f64,
    image: Array2<f32>,
    variance: Array2<f32>,
    psf: Array2<f64>,
    sources: Array2<bool>,
}

impl Input {
    fn take(&mut self, n: usize) -> &[u8] {
        self.at += n;
        &self.bytes[self.at - n..self.at]
    }
    fn count(&mut self) -> usize {
        u64::from_le_bytes(self.take(8).try_into().unwrap()) as usize
    }
    fn number(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn shape(&mut self) -> (usize, usize) {
        (self.count(), self.count())
    }
    fn image(&mut self) -> Array2<f32> {
        let shape = self.shape();
        let bytes = self.take(4 * shape.0 * shape.1).chunks_exact(4);
        let values = bytes.map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        Array2::from_shape_vec(shape, values.collect()).unwrap()
    }
    fn side(&mut self) -> Side {
        let sky_sigma = self.number();
        let (image, variance) = (self.image(), self.image());
        let shape = self.shape();
        let psf = Array2::from_shape_simple_fn(shape, || self.number());
        let shape = self.shape();
        let sources = self.take(shape.0 * shape.1).iter().map(|v| *v != 0);
        let sources = Array2::from_shape_vec(shape, sources.collect()).unwrap();
        Side {
            sky_sigma,
            image,
            variance,
            psf,
            sources,
        }
    }
}

impl Side {
    fn view(&self) -> skydiff::Exposure<'_, f32> {
        skydiff::Exposure {
            image: self.image.view(),
            variance: self.variance.view(),
            psf: self.psf.view(),
            sky_sigma: self.sky_sigma,
            sources: self.sources.view(),
        }
    }
}

fn run(from: &str, to: &str, repeat: usize) -> Res<()> {
    let mut input = Input {
        bytes: fs::read(from)?,
        at: 0,
    };
    let model = Model {
        half_width: input.count(),
        kernel: Basis::Polynomial {
            degree: input.count(),
        },
        scaling: Scaling::Constant,
        background: None,
        regularization: None,
    };
    let how = [Interpolation::Bilinear, Interpolation::Lanczos3][input.count()];
    let shape = input.shape();
    let nodes = input.shape();
    let lattice = Array2::from_shape_simple_fn(nodes, || [input.number(), input.number()]);
    let node = |p: f64| (p / STEP as f64 + 1.0).round() as usize;
    let map = Mapping::new(shape, |p| Some(lattice[[node(p[0]), node(p[1])]]));
    let (science, reference) = (input.side(), input.side());
    let (a, b) = (science.view(), reference.view());
    for _ in 0..repeat {
        let start = Instant::now();
        let d = subtract_pair(&model, &a, &b, Some(&map), how, Some(&Changes::default()))?;
        let seconds = start.elapsed().as_secs_f64();
        let left = residual(d.image.view(), d.variance.view(), d.science.view(), a.sources)?;
        println!(
            "{from} seconds {seconds} residual {} scale {} fitted {} changed {}",
            left.unwrap_or(-1.0),
            d.solution.scale_at([0.0; 2]),
            d.fitted,
            d.changed
        );
        if to != "-" {
            let images = [&d.image, &d.variance, &d.science];
            let values = images.iter().flat_map(|image| image.iter());
            fs::write(to, values.flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
    }
    Ok(())
}

fn compare(a: &str, b: &str) -> Res<()> {
    let read = |path: &str| -> Res<Vec<f32>> {
        let bytes = fs::read(path)?;
        let values = bytes.chunks_exact(4);
        Ok(values.map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect())
    };
    let (a, b) = (read(a)?, read(b)?);
    if a.len() != b.len() {
        return Err("the images differ in size".into());
    }
    let n = a.len() / 3;
    for (i, name) in ["difference", "variance", "science"].iter().enumerate() {
        let (a, b) = (&a[i * n..(i + 1) * n], &b[i * n..(i + 1) * n]);
        let (mut missing, mut same, mut most, mut squares, mut count) = (0, 0, 0.0f64, 0.0, 0);
        let mut noise = 0.0;
        for (a, b) in a.iter().zip(b) {
            if a.is_finite() != b.is_finite() {
                missing += 1;
            } else if a.is_finite() {
                let d = f64::from(*a) - f64::from(*b);
                same += usize::from(a.to_bits() == b.to_bits());
                most = most.max(d.abs());
                squares += d * d;
                noise += f64::from(*a).powi(2);
                count += 1;
            }
        }
        println!(
            "{name}: {count} pixels, {:.1} % identical, rms {:.3e} and most {most:.3e} apart, own rms {:.3e}, {missing} missing in one",
            100.0 * same as f64 / count as f64,
            (squares / count as f64).sqrt(),
            (noise / count as f64).sqrt()
        );
    }
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["dump", dir, to] => dump(Path::new(dir), Path::new(to)),
        ["run", from, to, repeat] => run(from, to, repeat.parse()?),
        ["compare", a, b] => compare(a, b),
        _ => Err("compare dump DIR PAIR | run PAIR OUT|- REPEAT | compare A B".into()),
    }
}
