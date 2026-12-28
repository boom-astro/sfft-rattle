pub trait Pixel: Copy + Send + Sync + 'static {
    fn value(self) -> f64;
    fn from_value(value: f64) -> Self;
}

impl Pixel for f64 {
    fn value(self) -> f64 {
        self
    }
    fn from_value(value: f64) -> f64 {
        value
    }
}

impl Pixel for f32 {
    fn value(self) -> f64 {
        self as f64
    }
    fn from_value(value: f64) -> f32 {
        value as f32
    }
}

#[derive(Clone)]
pub struct Grid<T> {
    pub ny: usize,
    pub nx: usize,
    pub data: Vec<T>,
}

impl<T: Copy> Grid<T> {
    pub fn filled(ny: usize, nx: usize, value: T) -> Grid<T> {
        Grid {
            ny,
            nx,
            data: vec![value; ny * nx],
        }
    }

    pub fn row(&self, y: usize) -> &[T] {
        &self.data[y * self.nx..(y + 1) * self.nx]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        &mut self.data[y * self.nx..(y + 1) * self.nx]
    }

    pub fn at(&self, y: usize, x: usize) -> T {
        self.data[y * self.nx + x]
    }

    pub fn set(&mut self, y: usize, x: usize, value: T) {
        self.data[y * self.nx + x] = value;
    }
}

pub fn sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for v in values {
        sum += *v;
    }
    sum
}

pub fn sum_of_squares(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for v in values {
        sum += *v * *v;
    }
    sum
}

pub fn compose(a: &Grid<f64>, b: &Grid<f64>) -> Grid<f64> {
    let mut out = Grid::filled(a.ny + b.ny - 1, a.nx + b.nx - 1, 0.0);
    for by in 0..b.ny {
        for bx in 0..b.nx {
            let v = b.at(by, bx);
            for ay in 0..a.ny {
                let to = &mut out.row_mut(by + ay)[bx..bx + a.nx];
                for (to, from) in to.iter_mut().zip(a.row(ay)) {
                    *to += v * *from;
                }
            }
        }
    }
    out
}
