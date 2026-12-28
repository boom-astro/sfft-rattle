use std::simd::StdFloat;

use crate::fourier::V;
use crate::grid::{Grid, sum};
use crate::parallel::each;

const CHUNK: usize = 256;
const STEADY: f64 = 1e-3;
const TOLERANCE: f64 = 1e-11;
const ACCEPTED: f64 = 1e-7;
const MAX_ITERATIONS: usize = 300;

#[derive(Clone, Copy)]
pub struct Model {
    pub half_width: usize,
    pub degree: usize,
}

struct Term {
    y: Vec<f64>,
    x: Vec<f64>,
    x_degree: usize,
}

#[derive(Clone)]
pub struct Solution {
    model: Model,
    ny: usize,
    nx: usize,
    pub unknowns: Vec<f64>,
}

fn legendre(degree: usize, n: usize, position: f64) -> Vec<f64> {
    let u = 2.0 * (position + 0.5) / n as f64 - 1.0;
    let mut p = vec![1.0, u];
    for k in 1..degree {
        let k_ = k as f64;
        p.push(((2.0 * k_ + 1.0) * u * p[k] - k_ * p[k - 1]) / (k_ + 1.0));
    }
    p
}

impl Model {
    fn side(&self) -> usize {
        2 * self.half_width + 1
    }

    fn free(&self) -> usize {
        self.side() * self.side() - 1
    }

    fn pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for i in 0..self.degree + 1 {
            for j in 0..self.degree - i + 1 {
                pairs.push((i, j));
            }
        }
        pairs
    }

    fn terms(&self, ny: usize, nx: usize) -> Vec<Term> {
        let along = |n: usize, k: usize| -> Vec<f64> {
            (0..n)
                .map(|i| legendre(self.degree, n, i as f64)[k])
                .collect()
        };
        let mut terms = Vec::new();
        for (i, j) in self.pairs() {
            terms.push(Term {
                y: along(ny, i),
                x: along(nx, j),
                x_degree: j,
            });
        }
        terms
    }

    pub fn fit(
        &self,
        threads: usize,
        reference: &Grid<f64>,
        science: &Grid<f64>,
        fit_pixels: &Grid<bool>,
    ) -> Result<Solution, String> {
        let (ny, nx) = (reference.ny, reference.nx);
        let terms = self.terms(ny, nx);
        let n = terms.len() * self.free() + 1;
        let mut pixels: Vec<usize> = Vec::new();
        for (p, fit) in fit_pixels.data.iter().enumerate() {
            if *fit {
                pixels.push(p);
            }
        }
        if pixels.is_empty() {
            return Err("no pixel to fit".to_string());
        }
        let total = pixels.len() as f64;
        let sums = self.sums(threads, &terms, reference, science, &pixels);
        let columns = n + 1;
        let mut matrix = Vec::with_capacity(n * n);
        let mut right = Vec::with_capacity(n);
        for column in sums.chunks_exact(columns).take(n) {
            for v in &column[..n] {
                matrix.push(*v / total);
            }
            right.push(column[n] / total);
        }
        let factor = Factor::new(&matrix, n)?;
        let unknowns = conjugate_gradients(&matrix, &factor, &right)?;
        Ok(Solution {
            model: *self,
            ny,
            nx,
            unknowns,
        })
    }

    fn sums(
        &self,
        threads: usize,
        terms: &[Term],
        reference: &Grid<f64>,
        science: &Grid<f64>,
        pixels: &[usize],
    ) -> Vec<f64> {
        let columns = terms.len() * self.free() + 2;
        let share = pixels.len().div_ceil(threads).next_multiple_of(CHUNK);
        let mut parts: Vec<(&[usize], Vec<f64>)> = Vec::new();
        for part in pixels.chunks(share) {
            parts.push((part, vec![0.0; columns * columns]));
        }
        let work: Vec<&mut (&[usize], Vec<f64>)> = parts.iter_mut().collect();
        each(
            threads,
            work,
            || vec![0.0; columns * CHUNK],
            |rows, _, part| {
                for pixels in part.0.chunks(CHUNK) {
                    self.fill_columns(terms, reference, science, pixels, rows);
                    add_products(rows, columns, &mut part.1);
                }
            },
        );
        let mut sums = vec![0.0; columns * columns];
        for (_, part) in &parts {
            for (s, v) in sums.iter_mut().zip(part) {
                *s += *v;
            }
        }
        sums
    }

    fn fill_columns(
        &self,
        terms: &[Term],
        reference: &Grid<f64>,
        science: &Grid<f64>,
        pixels: &[usize],
        rows: &mut [f64],
    ) {
        let (nx, hw, side) = (reference.nx, self.half_width, self.side());
        let center = side * side / 2;
        let mut columns = rows.chunks_exact_mut(CHUNK);
        for term in terms {
            for a in 0..side * side {
                if a == center {
                    continue;
                }
                let Some(column) = columns.next() else {
                    return;
                };
                let (up, left) = (a / side, a % side);
                for (out, p) in column.iter_mut().zip(pixels) {
                    let from = *p + hw * nx + hw - up * nx - left;
                    let mut there = reference.data[from];
                    let mut here = reference.data[*p];
                    if self.degree > 0 {
                        there *= term.y[from / nx] * term.x[from % nx];
                        here *= term.y[*p / nx] * term.x[*p % nx];
                    }
                    *out = there - here;
                }
                column[pixels.len()..].fill(0.0);
            }
        }
        for image in [reference, science] {
            let Some(column) = columns.next() else {
                return;
            };
            for (out, p) in column.iter_mut().zip(pixels) {
                *out = image.data[*p];
            }
            column[pixels.len()..].fill(0.0);
        }
    }
}

fn add_products(rows: &[f64], columns: usize, sums: &mut [f64]) {
    let column = |j: usize| &rows[j * CHUNK..(j + 1) * CHUNK];
    let mut j = 0;
    while j < columns {
        let wide = (columns - j).min(3);
        let mut i = j;
        while i < columns {
            let high = (columns - i).min(4);
            if wide == 3 && high == 4 {
                let left = [column(j), column(j + 1), column(j + 2)];
                let right = [column(i), column(i + 1), column(i + 2), column(i + 3)];
                let products = products(left, right);
                for (b, products) in products.iter().enumerate() {
                    let to = &mut sums[(j + b) * columns + i..(j + b) * columns + i + 4];
                    for (to, v) in to.iter_mut().zip(products) {
                        *to += *v;
                    }
                }
            } else {
                for b in j..j + wide {
                    for a in i..i + high {
                        sums[b * columns + a] += dot(column(b), column(a));
                    }
                }
            }
            i += high;
        }
        j += wide;
    }
}

#[inline(never)]
fn products(left: [&[f64]; 3], right: [&[f64]; 4]) -> [[f64; 4]; 3] {
    let zero = V::splat(0.0);
    let (mut s00, mut s01, mut s02, mut s03) = (zero, zero, zero, zero);
    let (mut s10, mut s11, mut s12, mut s13) = (zero, zero, zero, zero);
    let (mut s20, mut s21, mut s22, mut s23) = (zero, zero, zero, zero);
    let lefts = left[0].chunks_exact(4).zip(left[1].chunks_exact(4));
    let lefts = lefts.zip(left[2].chunks_exact(4));
    let rights = right[0].chunks_exact(4).zip(right[1].chunks_exact(4));
    let rights = rights.zip(right[2].chunks_exact(4).zip(right[3].chunks_exact(4)));
    for (((a, b), c), ((p, q), (r, s))) in lefts.zip(rights) {
        let (a, b, c) = (V::from_slice(a), V::from_slice(b), V::from_slice(c));
        let (p, q) = (V::from_slice(p), V::from_slice(q));
        let (r, s) = (V::from_slice(r), V::from_slice(s));
        s00 = a.mul_add(p, s00);
        s10 = b.mul_add(p, s10);
        s20 = c.mul_add(p, s20);
        s01 = a.mul_add(q, s01);
        s11 = b.mul_add(q, s11);
        s21 = c.mul_add(q, s21);
        s02 = a.mul_add(r, s02);
        s12 = b.mul_add(r, s12);
        s22 = c.mul_add(r, s22);
        s03 = a.mul_add(s, s03);
        s13 = b.mul_add(s, s13);
        s23 = c.mul_add(s, s23);
    }
    [
        [total(s00), total(s01), total(s02), total(s03)],
        [total(s10), total(s11), total(s12), total(s13)],
        [total(s20), total(s21), total(s22), total(s23)],
    ]
}

fn total(v: V) -> f64 {
    v[0] + v[1] + v[2] + v[3]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (a, b) in a.iter().zip(b) {
        sum += *a * *b;
    }
    sum
}

struct Factor {
    n: usize,
    scale: Vec<f64>,
    lower: Vec<f64>,
}

impl Factor {
    fn new(matrix: &[f64], n: usize) -> Result<Factor, String> {
        let mut scale = Vec::with_capacity(n);
        for i in 0..n {
            scale.push(1.0 / matrix[i * n + i].sqrt());
        }
        if !scale.iter().all(|s| s.is_finite()) {
            return Err("the fitted pixels do not constrain the kernel".to_string());
        }
        let mut lower = vec![0.0; n * n];
        for i in 0..n {
            let (above, rest) = lower.split_at_mut(i * n);
            let row = &mut rest[..n];
            for j in 0..i + 1 {
                let value = matrix[j * n + i] * scale[i] * scale[j];
                if j < i {
                    let other = &above[j * n..(j + 1) * n];
                    row[j] = (value - dot(&row[..j], &other[..j])) / other[j];
                } else {
                    let left = value - dot(&row[..j], &row[..j]);
                    row[j] = left.sqrt();
                    if !(row[j] > STEADY) {
                        return Err("the fit is too close to singular for this port".to_string());
                    }
                }
            }
        }
        Ok(Factor { n, scale, lower })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x: Vec<f64> = b.iter().zip(&self.scale).map(|(b, s)| *b * *s).collect();
        for i in 0..n {
            let row = &self.lower[i * n..(i + 1) * n];
            x[i] = (x[i] - dot(&row[..i], &x[..i])) / row[i];
        }
        for i in (0..n).rev() {
            let row = &self.lower[i * n..(i + 1) * n];
            let value = x[i] / row[i];
            x[i] = value;
            for (x, l) in x[..i].iter_mut().zip(row) {
                *x -= value * *l;
            }
        }
        for (x, s) in x.iter_mut().zip(&self.scale) {
            *x *= *s;
        }
        x
    }
}

fn symmetric_product(matrix: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0; n];
    for (j, column) in matrix.chunks_exact(n).enumerate() {
        out[j] += column[j] * x[j];
        for i in j + 1..n {
            out[i] += column[i] * x[j];
            out[j] += column[i] * x[i];
        }
    }
    out
}

fn conjugate_gradients(matrix: &[f64], near: &Factor, b: &[f64]) -> Result<Vec<f64>, String> {
    let mut x = near.solve(b);
    let start = dot(b, &x);
    if start == 0.0 {
        return Ok(x);
    }
    let product = symmetric_product(matrix, &x);
    let mut r: Vec<f64> = b.iter().zip(&product).map(|(b, a)| *b - *a).collect();
    let mut p = near.solve(&r);
    let mut rz = dot(&r, &p);
    let mut iterations = 0;
    while (rz / start).abs().sqrt() > TOLERANCE && iterations < MAX_ITERATIONS {
        let ap = symmetric_product(matrix, &p);
        let step = rz / dot(&p, &ap);
        for i in 0..x.len() {
            x[i] += step * p[i];
            r[i] -= step * ap[i];
        }
        let z = near.solve(&r);
        let next = dot(&r, &z);
        for (p, z) in p.iter_mut().zip(&z) {
            *p = *z + next / rz * *p;
        }
        rz = next;
        iterations += 1;
    }
    if !((rz / start).abs().sqrt() <= ACCEPTED) || !x.iter().all(|x| x.is_finite()) {
        return Err("the fit did not converge".to_string());
    }
    Ok(x)
}

impl Solution {
    pub fn scale(&self) -> f64 {
        self.unknowns[self.unknowns.len() - 1]
    }

    fn kernels(&self) -> Vec<Vec<f64>> {
        let (free, center) = (self.model.free(), self.model.free() / 2);
        let mut kernels = Vec::new();
        for values in self.unknowns.chunks_exact(free) {
            let mut kernel = values[..center].to_vec();
            kernel.push(-sum(values));
            kernel.extend_from_slice(&values[center..]);
            kernels.push(kernel);
        }
        kernels[0][center] += self.scale();
        kernels
    }

    pub fn kernel_at(&self, y: f64, x: f64) -> Grid<f64> {
        let side = self.model.side();
        let v = legendre(self.model.degree, self.ny, y);
        let u = legendre(self.model.degree, self.nx, x);
        let mut out = Grid::filled(side, side, 0.0);
        for ((i, j), kernel) in self.model.pairs().into_iter().zip(self.kernels()) {
            for (out, k) in out.data.iter_mut().zip(&kernel) {
                *out += v[i] * u[j] * *k;
            }
        }
        out
    }

    pub fn subtract(
        &self,
        threads: usize,
        reference: &Grid<f64>,
        science: &Grid<f64>,
    ) -> Grid<f64> {
        let (ny, nx, m, side) = (self.ny, self.nx, self.model.half_width, self.model.side());
        let kernels = self.kernels();
        let terms = self.model.terms(ny, nx);
        let mut out = Grid::filled(ny, nx, f64::NAN);
        let rows: Vec<&mut [f64]> = out.data.chunks_exact_mut(nx).collect();
        each(
            threads,
            rows,
            || (vec![0.0; nx + 2 * m], vec![0.0; side], vec![0.0; nx]),
            |(line, taps, sums): &mut (Vec<f64>, Vec<f64>, Vec<f64>), y, out| {
                if y < m || y + m >= ny {
                    return;
                }
                sums.fill(0.0);
                for a in 0..side {
                    let from = y + m - a;
                    for degree in 0..self.model.degree + 1 {
                        taps.fill(0.0);
                        let line_out = &mut line[m..m + nx];
                        for (term, kernel) in terms.iter().zip(&kernels) {
                            if term.x_degree != degree {
                                continue;
                            }
                            let kernel = &kernel[a * side..(a + 1) * side];
                            for (tap, k) in taps.iter_mut().zip(kernel) {
                                *tap += *k * term.y[from];
                            }
                        }
                        if degree == 0 {
                            line_out.copy_from_slice(reference.row(from));
                        } else if let Some(term) = terms.iter().find(|t| t.x_degree == degree) {
                            let pairs = reference.row(from).iter().zip(&term.x);
                            for (v, (r, f)) in line_out.iter_mut().zip(pairs) {
                                *v = *r * *f;
                            }
                        }
                        add_convolved(sums, line, taps);
                    }
                }
                let here = m..nx - m;
                let pairs = science.row(y)[here.clone()].iter().zip(&sums[here.clone()]);
                for (out, (s, v)) in out[here].iter_mut().zip(pairs) {
                    *out = *s - *v;
                }
            },
        );
        out
    }
}

fn add_convolved(out: &mut [f64], line: &[f64], taps: &[f64]) {
    let mut end = taps.len();
    for taps in taps.chunks(4) {
        if let [a, b, c, d] = taps {
            add_four(out, &line[end - 4..], [*a, *b, *c, *d]);
        } else {
            for (i, tap) in taps.iter().enumerate() {
                for (out, v) in out.iter_mut().zip(&line[end - 1 - i..]) {
                    *out += *tap * *v;
                }
            }
        }
        end -= taps.len();
    }
}

fn add_four(out: &mut [f64], line: &[f64], taps: [f64; 4]) {
    let n = out.len();
    let whole = n / 4 * 4;
    let [a, b, c, d] = taps;
    let (va, vb) = (V::splat(a), V::splat(b));
    let (vc, vd) = (V::splat(c), V::splat(d));
    let (l0, l1, l2, l3) = (&line[..n], &line[1..n + 1], &line[2..n + 2], &line[3..n + 3]);
    let lines = l0.chunks_exact(4).zip(l1.chunks_exact(4));
    let lines = lines.zip(l2.chunks_exact(4).zip(l3.chunks_exact(4)));
    for (out, ((l0, l1), (l2, l3))) in out.chunks_exact_mut(4).zip(lines) {
        let sum = V::from_slice(l3).mul_add(va, V::from_slice(out));
        let sum = V::from_slice(l2).mul_add(vb, sum);
        let sum = V::from_slice(l1).mul_add(vc, sum);
        V::from_slice(l0).mul_add(vd, sum).copy_to_slice(out);
    }
    for x in whole..n {
        out[x] += a * l3[x] + b * l2[x] + c * l1[x] + d * l0[x];
    }
}
