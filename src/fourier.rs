use std::f64::consts::PI;
use std::simd::prelude::*;
use std::simd::StdFloat;

use crate::grid::Grid;
use crate::parallel::each;

pub const LANES: usize = 4;
pub type V = Simd<f64, 4>;

#[derive(Clone, Copy)]
pub struct C {
    pub re: V,
    pub im: V,
}

impl C {
    pub fn zero() -> C {
        C {
            re: V::splat(0.0),
            im: V::splat(0.0),
        }
    }

    #[inline(always)]
    pub fn plus(self, other: C) -> C {
        C {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline(always)]
    fn minus(self, other: C) -> C {
        C {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline(always)]
    fn turned(self) -> C {
        C {
            re: self.im,
            im: -self.re,
        }
    }

    #[inline(always)]
    pub fn times(self, w: C) -> C {
        C {
            re: self.re.mul_add(w.re, -(self.im * w.im)),
            im: self.re.mul_add(w.im, self.im * w.re),
        }
    }

    #[inline(always)]
    pub fn scaled(self, by: V) -> C {
        C {
            re: self.re * by,
            im: self.im * by,
        }
    }

    #[inline(always)]
    fn add_scaled(self, other: C, by: V) -> C {
        C {
            re: other.re.mul_add(by, self.re),
            im: other.im.mul_add(by, self.im),
        }
    }

    #[inline(always)]
    pub fn swapped(self) -> C {
        C {
            re: self.im,
            im: self.re,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Turn {
    re: f64,
    im: f64,
}

impl Turn {
    fn new(k: usize, n: usize) -> Turn {
        let (sin, cos) = (2.0 * PI * (k % n) as f64 / n as f64).sin_cos();
        Turn { re: cos, im: -sin }
    }

    #[inline(always)]
    fn splat(self) -> C {
        C {
            re: V::splat(self.re),
            im: V::splat(self.im),
        }
    }
}

#[inline(always)]
fn two(a: C, b: C) -> [C; 2] {
    [a.plus(b), a.minus(b)]
}

#[inline(always)]
fn three(a: C, b: C, c: C) -> [C; 3] {
    let sum = b.plus(c);
    let across = b.minus(c).turned().scaled(V::splat(0.866_025_403_784_438_6));
    let middle = a.add_scaled(sum, V::splat(-0.5));
    [a.plus(sum), middle.plus(across), middle.minus(across)]
}

#[inline(always)]
fn four(a: C, b: C, c: C, d: C) -> [C; 4] {
    let (s, t) = (a.plus(c), a.minus(c));
    let (u, v) = (b.plus(d), b.minus(d).turned());
    [s.plus(u), t.plus(v), s.minus(u), t.minus(v)]
}

#[inline(always)]
fn five(a: C, b: C, c: C, d: C, e: C) -> [C; 5] {
    let (c1, c2) = (0.309_016_994_374_947_45, -0.809_016_994_374_947_5);
    let (s1, s2) = (0.951_056_516_295_153_5, 0.587_785_252_292_473_1);
    let (s, t) = (b.plus(e), c.plus(d));
    let (u, v) = (b.minus(e).turned(), c.minus(d).turned());
    let near = a.add_scaled(s, V::splat(c1)).add_scaled(t, V::splat(c2));
    let far = a.add_scaled(s, V::splat(c2)).add_scaled(t, V::splat(c1));
    let near_across = u.scaled(V::splat(s1)).add_scaled(v, V::splat(s2));
    let far_across = u.scaled(V::splat(s2)).add_scaled(v, V::splat(-s1));
    [
        a.plus(s).plus(t),
        near.plus(near_across),
        far.plus(far_across),
        far.minus(far_across),
        near.minus(near_across),
    ]
}

struct Stage {
    radix: usize,
    turns: Vec<Turn>,
}

pub struct Plan {
    stages: Vec<Stage>,
}

impl Plan {
    pub fn new(n: usize) -> Plan {
        let mut stages = Vec::new();
        let mut left = n;
        while left > 1 {
            let radix = if left % 4 == 0 {
                4
            } else if left % 2 == 0 {
                2
            } else if left % 3 == 0 {
                3
            } else if left % 5 == 0 {
                5
            } else {
                panic!("a transform of {n} values")
            };
            let mut turns = Vec::new();
            for p in 0..left / radix {
                for k in 1..radix {
                    turns.push(Turn::new(p * k, left));
                }
            }
            stages.push(Stage { radix, turns });
            left /= radix;
        }
        Plan { stages }
    }

    pub fn run(&self, data: &mut [C], scratch: &mut [C]) {
        let Some((last, others)) = self.stages.split_last() else {
            return;
        };
        let mut stride = 1;
        let mut in_data = true;
        for stage in others {
            if in_data {
                stage.pass(data, scratch, stride);
            } else {
                stage.pass(scratch, data, stride);
            }
            in_data = !in_data;
            stride *= stage.radix;
        }
        if in_data {
            last.finish_in_place(data);
        } else {
            last.finish(scratch, data);
        }
    }
}

impl Stage {
    fn pass(&self, from: &[C], to: &mut [C], stride: usize) {
        match self.radix {
            2 => pass_2(&self.turns, from, to, stride),
            3 => pass_3(&self.turns, from, to, stride),
            4 => pass_4(&self.turns, from, to, stride),
            _ => pass_5(&self.turns, from, to, stride),
        }
    }

    fn finish(&self, from: &[C], to: &mut [C]) {
        let s = from.len() / self.radix;
        match self.radix {
            2 => {
                let (a, b) = from.split_at(s);
                let (to_a, to_b) = to.split_at_mut(s);
                for i in 0..s {
                    let [p, q] = two(a[i], b[i]);
                    to_a[i] = p;
                    to_b[i] = q;
                }
            }
            3 => {
                let (a, rest) = from.split_at(s);
                let (b, c) = rest.split_at(s);
                let (to_a, rest) = to.split_at_mut(s);
                let (to_b, to_c) = rest.split_at_mut(s);
                for i in 0..s {
                    let [p, q, r] = three(a[i], b[i], c[i]);
                    to_a[i] = p;
                    to_b[i] = q;
                    to_c[i] = r;
                }
            }
            4 => {
                let (ab, cd) = from.split_at(2 * s);
                let ((a, b), (c, d)) = (ab.split_at(s), cd.split_at(s));
                let (ab, cd) = to.split_at_mut(2 * s);
                let ((to_a, to_b), (to_c, to_d)) = (ab.split_at_mut(s), cd.split_at_mut(s));
                for i in 0..s {
                    let [p, q, r, t] = four(a[i], b[i], c[i], d[i]);
                    to_a[i] = p;
                    to_b[i] = q;
                    to_c[i] = r;
                    to_d[i] = t;
                }
            }
            _ => {
                let (a, rest) = from.split_at(s);
                let (bc, de) = rest.split_at(2 * s);
                let ((b, c), (d, e)) = (bc.split_at(s), de.split_at(s));
                let (to_a, rest) = to.split_at_mut(s);
                let (bc, de) = rest.split_at_mut(2 * s);
                let ((to_b, to_c), (to_d, to_e)) = (bc.split_at_mut(s), de.split_at_mut(s));
                for i in 0..s {
                    let [p, q, r, t, u] = five(a[i], b[i], c[i], d[i], e[i]);
                    to_a[i] = p;
                    to_b[i] = q;
                    to_c[i] = r;
                    to_d[i] = t;
                    to_e[i] = u;
                }
            }
        }
    }

    fn finish_in_place(&self, data: &mut [C]) {
        let s = data.len() / self.radix;
        match self.radix {
            2 => {
                let (a, b) = data.split_at_mut(s);
                for i in 0..s {
                    let [p, q] = two(a[i], b[i]);
                    a[i] = p;
                    b[i] = q;
                }
            }
            3 => {
                let (a, rest) = data.split_at_mut(s);
                let (b, c) = rest.split_at_mut(s);
                for i in 0..s {
                    let [p, q, r] = three(a[i], b[i], c[i]);
                    a[i] = p;
                    b[i] = q;
                    c[i] = r;
                }
            }
            4 => {
                let (ab, cd) = data.split_at_mut(2 * s);
                let ((a, b), (c, d)) = (ab.split_at_mut(s), cd.split_at_mut(s));
                for i in 0..s {
                    let [p, q, r, t] = four(a[i], b[i], c[i], d[i]);
                    a[i] = p;
                    b[i] = q;
                    c[i] = r;
                    d[i] = t;
                }
            }
            _ => {
                let (a, rest) = data.split_at_mut(s);
                let (bc, de) = rest.split_at_mut(2 * s);
                let ((b, c), (d, e)) = (bc.split_at_mut(s), de.split_at_mut(s));
                for i in 0..s {
                    let [p, q, r, t, u] = five(a[i], b[i], c[i], d[i], e[i]);
                    a[i] = p;
                    b[i] = q;
                    c[i] = r;
                    d[i] = t;
                    e[i] = u;
                }
            }
        }
    }
}

fn pass_2(turns: &[Turn], from: &[C], to: &mut [C], stride: usize) {
    let (a, b) = from.split_at(from.len() / 2);
    let parts = a.chunks_exact(stride).zip(b.chunks_exact(stride));
    for ((to, (a, b)), w) in to.chunks_exact_mut(2 * stride).zip(parts).zip(turns) {
        let (to_a, to_b) = to.split_at_mut(stride);
        let w = w.splat();
        for i in 0..stride {
            let [p, q] = two(a[i], b[i]);
            to_a[i] = p;
            to_b[i] = q.times(w);
        }
    }
}

fn pass_3(turns: &[Turn], from: &[C], to: &mut [C], stride: usize) {
    let third = from.len() / 3;
    let (a, rest) = from.split_at(third);
    let (b, c) = rest.split_at(third);
    let groups = to.chunks_exact_mut(3 * stride).zip(turns.chunks_exact(2));
    for (p, (to, w)) in groups.enumerate() {
        let here = p * stride..(p + 1) * stride;
        let (a, b, c) = (&a[here.clone()], &b[here.clone()], &c[here]);
        let (to_a, rest) = to.split_at_mut(stride);
        let (to_b, to_c) = rest.split_at_mut(stride);
        let (w1, w2) = (w[0].splat(), w[1].splat());
        for i in 0..stride {
            let [p, q, r] = three(a[i], b[i], c[i]);
            to_a[i] = p;
            to_b[i] = q.times(w1);
            to_c[i] = r.times(w2);
        }
    }
}

fn pass_4(turns: &[Turn], from: &[C], to: &mut [C], stride: usize) {
    let half = from.len() / 2;
    let (ab, cd) = from.split_at(half);
    let ((a, b), (c, d)) = (ab.split_at(half / 2), cd.split_at(half / 2));
    let groups = to.chunks_exact_mut(4 * stride).zip(turns.chunks_exact(3));
    if stride == 1 {
        for (p, (to, w)) in groups.enumerate() {
            let [q, r, s, t] = four(a[p], b[p], c[p], d[p]);
            to[0] = q;
            to[1] = r.times(w[0].splat());
            to[2] = s.times(w[1].splat());
            to[3] = t.times(w[2].splat());
        }
        return;
    }
    for (p, (to, w)) in groups.enumerate() {
        let here = p * stride..(p + 1) * stride;
        let (a, b) = (&a[here.clone()], &b[here.clone()]);
        let (c, d) = (&c[here.clone()], &d[here]);
        let (ab, cd) = to.split_at_mut(2 * stride);
        let ((to_a, to_b), (to_c, to_d)) = (ab.split_at_mut(stride), cd.split_at_mut(stride));
        let (w1, w2, w3) = (w[0].splat(), w[1].splat(), w[2].splat());
        for i in 0..stride {
            let [q, r, s, t] = four(a[i], b[i], c[i], d[i]);
            to_a[i] = q;
            to_b[i] = r.times(w1);
            to_c[i] = s.times(w2);
            to_d[i] = t.times(w3);
        }
    }
}

fn pass_5(turns: &[Turn], from: &[C], to: &mut [C], stride: usize) {
    let fifth = from.len() / 5;
    let (a, rest) = from.split_at(fifth);
    let (bc, de) = rest.split_at(2 * fifth);
    let ((b, c), (d, e)) = (bc.split_at(fifth), de.split_at(fifth));
    let groups = to.chunks_exact_mut(5 * stride).zip(turns.chunks_exact(4));
    for (p, (to, w)) in groups.enumerate() {
        let here = p * stride..(p + 1) * stride;
        let (a, b, c) = (&a[here.clone()], &b[here.clone()], &c[here.clone()]);
        let (d, e) = (&d[here.clone()], &e[here]);
        let (to_a, rest) = to.split_at_mut(stride);
        let (bc, de) = rest.split_at_mut(2 * stride);
        let ((to_b, to_c), (to_d, to_e)) = (bc.split_at_mut(stride), de.split_at_mut(stride));
        let (w1, w2) = (w[0].splat(), w[1].splat());
        let (w3, w4) = (w[2].splat(), w[3].splat());
        for i in 0..stride {
            let [q, r, s, t, u] = five(a[i], b[i], c[i], d[i], e[i]);
            to_a[i] = q;
            to_b[i] = r.times(w1);
            to_c[i] = s.times(w2);
            to_d[i] = t.times(w3);
            to_e[i] = u.times(w4);
        }
    }
}

#[inline(always)]
fn transposed(a: V, b: V, c: V, d: V) -> [V; 4] {
    let (ab, cd) = (
        simd_swizzle!(a, b, [0, 4, 2, 6]),
        simd_swizzle!(c, d, [0, 4, 2, 6]),
    );
    let (ef, gh) = (
        simd_swizzle!(a, b, [1, 5, 3, 7]),
        simd_swizzle!(c, d, [1, 5, 3, 7]),
    );
    [
        simd_swizzle!(ab, cd, [0, 1, 4, 5]),
        simd_swizzle!(ef, gh, [0, 1, 4, 5]),
        simd_swizzle!(ab, cd, [2, 3, 6, 7]),
        simd_swizzle!(ef, gh, [2, 3, 6, 7]),
    ]
}

pub type Spectrum = Vec<C>;

pub struct Fft2 {
    pub n0: usize,
    pub n1: usize,
    pub groups: usize,
    column: Plan,
    row: Plan,
    turns: Vec<Turn>,
}

pub struct Work {
    rows: Vec<f64>,
    line: Vec<C>,
    scratch: Vec<C>,
}

impl Fft2 {
    pub fn new(n0: usize, n1: usize) -> Fft2 {
        assert!(n1 % 2 == 0);
        let half = n1 / 2;
        Fft2 {
            n0,
            n1,
            groups: (half + 1).div_ceil(LANES),
            column: Plan::new(n0),
            row: Plan::new(half),
            turns: (0..half / 2 + 1).map(|k| Turn::new(k, n1)).collect(),
        }
    }

    pub fn work(&self) -> Work {
        Work {
            rows: vec![0.0; LANES * self.n1],
            line: vec![C::zero(); LANES * self.groups],
            scratch: vec![C::zero(); self.n0.max(self.n1 / 2)],
        }
    }

    fn forward_line(&self, work: &mut Work) {
        let half = self.n1 / 2;
        let Work {
            rows,
            line,
            scratch,
        } = work;
        let (ab, cd) = rows.split_at(2 * self.n1);
        let ((a, b), (c, d)) = (ab.split_at(self.n1), cd.split_at(self.n1));
        let pixels = a.chunks_exact(4).zip(b.chunks_exact(4));
        let pixels = pixels.zip(c.chunks_exact(4).zip(d.chunks_exact(4)));
        for (to, ((a, b), (c, d))) in line.chunks_exact_mut(2).zip(pixels) {
            let load = |row: &[f64]| V::from_slice(row);
            let [p, q, r, s] = transposed(load(a), load(b), load(c), load(d));
            to[0] = C { re: p, im: q };
            to[1] = C { re: r, im: s };
        }
        if half % 2 == 1 {
            let at = |x: usize| V::from_array([a[x], b[x], c[x], d[x]]);
            line[half - 1] = C {
                re: at(self.n1 - 2),
                im: at(self.n1 - 1),
            };
        }
        self.row.run(&mut line[..half], &mut scratch[..half]);

        let first = line[0];
        line[0] = C {
            re: first.re + first.im,
            im: V::splat(0.0),
        };
        line[half] = C {
            re: first.re - first.im,
            im: V::splat(0.0),
        };
        let one_half = V::splat(0.5);
        for k in 1..half / 2 + 1 {
            let (z, y) = (line[k], line[half - k]);
            let even = C {
                re: z.re + y.re,
                im: z.im - y.im,
            };
            let odd = C {
                re: z.re - y.re,
                im: z.im + y.im,
            };
            let odd = odd.turned().times(self.turns[k].splat());
            line[k] = even.plus(odd).scaled(one_half);
            line[half - k] = C {
                re: (even.re - odd.re) * one_half,
                im: (odd.im - even.im) * one_half,
            };
        }
        for rest in &mut line[half + 1..] {
            *rest = C::zero();
        }
    }

    // Re and im swapped on the way in and out: the forward plan then does the inverse.
    fn inverse_line(&self, work: &mut Work) {
        let half = self.n1 / 2;
        let Work {
            rows,
            line,
            scratch,
        } = work;
        let (first, last) = (line[0].im, line[half].im);
        line[0] = C {
            re: first - last,
            im: first + last,
        };
        for k in 1..half / 2 + 1 {
            let (z, y) = (line[k].swapped(), line[half - k].swapped());
            let even = C {
                re: z.re + y.re,
                im: z.im - y.im,
            };
            let odd = C {
                re: z.re - y.re,
                im: z.im + y.im,
            };
            let w = self.turns[k];
            let odd = odd.times(
                Turn {
                    re: w.im,
                    im: w.re,
                }
                .splat(),
            );
            line[k] = even.plus(odd).swapped();
            line[half - k] = C {
                re: odd.im - even.im,
                im: even.re - odd.re,
            };
        }
        self.row.run(&mut line[..half], &mut scratch[..half]);

        let (ab, cd) = rows.split_at_mut(2 * self.n1);
        let ((a, b), (c, d)) = (ab.split_at_mut(self.n1), cd.split_at_mut(self.n1));
        if half % 2 == 1 {
            let z = line[half - 1];
            for (lane, row) in [&mut *a, &mut *b, &mut *c, &mut *d].into_iter().enumerate() {
                row[self.n1 - 2] = z.im[lane];
                row[self.n1 - 1] = z.re[lane];
            }
        }
        let pixels = a.chunks_exact_mut(4).zip(b.chunks_exact_mut(4));
        let pixels = pixels.zip(c.chunks_exact_mut(4).zip(d.chunks_exact_mut(4)));
        for (from, ((a, b), (c, d))) in line.chunks_exact(2).zip(pixels) {
            let [p, q, r, s] = transposed(from[0].im, from[0].re, from[1].im, from[1].re);
            p.copy_to_slice(a);
            q.copy_to_slice(b);
            r.copy_to_slice(c);
            s.copy_to_slice(d);
        }
    }

    pub fn forward_rows(
        &self,
        spectrum: &mut Spectrum,
        work: &mut Work,
        fill: impl Fn(usize, &mut [f64]) -> bool,
    ) {
        let n0 = self.n0;
        spectrum.resize(self.groups * n0, C::zero());
        for first in (0..n0).step_by(LANES) {
            let height = LANES.min(n0 - first);
            if !self.fill_line(first, work, &fill) {
                for column in spectrum.chunks_exact_mut(n0) {
                    column[first..first + height].fill(C::zero());
                }
                continue;
            }
            let columns = spectrum.chunks_exact_mut(n0);
            for (column, line) in columns.zip(work.line.chunks_exact(LANES)) {
                let turned = transposed_line(line);
                column[first..first + height].copy_from_slice(&turned[..height]);
            }
        }
        for column in spectrum.chunks_exact_mut(n0) {
            self.column.run(column, &mut work.scratch[..n0]);
        }
    }

    fn fill_line(
        &self,
        first: usize,
        work: &mut Work,
        fill: &impl Fn(usize, &mut [f64]) -> bool,
    ) -> bool {
        let mut empty = true;
        for (i, row) in work.rows.chunks_exact_mut(self.n1).enumerate() {
            if first + i < self.n0 && fill(first + i, row) {
                empty = false;
            } else {
                row.fill(0.0);
            }
        }
        if !empty {
            self.forward_line(work);
        }
        !empty
    }

    pub fn inverse_rows(
        &self,
        spectrum: &mut Spectrum,
        work: &mut Work,
        mut take: impl FnMut(usize, &[f64]),
    ) {
        let n0 = self.n0;
        for column in spectrum.chunks_exact_mut(n0) {
            self.column.run(column, &mut work.scratch[..n0]);
        }
        for first in (0..n0).step_by(LANES) {
            self.take_line(first, spectrum, work, &mut take);
        }
    }

    fn take_line(
        &self,
        first: usize,
        spectrum: &Spectrum,
        work: &mut Work,
        take: &mut impl FnMut(usize, &[f64]),
    ) {
        let n0 = self.n0;
        let height = LANES.min(n0 - first);
        let columns = spectrum.chunks_exact(n0);
        for (column, line) in columns.zip(work.line.chunks_exact_mut(LANES)) {
            let mut four = [C::zero(); LANES];
            four[..height].copy_from_slice(&column[first..first + height]);
            line.copy_from_slice(&transposed_line(&four));
        }
        self.inverse_line(work);
        let norm = V::splat(1.0 / (n0 * self.n1) as f64);
        for (i, row) in work.rows.chunks_exact_mut(self.n1).take(height).enumerate() {
            for four in row.chunks_exact_mut(LANES) {
                (V::from_slice(four) * norm).copy_to_slice(four);
            }
            if self.n1 % LANES != 0 {
                row[self.n1 - 2] *= norm[0];
                row[self.n1 - 1] *= norm[0];
            }
            take(first + i, row);
        }
    }

    pub fn forward(
        &self,
        threads: usize,
        fill: impl Fn(usize, &mut [f64]) -> bool + Sync,
    ) -> Spectrum {
        let mut spectrum = Vec::new();
        if threads <= 1 {
            self.forward_rows(&mut spectrum, &mut self.work(), fill);
            return spectrum;
        }
        let n0 = self.n0;
        let width = self.groups * LANES;
        let mut lines = vec![C::zero(); n0.div_ceil(LANES) * width];
        let strips: Vec<&mut [C]> = lines.chunks_exact_mut(width).collect();
        each(
            threads,
            strips,
            || self.work(),
            |work, i, out| {
                if self.fill_line(i * LANES, work, &fill) {
                    let parts = out.chunks_exact_mut(LANES);
                    for (out, line) in parts.zip(work.line.chunks_exact(LANES)) {
                        out.copy_from_slice(&transposed_line(line));
                    }
                }
            },
        );
        spectrum.resize(self.groups * n0, C::zero());
        let columns: Vec<&mut [C]> = spectrum.chunks_exact_mut(n0).collect();
        each(
            threads,
            columns,
            || vec![C::zero(); n0],
            |scratch, g, column| {
                for (out, line) in column.chunks_mut(LANES).zip(lines.chunks_exact(width)) {
                    out.copy_from_slice(&line[g * LANES..g * LANES + out.len()]);
                }
                self.column.run(column, scratch);
            },
        );
        spectrum
    }

    pub fn inverse(&self, threads: usize, mut spectrum: Spectrum) -> Grid<f64> {
        let (n0, n1) = (self.n0, self.n1);
        let mut image = Grid::filled(n0, n1, 0.0);
        if threads <= 1 {
            self.inverse_rows(&mut spectrum, &mut self.work(), |y, row| {
                image.row_mut(y).copy_from_slice(row);
            });
            return image;
        }
        let columns: Vec<&mut [C]> = spectrum.chunks_exact_mut(n0).collect();
        each(
            threads,
            columns,
            || vec![C::zero(); n0],
            |scratch, _, column| self.column.run(column, scratch),
        );
        let strips: Vec<&mut [f64]> = image.data.chunks_mut(LANES * n1).collect();
        each(
            threads,
            strips,
            || self.work(),
            |work, i, out| {
                let first = i * LANES;
                self.take_line(first, &spectrum, work, &mut |y: usize, row: &[f64]| {
                    out[(y - first) * n1..(y - first + 1) * n1].copy_from_slice(row);
                });
            },
        );
        image
    }

    pub fn kernel(&self, threads: usize, kernel: &Grid<f64>) -> Spectrum {
        let (h0, h1) = (kernel.ny / 2, kernel.nx / 2);
        self.forward(threads, |y, row| {
            let k = (y + h0) % self.n0;
            if k >= kernel.ny {
                return false;
            }
            row.fill(0.0);
            for (j, v) in kernel.row(k).iter().enumerate() {
                row[(j + self.n1 - h1) % self.n1] = *v;
            }
            true
        })
    }

    pub fn image(&self, threads: usize, image: &Grid<f64>) -> Spectrum {
        self.forward(threads, |y, row| {
            if y >= image.ny {
                return false;
            }
            row[..image.nx].copy_from_slice(image.row(y));
            row[image.nx..].fill(0.0);
            true
        })
    }
}

#[inline(always)]
fn transposed_line(line: &[C]) -> [C; 4] {
    let (a, b, c, d) = (line[0], line[1], line[2], line[3]);
    let re = transposed(a.re, b.re, c.re, d.re);
    let im = transposed(a.im, b.im, c.im, d.im);
    [
        C { re: re[0], im: im[0] },
        C { re: re[1], im: im[1] },
        C { re: re[2], im: im[2] },
        C { re: re[3], im: im[3] },
    ]
}

pub fn even_fast_size(n: usize) -> usize {
    let mut size = n.div_ceil(2).max(1);
    loop {
        let mut rest = size;
        for p in [2, 3, 5] {
            while rest % p == 0 {
                rest /= p;
            }
        }
        if rest == 1 {
            return 2 * size;
        }
        size += 1;
    }
}
