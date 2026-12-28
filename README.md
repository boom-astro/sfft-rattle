# sfft-rattle

A test port of [sfft-rs](https://github.com/boom-astro/sfft-rs) to [Rattle](https://github.com/anthropics/rattle), to compare the two on the same images. It is not meant for production.

It covers `subtract_pair` on CPUs: alignment, PSF matching, fit, repeated fit without what changed, subtraction, noise decorrelation and variance. The kernel can vary as a polynomial; the flux scale is constant and there is no background term. Reading FITS files, the sky, the PSFs and the masks stay in Rust.

The source is in Rattle's Rust dialect, so it also builds with rustc:

```sh
RUSTC_BOOTSTRAP=1 rustc -Zcrate-attr='feature(portable_simd)' --edition 2024 -C opt-level=3 -C target-cpu=x86-64-v3 -o port-rustc src/main.rs
```

## Comparing

`compare/` needs sfft-rs in a folder beside this one.

```sh
compare dump DIR pair.bin             # sfft-rs reads the FITS files and writes what both versions start from
compare run pair.bin rust.out 1       # sfft-rs
sfft-rattle pair.bin rattle.out 1 1   # this port: threads, repeats
compare compare rust.out rattle.out
```

## Citation and license

Please cite Hu et al. 2022, ApJ, 936, 157, for the algorithm. MIT license, as sfft-rs and [SFFT](https://github.com/thomasvrussell/sfft).
