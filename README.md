# sfft-rattle

A test port of [sfft-rs](https://github.com/boom-astro/sfft-rs) to [Rattle](https://github.com/anthropics/rattle), to compare the two on the same images. It is not meant for production.

It covers `subtract_pair` on CPUs: alignment, PSF matching, fit, repeated fit without what changed, subtraction, noise decorrelation and variance. The kernel can vary as a polynomial; the flux scale is constant and there is no background term. Reading FITS files, the sky, the PSFs and the masks stay in Rust.

## Results

8 pairs of 2,048 × 2,048 WISE images on an AMD EPYC 7763. Mean over the pairs of the best of 3 runs, in seconds per pair:

| | 1 core | 16 cores |
|---|---|---|
| sfft-rs before [its latest speedup](https://github.com/boom-astro/sfft-rs/pull/8) | 2.4 | 0.91 |
| sfft-rs | 1.5 | 0.67 |
| This port, built with Rattle | 2.4 | 0.75 |
| This port, built with rustc | 1.8 | 0.71 |

The images are the same as those of sfft-rs: as many pixels are fitted, and no pixel changes by more than 0.05% of the noise in 7 pairs and 0.2% in the last one.

## Building

Rattle has to be built from source first, with `./bootstrap.sh` in its `rattle` folder: about 3 hours on 32 cores. Then:

```sh
./build.sh RATTLE/rattle OUT   # writes OUT/sfft-rattle
```

This builds without proofs: nothing in the port is proved.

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
