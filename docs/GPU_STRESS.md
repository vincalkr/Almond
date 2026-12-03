# gpu_stress: stability test for overclocked / undervolted cards

`build-gpu/gpu_stress` (source `tools/gpu/gpu_stress.hip`, built by `./build.sh`) checks whether an RX 7900 XTX
(gfx1100) computes and stores correctly at its current clocks and voltage. It does not only wait for a crash: every
result is compared, and a single wrong bit is counted as an error.

## Tests

- `mem`: the free VRAM (`--mem-frac`, 0.92 of it by default) in 256 MiB blocks. Each round writes one of five
  patterns (hashed per index, 0x55555555, 0xAAAAAAAA, index xor seed, a second hash), reads it back while writing
  its inverse, then reads the inverse. Errors print the offset, the value read, the value expected and the bits that
  changed.
- `alu`: 4096 steps of FP32 FMA and integer (multiply, xor, shift, rotate) chains per thread, 2048 threads per CU.
  Round 0 is compared bit for bit with the same chain on the CPU (IEEE `fmaf`, built with `-ffp-contract=off`);
  later rounds with round 0.
- `wmma`: the matrix cores (`v_wmma_f32_16x16x16_f16`), 64 waves per CU, 2048 accumulations of 16x16x16 tiles with
  values -2..2. Their f32 sums are not IEEE-exact (off from the CPU by up to about 0.002 on these sums), but they
  are the same every run: round 0 is checked against the CPU with a tolerance (1e-5 relative + 0.1), which catches a
  wrong element or lane, and becomes the golden copy that every later round must match bit for bit.

The cards are tested in parallel, one thread each. With `--gpu all` every gfx1100 device is used.

## Use

```
./stop.sh                                   # the server holds most of the VRAM: the test only covers free memory
build-gpu/gpu_stress --gpu all --seconds 1800
build-gpu/gpu_stress --gpu 1 --tests wmma,alu --seconds 600
```

Exit code: 0 no errors, 1 errors found, 2 HIP error (a driver reset or a lost device also ends here). A short pass
says little about an undervolt: errors tend to appear once the card is hot, so run 30-60 minutes; one error means
the setting is not stable.

## Measured

2026-12-03, both cards, 20 s, with the server loaded: card 0 tested 6.5 GiB of VRAM (299 rounds, 7,774 GiB moved),
card 1 0.25 GiB (0.8 GiB free; 2,038 rounds); no errors on either.
