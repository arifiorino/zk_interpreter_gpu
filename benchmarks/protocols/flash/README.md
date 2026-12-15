# FlashProve forward coset NTT

This benchmark runs the native Goldilocks `SlabEncoder::store` on one
unmasked row of N coefficients in FlashProve's point order. The input is
`1 + (17*i + 3) % 65521`. Each mode discards one warmup and times five
individual transforms with CUDA synchronization. Every output, including
the warmup, must agree element by element with the native CPU encoder.

* `coset_ntt` starts with the input on the GPU and includes the row
  descriptor transfer. It copies the output back after timing.
* `coset_ntt_host` includes both input and output transfers.

Build and run from the workspace root with one H100 visible.

```bash
bash benchmarks/protocols/flash/build.sh
benchmarks/protocols/build/primitives/flash       # k = 10, 12, …, 22
benchmarks/protocols/build/primitives/flash 25    # N = 2^25 only
```

Single-size runs accept k from 10 through the GPU encoder limit of 30.
The unmodified encoder allocates a 16-row workspace. Including the
input, output and transform table, the main allocations total 152N
GPU bytes. Allow extra space for the CUDA context and allocation overhead.
At k = 26, 27, 28, 29 and 30 this amounts to 9.5, 19, 38, 76 and 152 GiB.
The largest size exceeds a 95,830 MiB H100. CPU reference generation
uses about 40N host bytes at peak.

The single-size mode exits with code 3 if the main GPU arrays cannot
fit and logs peak CUDA pool usage after successful validation. Timings
go to stdout as `flash,operation,k,k,trial,milliseconds`.
