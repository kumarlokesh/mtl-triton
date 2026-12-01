# Changelog

## 0.1.0

The first release: a Triton backend plugin that compiles unmodified
`@triton.jit` kernels to Metal Shading Language and runs them on Apple silicon
GPUs, on PyTorch MPS tensors.

**Platforms.** macOS 26 or later on Apple silicon; Python 3.12 or later;
PyTorch 2.14 or 2.15; Triton 3.9.0 built from source at its `v3.9.0` tag (see
"Install" in the README).

**What runs**

- Triton's tutorial kernels, unmodified: vector add, fused softmax, layer norm,
  matrix multiplication and fused attention (forward), autotuned where the
  tutorials autotune.
- Elementwise arithmetic in fp32, fp16, bf16 and integers; reductions, scans,
  sorting and view ops; `tl.dot` on the GPU's SIMD-group matrices (fp32, fp16
  and bf16 inputs; int8 on a slower path); atomics; `device_print` and
  `device_assert`; 127 of libdevice's 198 functions; early returns.
- kvkernels 0.1.0's KV-cache and decode-attention kernels: paged KV gather and
  scatter, attention-state merges, and shared-prefix decode attention with its
  planning on the GPU.

**Conformance.** 7,275 of the 7,961 in-scope tests of Triton 3.9.0's language
test suite pass (91.4%), with no wrong results and no crashes; 65.3% of every
test that ran, counting those that need fp64, fp8 or CUDA.
`conformance/README.md` has the method and every failure by cause.

**What does not run**

- fp64 and fp8, which Apple GPUs and MPS lack; `tl.dot_scaled`; tensor
  descriptors and tuple arguments; kernels with more than 31 runtime arguments;
  loads and stores through pointers made from integers; Gluon kernels; more
  than one CTA per program. Each fails at compile time with an error that names
  it. `docs/metal-notes.md` lists every difference from Triton on other GPUs.

**Performance** on an M4 Pro (`results/README.md` has every number and its
environment): memory-bound kernels reach the measured copy bandwidth (about
220 GB/s) except layer norm on wide rows; matmul and attention reach about 70%
of PyTorch MPS's speed; shared-prefix decode attention from kvkernels runs 2.2x
faster than MLX's dense attention on the same batch.
