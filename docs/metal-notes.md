# Writing Triton kernels for Metal

What differs from Triton on NVIDIA and AMD GPUs when a kernel runs on an Apple
GPU through mtl-triton. Everything not listed here behaves as Triton documents
it. A feature mtl-triton does not support fails at compile time with an error
that names it; it never compiles to wrong code.

## Atomics

`tl.atomic_add`, `atomic_max`, `atomic_min`, `atomic_and`, `atomic_or`,
`atomic_xor`, `atomic_xchg`, `atomic_cas`, `atomic_load`, `atomic_store` and
`atomic_poll` are supported, with these limits:

| | Supported | Error |
|---|---|---|
| 32-bit integers, fp32 | every operation | |
| fp16, bf16 | `atomic_add` | |
| 8- and 16-bit integers | `atomic_load`, `atomic_store`; on 16-bit also `atomic_cas` and the operations Triton allows on them | |
| int64, uint64 | `atomic_add`, `and`, `or`, `xor` whose result is not used; unsigned `max` and `min` whose result is not used, on global memory | a used result; signed `max`/`min`; `xchg`; `cas`; atomic loads and stores |
| fp64 | | always (Apple GPUs have no fp64) |

Metal has no 64-bit atomic that returns the old value. A 64-bit `atomic_add`
whose result is unused is done as two 32-bit atomics with a carry: the sum is
exact once the kernel has finished, but another thread reading the location
while the kernel runs can see a value that was never stored.

**Memory semantics.** Metal's atomics are relaxed only. Triton's default,
`sem="acq_rel"`, adds a fence and a threadgroup barrier on each side of the
atomic. Measured on an M4 Pro, that costs about 15% on a histogram of
`atomic_add` (13.3 vs 15.9 G atomics/s) and halves a scalar counter's rate.
Pass `sem="relaxed"` where the kernel does not need the ordering, as on other
GPUs.

**Locks.** A spin lock between running programs works: a lock taken with
`atomic_cas` and released by the program that holds it, as in Triton's
layer-norm tutorial. Waiting for a program that has not started yet does not:
Apple GPUs (before Apple11) guarantee no forward progress between programs, so
a program that spins on a flag a later program sets can hang the GPU.
`atomic_poll` with `timeout_ns` is an error, because Metal kernels have no
clock.

## `tl.dot`

`tl.dot` works for fp32, fp16 and bf16 inputs (bf16 on the GPU families listed
under bf16) with fp32 accumulators, fp16 inputs with an fp16 accumulator
(`out_dtype=tl.float16`), and int8 inputs with int32 accumulators. fp8 and
`tl.dot_scaled` are errors.

A dot runs on the GPU's 8×8 SIMD-group matrices when its inputs are fp32, fp16
or bf16, it is two-dimensional, and M, N and K are multiples of 8. Its
accumulator then stays in registers through a K loop. Every other dot (int8,
smaller shapes, batched three-dimensional dots) is computed with one
multiply-add per element and step: correct, but several times slower.

fp32 inputs are multiplied and accumulated in fp32 whatever `input_precision`
asks for (`"tf32"`, `"tf32x3"`, `"bf16x3"`), which meets each of them.

On Apple GPUs fp16 and bf16 dots are not faster than fp32 ones: the matrix
hardware peaks at about the same rate for all three (6.2 TFLOP/s on an M4 Pro).

`num_stages` is accepted and ignored: Metal has no asynchronous copy from device
to threadgroup memory to pipeline. Autotune configurations that need more
threadgroup memory than the GPU has (32 KB) fail to compile with
`OutOfResources`, and the autotuner skips them.

## Timing kernels

The autotuner times configurations with the backend's benchmarker
(`mtl_triton.testing.do_bench`, the driver's `get_benchmarker()`). It has the
signature of `triton.testing.do_bench`, and times batches of back-to-back calls
with the wall clock.

Calling `triton.testing.do_bench` directly, as the tutorials' benchmark
sections do, uses PyTorch's MPS events, which are unreliable for short kernels:
they report command-buffer latency (about 0.13 ms) rather than GPU time, and
for kernels under about 1 ms some event pairs cannot be read, which raises a
`RuntimeError`. Use `mtl_triton.testing.do_bench` instead.

Times near 8 µs measure launch overhead: back to back, a launch through
`torch.mps.compile_shader` takes about that long.

## Performance

[results/README.md](../results/README.md) has the measured ceilings of the
dev machine (an M4 Pro) and the tutorial kernels against PyTorch MPS and MLX.
What it shows for writing kernels:

- **Memory-bound kernels reach the copy bandwidth.** A Triton copy, vector add
  and fused softmax run at the machine's measured copy bandwidth (about 220
  GB/s on an M4 Pro, 81% of Apple's 273 GB/s), so judge a memory-bound kernel
  against that, not the specification.
- **Keep elements per thread small.** Apple GPUs have fewer registers per
  thread than NVIDIA's. A block whose tensors give each thread more than about
  16 fp32 elements (block size / (32 × `num_warps`)) spills, and throughput
  falls steeply: the layer-norm tutorial's 16,384-wide block with 8 warps gives
  64 per thread and runs at about a third of the copy bandwidth. The same
  kernel with 16 warps, or a 4,096-wide block looping over the row, runs at the
  copy bandwidth. fp16 and bf16 kernels, which compute in fp32 after loading,
  slow down from about 8 elements per thread. `num_warps` can be up to 32.
- **Matmul and attention stage operands through threadgroup memory.** The
  tutorials' `tl.dot` kernels reach about 70% of PyTorch's and MLX's speed:
  each K step copies the operand tiles through threadgroup memory with nothing
  overlapping the copies, and the 32 KB of threadgroup memory limits tile
  sizes.
- **fp16 is not faster for compute.** The matrix hardware peaks at about the
  same rate for fp32, fp16 and bf16 (see `tl.dot`); fp16 halves memory traffic
  only.
- **The first call costs compilation, once per machine.** Triton caches each
  kernel's MSL on disk as on other GPUs, and macOS caches the compiled Metal
  code, so a new process recompiles a cached kernel in about a millisecond. An
  autotuned kernel still times its configurations in every new process, as on
  other GPUs.

## Kernel arguments and pointers

**At most 31 runtime arguments.** Each tensor and each scalar argument is one
Metal buffer binding, and a kernel has 31; a kernel with more fails to compile
with an error that gives the count. Arguments that Triton makes constants do
not count: `tl.constexpr` parameters, and integer arguments equal to 1, which
Triton specialises by default. So a kernel can compile at one call and fail at
another, when an argument that was 1 changes.

**No loads or stores through pointers made from integers.** A pointer made
with `int_value.to(tl.pointer_type(...))` that a load, store or atomic may use
as its address is a compile error. A kernel on Metal can reach only the buffers
bound as its arguments, and an MPS tensor's `data_ptr()` is the host address of
its buffer object, not a GPU address, so a table of tensor addresses cannot
work. Pass the tensors as arguments instead. Such pointers can still be
selected, moved and stored as values, and a pointer cast to an integer and
back inside the kernel, with or without an offset, is fine: Triton folds it
into pointer arithmetic.

## `device_print` and `device_assert`

Both work. They write to a buffer that is read after the kernel, so a kernel
that prints or asserts runs synchronously with the host. Prints come out
sorted by program and thread, not in the order threads ran. A kernel that
prints more than 1 MiB of records drops the rest with a warning; set
`MTL_TRITON_DEBUG_BUFFER_BYTES` to enlarge the buffer. As on other GPUs,
`device_assert` is compiled only with `debug=True`; a failed assert raises
`AssertionError` after the kernel, naming the file, line, program and thread.

## libdevice

`triton.language.extra.libdevice` maps to Metal: 127 of its 198 functions, in
fp32, fp16 and bf16 (fp16 and bf16 are computed in fp32 and rounded once).
Left out, so using one is a compile error naming it:

- every function on fp64, or converting to or from it;
- the round-toward-zero, -down and -up variants of arithmetic (`add_rz`,
  `sqrt_ru`, ...) and of integer-to-float conversion, because Metal cannot
  select a rounding mode (float-to-integer conversions have all four);
- `byte_perm`, `rcp64h`.

Most functions are Metal's own (`metal::precise::` where it has them). These
are mtl-triton's, with their largest error measured over wide random inputs
and special values (fp32, Apple M4 Pro):

| Function | Largest error |
|---|---|
| `erf` | 2.7 ulp |
| `erfc` | 6.4 ulp |
| `erfcx` | 4.6 ulp |
| `erfinv` | 6.0 ulp |
| `erfcinv` | 5.9 ulp |
| `normcdf` | 7.1 ulp |
| `normcdfinv` | 5.3 ulp |
| `expm1` | 4.5 ulp |
| `log1p` | 4.0 ulp |
| `cbrt` | 0.7 ulp |
| `hypot` | 1.9 ulp |
| `remainder`, `logb` | exact |
| `tgamma` | 8.3 ulp |
| `cyl_bessel_i0`, `cyl_bessel_i1` | 9.7 ulp |
| `lgamma` | 1e-6 × max(1, \|result\|) (it is near zero around its roots) |
| `j0`, `j1`, `y0`, `y1` | 4e-7 × max(1, \|result\|) (likewise near their zeros) |

The GPU flushes fp32 subnormals to zero, so results below 2⁻¹²⁶ are zero.

## bf16

bf16 uses Metal's native `bfloat`, whose arithmetic was measured to round
exactly like fp32 rounded once. It is enabled on GPU families where that has
been measured: Apple9 (M3, M4) so far. On other families a kernel that uses
bf16 fails with an error naming the family. `scripts/probe_family.py` runs the
measurement; its output, filed as an issue, is what enables a family.

## Device properties

`triton.runtime.driver.active.utils.get_device_properties()` reports what
Triton's tutorials use to size grids: `multiprocessor_count` is the number of
GPU cores, and `max_num_regs` with each kernel's `n_regs` are chosen so that
the CUDA occupancy formula `max_num_regs // (n_regs * 32 * num_warps)` gives
the number of programs one core runs at a time. They are not Apple GPU
register counts; Metal does not report those. The answer is exact for 4 to 16
warps, low for 32 warps, and up to a quarter high for 1 and 2 warps.
