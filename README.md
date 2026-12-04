# mtl-triton

A Metal backend for [Triton](https://github.com/triton-lang/triton): write
`@triton.jit` kernels as usual and run them on Apple silicon GPUs, on PyTorch
`mps` tensors. First release (0.1.0, alpha).

```python
import torch, triton, triton.language as tl


@triton.jit
def add(x, y, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out + offs, tl.load(x + offs, mask=mask) + tl.load(y + offs, mask=mask), mask=mask)


x = torch.rand(10_000, device="mps")
y = torch.rand_like(x)
out = torch.empty_like(x)
add[(triton.cdiv(x.numel(), 1024),)](x, y, out, x.numel(), BLOCK=1024)
```

## What runs

- Triton's tutorial kernels, unmodified: vector add, fused softmax, layer
  norm, matrix multiplication and fused attention (forward), with autotuning.
- Inference kernels: [kvkernels](https://pypi.org/project/kvkernels/)' paged
  KV-cache copies and shared-prefix decode attention.
- 91.4% of Triton 3.9.0's in-scope language tests, with no wrong results
  ([conformance](https://github.com/kumarlokesh/mtl-triton/blob/main/conformance/README.md)).

Anything unsupported fails at compile time with an error that names it. The
main gaps are fp64 and fp8 (Apple GPUs have neither), tensor descriptors,
`tl.dot_scaled`, and kernels with more than 31 arguments; bf16 needs an M3 or
M4 for now. [docs/metal-notes.md](https://github.com/kumarlokesh/mtl-triton/blob/main/docs/metal-notes.md) lists every difference
from Triton on NVIDIA and AMD GPUs, with tips for fast kernels on Apple GPUs.

## Install

Needs macOS 26 or later on Apple silicon, Python 3.12+, and PyTorch 2.14 or
2.15. Triton publishes no macOS wheels, so build it from its `v3.9.0` tag first
(about 10 minutes; needs the Xcode Command Line Tools):

```sh
TRITON_BUILD_PROTON=OFF pip install "git+https://github.com/triton-lang/triton.git@v3.9.0"
pip install mtl-triton
```

mtl-triton is built against that exact Triton commit and checks it at import,
so build from the tag, not a release branch or a fork.

## Performance

On an M4 Pro, memory-bound kernels reach the measured copy bandwidth (about
220 GB/s), matmul and attention reach about 70% of PyTorch MPS's speed, and
kvkernels' shared-prefix decode attention runs 2.2× faster than MLX's dense
attention on the same batch. [results/README.md](https://github.com/kumarlokesh/mtl-triton/blob/main/results/README.md) has every
number and how it was measured.

Time kernels with `mtl_triton.testing.do_bench`: `triton.testing.do_bench`
relies on PyTorch's MPS events, which misreport short kernels.

## How it works

mtl-triton is a backend plugin for an unmodified Triton. Triton's own passes
produce TritonGPU IR; a native extension lowers it with Triton's shared
TritonGPU-to-LLVM patterns and prints readable Metal Shading Language, which
macOS compiles at runtime through `torch.mps.compile_shader`, so running
kernels needs no Xcode. Kernels run on PyTorch's MPS stream, in order with
other PyTorch work. To see a kernel's MSL, set `TRITON_KERNEL_DUMP=1` or read
`kernel.asm["msl"]`.

## Development

Needs [uv](https://docs.astral.sh/uv/) and the Xcode Command Line Tools.

```sh
make build-triton   # the pinned Triton, from source
make sync           # Python dependencies
make build-ext      # the native extension
make test-gpu       # every test tier (`make test` runs those without a GPU)
make conformance    # Triton's language tests on the GPU
make bench          # benchmarks into results/
```

## License

[MIT](https://github.com/kumarlokesh/mtl-triton/blob/main/LICENSE)
