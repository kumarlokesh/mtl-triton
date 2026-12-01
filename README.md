# mtl-triton

A Metal backend for [Triton](https://github.com/triton-lang/triton). The goal is
to compile unmodified `@triton.jit` kernels and run them on Apple silicon GPUs.

> **Status: early development.** Triton's vector-add, fused-softmax,
> layer-norm, matrix-multiplication and fused-attention (forward) tutorial
> kernels run unmodified on the GPU, autotuned where the tutorials autotune, and
> so do kvkernels' KV-cache and decode-attention kernels.
> Supported: elementwise arithmetic in fp32, fp16, bf16 and integers;
> reductions, scans, sorting and view ops; `tl.dot` on the GPU's SIMD-group
> matrices; atomics; `device_print` and `device_assert`; and most of libdevice.
> 91.4% of Triton's in-scope language tests pass ([conformance](conformance/README.md)).
> An unsupported feature fails at compile time with
> an error that names it. [docs/metal-notes.md](docs/metal-notes.md) lists what
> differs from Triton on other GPUs.

## How it works

- A plugin backend for an unmodified Triton, found through Triton's
  `triton.backends` entry point.
- Triton's own passes produce TTGIR. A native extension (`mtl_triton._C`)
  lowers it to LLVM dialect with Triton's shared TritonGPU-to-LLVM patterns,
  then prints it as readable Metal Shading Language source.
- The OS compiles that source at runtime, through `torch.mps.compile_shader`,
  so no Xcode is needed to run kernels.
- Kernels take PyTorch MPS tensors and run on PyTorch's own MPS stream, so they
  are ordered with other PyTorch work.
- Correctness is measured against a CPU reference, and later against Triton's
  own language tests, with the pass rate published for each Triton release.
- The main target workloads are inference kernels (attention, KV-cache ops).

## Requirements

- macOS 26 or later, on an Apple silicon Mac (M1 or later)
- Python 3.12 or later
- PyTorch 2.14 or 2.15
- Triton 3.9.0, built from source at its `v3.9.0` tag: Triton publishes no
  macOS wheels, and mtl-triton is built against that exact commit
- To build Triton: the Xcode Command Line Tools (`xcode-select --install`)

## Install

Build Triton from its tag (about 10 minutes, plus a one-time download of
Triton's LLVM), then install mtl-triton:

```sh
TRITON_BUILD_PROTON=OFF pip install "git+https://github.com/triton-lang/triton.git@v3.9.0"
pip install mtl-triton
```

Install Triton from the tag, not from a release branch or another fork:
mtl-triton checks at import that Triton is the commit it was built for
(`3.9.0+gitb7ddcf86`), and says so if it is not. Then any Triton kernel runs on
tensors on the `mps` device:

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

## Building from source

Needs [uv](https://docs.astral.sh/uv/) and the Xcode Command Line Tools.

```sh
make build-triton   # build the pinned Triton from source (about 5-10 minutes)
make sync           # install the Python dependencies
make build-ext      # build mtl_triton._C against that Triton
make test           # host and compile tiers
make test-gpu       # all tiers, including kernels on the GPU
make wheel          # the release wheel, into dist/
make check-wheel    # the test suite against that wheel, in clean environments
```

To see the generated MSL for a kernel, set `TRITON_KERNEL_DUMP=1` (it is
written to `~/.triton/dump`), or read `kernel.asm["msl"]` from a compiled
kernel.

## Conformance

Triton's own language tests (`python/test/unit/language` at the pinned tag) run
unmodified on the GPU with `make conformance`. On Triton 3.9.0, 7,275 of the
7,961 in-scope tests pass (91.4%), with no wrong results; counting every test
that ran, including those that need fp64, fp8 or CUDA, the rate is 65.3%.
[conformance/README.md](conformance/README.md) has the method, the rates per
test file, what fails and why, and the history since the first run.

## Inference kernels

The Triton kernels of [kvkernels](https://pypi.org/project/kvkernels/) 0.1.0
run on the GPU as kvkernels publishes them: paged KV-cache gather and scatter,
attention-state merges, and shared-prefix (cascade) decode attention, with its
planning on the GPU. kvkernels' public ops accept only CUDA tensors, so
`tests/test_kvkernels.py` enters each op just below that check, and checks it
against kvkernels' CPU references on vLLM's and SGLang's cache layouts. Two
features do not run: `PlaneSet`, whose kernel reads tensor addresses from a
table (an MPS tensor has no GPU address to give it), and planning on the GPU
with several query tokens per request, whose kernel needs more than Metal's 31
arguments. On an M4 Pro, gathers and scatters run at the copy bandwidth, and
decode attention for 32 requests sharing a 4,096-token prefix takes 1.5 ms,
against 3.2 ms for MLX's attention over each request's keys.

## Benchmarks

`make bench` measures the machine's ceilings (copy bandwidth and compute peaks)
and times Triton's tutorial kernels (vector add, softmax, layer norm, matmul,
fused attention) and kvkernels' ops against PyTorch MPS and MLX. On an M4 Pro,
memory-bound kernels reach the copy bandwidth (about 220 GB/s) except at wide
rows, and matmul and attention reach about 70% of PyTorch's speed.
[results/README.md](results/README.md) has the numbers, with the environment
they were measured in. MLX is measured when it is installed
(`uv sync --group bench`). Kernels are timed with `mtl_triton.testing.do_bench`;
[docs/metal-notes.md](docs/metal-notes.md) explains why not
`triton.testing.do_bench`.

## License

[MIT](LICENSE)
