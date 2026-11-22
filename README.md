# mtl-triton

A Metal backend for [Triton](https://github.com/triton-lang/triton). The goal is
to compile unmodified `@triton.jit` kernels and run them on Apple silicon GPUs.

> **Status: early development.** Elementwise kernels work: Triton's vector-add
> tutorial kernel runs unmodified on the GPU and matches a CPU reference, as do
> masked loads and stores, 1-D to 3-D grids, scalar arguments, and fp32, fp16
> and integer arithmetic. Reductions, atomics, `tl.dot` and attention come
> next. An unsupported feature fails at compile time with an error that names
> it.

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
- Triton 3.9.0, built from source (Triton publishes no macOS wheels), and
  PyTorch 2.14.1
- To build: Python 3.12, [uv](https://docs.astral.sh/uv/), and the Xcode
  Command Line Tools

## Building

```sh
make build-triton   # build the pinned Triton from source (about 5-10 minutes)
make sync           # install the Python dependencies
make build-ext      # build mtl_triton._C against that Triton
make test           # host and compile tiers
make test-gpu       # all tiers, including kernels on the GPU
```

To see the generated MSL for a kernel, set `TRITON_KERNEL_DUMP=1` (it is
written to `~/.triton/dump`), or read `kernel.asm["msl"]` from a compiled
kernel.

## License

[MIT](LICENSE)
