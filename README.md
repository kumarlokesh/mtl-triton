# mtl-triton

A Metal backend for [Triton](https://github.com/triton-lang/triton). The goal is
to compile unmodified `@triton.jit` kernels and run them on Apple silicon GPUs.

> **Status: early development.** Triton's vector-add and fused-softmax
> tutorials run unmodified on the GPU, as does the layer-norm tutorial's
> forward and backward pass. Supported: elementwise arithmetic in fp32, fp16,
> bf16 and integers; reductions, scans, sorting and view ops; atomics;
> `device_print` and `device_assert`; and most of libdevice. `tl.dot` and
> attention come next. An unsupported feature fails at compile time with an
> error that names it. [docs/metal-notes.md](docs/metal-notes.md) lists what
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
