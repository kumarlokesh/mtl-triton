# mtl-triton

A Metal backend for [Triton](https://github.com/triton-lang/triton). The goal is
to compile unmodified `@triton.jit` kernels and run them on Apple silicon GPUs.

> **Status: early development.** There is no working code yet. Nothing described
> below is implemented. Support will arrive feature by feature, starting with
> elementwise kernels, then reductions, then `tl.dot` and attention.

## What it will be

- A plugin backend for an unmodified Triton, found through Triton's
  `triton.backends` entry point. Triton publishes no macOS wheels, so Triton is
  built from source.
- Kernels take PyTorch MPS tensors and run on PyTorch's own MPS stream, so they
  are ordered with other PyTorch work.
- Correctness is measured against Triton's own language tests, and the pass
  rate is published for each Triton release.
- The main target workloads are inference kernels (attention, KV-cache ops).

## Planned requirements

- macOS 26 or later, on an Apple silicon Mac (M1 or later)
- Triton 3.9.0 built from source, and PyTorch 2.14.1
- No Xcode needed to run kernels (Metal code is compiled at runtime)

## License

[MIT](LICENSE)
