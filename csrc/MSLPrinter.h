// Prints a lowered module (LLVM dialect with structured scf control flow) as
// Metal Shading Language source.
#pragma once

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mtl {

struct PrintedKernel {
  bool ok = false;
  // When !ok: why the module cannot be printed. `unsupported` is true when the
  // reason is a Triton feature Metal support does not cover yet, rather than a
  // problem in the compiler.
  std::string error;
  bool unsupported = false;
  std::string msl;
  std::string name;
  int64_t sharedBytes = 0;
  // Kernels that print or assert take a trailing debug buffer. Each format is
  // the printf string and one kind letter per value (i, u: 32-bit signed and
  // unsigned; I, U: 64-bit; f: float; p: pointer); each assert is its
  // message, file, function and line.
  bool debugBuffer = false;
  std::vector<std::pair<std::string, std::string>> debugFormats;
  std::vector<std::vector<std::string>> debugAsserts;
};

// `fpFusion` lets the Metal compiler contract a*b+c into an FMA across
// statements (Triton's enable_fp_fusion); safe math alone contracts only within
// a statement, and the printer emits one statement per op.
PrintedKernel printMSL(mlir::ModuleOp mod, bool fpFusion);

// "file.py:12" for a location that carries a Triton source line, else "".
std::string describeLocation(mlir::Location loc);

} // namespace mtl
