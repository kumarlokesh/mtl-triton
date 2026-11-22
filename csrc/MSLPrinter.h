// Prints a lowered module (LLVM dialect with structured scf control flow) as
// Metal Shading Language source.
#pragma once

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <string>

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
};

// `fpFusion` lets the Metal compiler contract a*b+c into an FMA across
// statements (Triton's enable_fp_fusion); safe math alone contracts only within
// a statement, and the printer emits one statement per op.
PrintedKernel printMSL(mlir::ModuleOp mod, bool fpFusion);

// "file.py:12" for a location that carries a Triton source line, else "".
std::string describeLocation(mlir::Location loc);

} // namespace mtl
