// TTGIR to LLVM dialect for Metal, through Triton's shared TritonGPU-to-LLVM
// patterns. Control flow stays structured (scf), for the MSL printer.
#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include <string>

namespace mtl {

// Lowers `mod` in place. On failure, `stage` names the step that failed and the
// diagnostics were reported through the module's context.
mlir::LogicalResult lowerToLLVM(mlir::ModuleOp mod, std::string &stage);

} // namespace mtl
