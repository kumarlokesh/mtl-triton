// tl.dot: choosing between SIMD-group matrices and FMA, the layouts the matrix
// path needs, and the lowering of both paths.
#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"

#include <string>

namespace mlir {
class LLVMTypeConverter;
}

namespace mtl {

// On TTGIR, after Triton's passes: gives each dot that fits SIMD-group
// matrices the fragment layouts (result, operands and accumulator, with
// conversions around it), and promotes the operands of every other dot to the
// accumulator's element type, as Triton's FMA lowering requires. Returns the
// number of dots that take the matrix path, or -1 with `error` set.
int rewriteDots(mlir::ModuleOp mod, std::string &error);

// rewriteDots, then Triton's layout clean-up, so that a matrix-path
// accumulator stays in its fragment layout through the loop that carries it.
// A matrix-path dot's operands are not in Triton's dot-operand layouts, which
// Triton's type inference requires, so its verifier is not run here; the
// lowered module is verified.
mlir::LogicalResult prepareDots(mlir::ModuleOp mod, std::string &error);

// The lowering of both paths: SIMD-group multiply-accumulate for dots in
// fragment layouts, Triton's shared FMA lowering for the others.
void populateDotPatterns(mlir::LLVMTypeConverter &typeConverter,
                         mlir::RewritePatternSet &patterns,
                         mlir::PatternBenefit benefit);

} // namespace mtl
