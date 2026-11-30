#include "Compile.h"

#include "Dots.h"
#include "Lowering.h"
#include "MSLPrinter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <optional>

using namespace mlir;
namespace tt = mlir::triton;

namespace mtl {
namespace {

// The dialects libtriton registers, so any TTGIR it prints parses here.
void registerDialects(MLIRContext &ctx) {
  DialectRegistry registry;
  registry.insert<tt::TritonDialect, tt::gpu::TritonGPUDialect,
                  tt::instrument::TritonInstrumentDialect,
                  tt::nvidia_gpu::TritonNvidiaGPUDialect, tt::gluon::GluonDialect,
                  math::MathDialect, arith::ArithDialect, scf::SCFDialect,
                  ::mlir::gpu::GPUDialect, cf::ControlFlowDialect,
                  LLVM::LLVMDialect, ub::UBDialect>();
  ctx.appendDialectRegistry(registry);
  ctx.loadAllAvailableDialects();
}

// A pointer made from an integer (tt.int_to_ptr) that may be used as an
// address. No integer a Triton kernel on MPS can hold is a usable GPU
// address: a tensor's data_ptr() is the host address of its buffer object,
// and a Metal kernel reaches only the buffers bound to it. A pointer that is
// only selected, moved or stored as a value is harmless, so each one is
// followed through the ops that produce pointers; any other use, a loop or a
// branch counts as a dereference.
Operation *dereferencedIntToPtr(ModuleOp mod) {
  auto isPointer = [](Type t) {
    return isa<tt::PointerType>(getElementTypeOrSelf(t));
  };
  Operation *found = nullptr;
  mod.walk([&](tt::IntToPtrOp op) {
    SmallVector<Value> work{op.getResult()};
    llvm::DenseSet<Value> seen;
    while (!work.empty() && !found) {
      Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (isa<tt::PtrToIntOp>(user))
          continue;
        if (auto store = dyn_cast<tt::StoreOp>(user))
          if (use.get() == store.getValue() && use.get() != store.getPtr())
            continue;
        bool pointerResults = user->getNumResults() > 0 &&
                              llvm::all_of(user->getResultTypes(), isPointer);
        if (!pointerResults || user->getNumRegions() > 0) {
          found = op;
          break;
        }
        for (Value r : user->getResults())
          work.push_back(r);
      }
    }
    return found ? WalkResult::interrupt() : WalkResult::advance();
  });
  return found;
}

} // namespace

CompileResult compileTTGIR(const std::string &ttgir, bool fpFusion) {
  CompileResult result;
  MLIRContext ctx(MLIRContext::Threading::DISABLED);
  registerDialects(ctx);
  std::string diagnostics;
  std::optional<Location> firstErrorLoc;
  ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
    if (d.getSeverity() == DiagnosticSeverity::Error && !firstErrorLoc)
      firstErrorLoc = d.getLocation();
    llvm::raw_string_ostream os(diagnostics);
    os << d.getLocation() << ": " << d << "\n";
    for (auto &note : d.getNotes())
      os << "  note: " << note << "\n";
    return success();
  });

  OwningOpRef<ModuleOp> mod = parseSourceString<ModuleOp>(ttgir, &ctx);
  if (!mod) {
    result.error = "could not parse the TTGIR from Triton:\n" + diagnostics;
    return result;
  }
  if (Operation *op = dereferencedIntToPtr(*mod)) {
    std::string where = describeLocation(op->getLoc());
    result.unsupported = true;
    result.error =
        "mtl-triton: a pointer made from an integer (Metal kernels reach only "
        "the buffers bound as their arguments, and an MPS tensor's data_ptr() "
        "is not a GPU address) is not supported yet" +
        (where.empty() ? std::string() : " (" + where + ")");
    return result;
  }
  std::string dotError;
  if (failed(prepareDots(*mod, dotError))) {
    result.error = "mtl-triton: " + dotError + "\n" + diagnostics;
    return result;
  }
  std::string stage;
  if (failed(lowerToLLVM(*mod, stage))) {
    // An op that no pattern lowers is a Triton feature without Metal support.
    StringRef diag(diagnostics);
    StringRef marker = "failed to legalize operation '";
    size_t at = diag.find(marker);
    if (at != StringRef::npos) {
      StringRef rest = diag.drop_front(at + marker.size());
      StringRef opName = rest.take_until([](char c) { return c == '\''; });
      std::string where = firstErrorLoc ? describeLocation(*firstErrorLoc) : "";
      result.unsupported = true;
      result.error = "mtl-triton: '" + opName.str() + "' is not supported yet" +
                     (where.empty() ? "" : " (" + where + ")");
      return result;
    }
    result.error = "lowering to LLVM dialect failed at " + stage + ":\n" +
                   diagnostics;
    return result;
  }
  // The LLVM dialect never leaves the extension; MLIR_ENABLE_DUMP shows it,
  // as it shows Triton's own passes.
  if (const char *dump = std::getenv("MLIR_ENABLE_DUMP"))
    if (std::string(dump) == "1") {
      llvm::errs() << "// -----// mtl-triton: LLVM dialect before MSL //----- //\n";
      mod->print(llvm::errs());
      llvm::errs() << "\n";
    }

  PrintedKernel printed = printMSL(*mod, fpFusion);
  if (!printed.ok) {
    result.error = printed.error;
    result.unsupported = printed.unsupported;
    return result;
  }
  result.ok = true;
  result.msl = std::move(printed.msl);
  result.name = std::move(printed.name);
  result.sharedBytes = printed.sharedBytes;
  result.debugBuffer = printed.debugBuffer;
  result.debugFormats = std::move(printed.debugFormats);
  result.debugAsserts = std::move(printed.debugAsserts);
  return result;
}

RewriteResult rewriteDotsTTGIR(const std::string &ttgir) {
  RewriteResult result;
  MLIRContext ctx(MLIRContext::Threading::DISABLED);
  registerDialects(ctx);
  std::string diagnostics;
  ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
    llvm::raw_string_ostream os(diagnostics);
    os << d.getLocation() << ": " << d << "\n";
    return success();
  });
  OwningOpRef<ModuleOp> mod = parseSourceString<ModuleOp>(ttgir, &ctx);
  if (!mod) {
    result.error = "could not parse the TTGIR from Triton:\n" + diagnostics;
    return result;
  }
  int matrix = 0;
  mod->walk([&](tt::DotOp) { ++matrix; });
  if (failed(prepareDots(*mod, result.error)))
    return result;
  matrix = 0;
  mod->walk([&](tt::DotOp d) {
    matrix += isa<tt::gpu::LinearEncodingAttr>(d.getD().getType().getEncoding());
  });
  result.matrixDots = matrix;
  llvm::raw_string_ostream os(result.ttgir);
  OpPrintingFlags flags;
  flags.assumeVerified();
  mod->print(os, flags);
  result.ok = true;
  return result;
}

} // namespace mtl
