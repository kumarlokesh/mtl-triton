// TTGIR to LLVM dialect for Metal.
//
// Triton's shared patterns lower almost everything; they reach the target only
// through TargetInfoBase. MetalTargetInfo implements it by emitting plain LLVM
// dialect or `llvm.call_intrinsic "llvm.mtl.<builtin>"` calls, which the MSL
// printer maps to Metal builtins. A hook for a feature that is not supported
// yet emits `llvm.mtl.unsupported.<feature>`, which the printer reports as an
// error naming the feature, so lowering never aborts the process.

#include "Lowering.h"

#include "Dots.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {

constexpr unsigned kSharedAddressSpace = 3;

Value mtlCall(RewriterBase &rewriter, Location loc, StringRef name,
              TypeRange results, ValueRange args) {
  auto op = LLVM::createLLVMIntrinsicCallOp(rewriter, loc, name, results, args);
  return results.empty() ? Value() : op.getResult(0);
}

Value unsupported(RewriterBase &rewriter, Location loc, StringRef feature,
                  TypeRange results = {}) {
  return mtlCall(rewriter, loc, ("llvm.mtl.unsupported." + feature).str(),
                 results, {});
}

Value i32Const(RewriterBase &rewriter, Location loc, int v) {
  return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                  rewriter.getI32IntegerAttr(v));
}

bool isConstTrue(Value pred) {
  if (!pred)
    return true;
  if (auto c = pred.getDefiningOp<LLVM::ConstantOp>())
    if (auto b = dyn_cast<IntegerAttr>(c.getValue()))
      return b.getValue().isOne();
  if (auto c = pred.getDefiningOp<arith::ConstantOp>())
    if (auto b = dyn_cast<IntegerAttr>(c.getValue()))
      return b.getValue().isOne();
  return false;
}

// Emits `if (pred) { <body> }` around a store, or a load whose value is `other`
// (zero by default) when `pred` is false. Metal has no predicated memory ops.
Value predicatedLoad(RewriterBase &rewriter, Location loc, Type type, Value ptr,
                     Value pred, Value other = {}) {
  if (isConstTrue(pred))
    return LLVM::LoadOp::create(rewriter, loc, type, ptr);
  auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{type}, pred, true);
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  scf::YieldOp::create(rewriter, loc,
                       Value(LLVM::LoadOp::create(rewriter, loc, type, ptr)));
  rewriter.setInsertionPointToStart(ifOp.elseBlock());
  if (!other)
    other = LLVM::ZeroOp::create(rewriter, loc, type);
  scf::YieldOp::create(rewriter, loc, other);
  return ifOp.getResult(0);
}

void predicatedStore(RewriterBase &rewriter, Location loc, Value value,
                     Value ptr, Value pred) {
  if (isConstTrue(pred)) {
    LLVM::StoreOp::create(rewriter, loc, value, ptr);
    return;
  }
  auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{}, pred, false);
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  LLVM::StoreOp::create(rewriter, loc, value, ptr);
}

class MetalTargetInfo : public tt::TargetInfoBase {
public:
  bool supportMaximumMinimum() const override { return false; }
  bool supportVectorizedAtomics() const override { return false; }

  // num_ctas is always 1: there is one threadgroup per cluster.
  Value getClusterCTAId(RewriterBase &rewriter, Location loc) const override {
    return i32Const(rewriter, loc, 0);
  }
  void clusterBarrier(Location, RewriterBase &, Operation *) const override {}

  Value ballot(RewriterBase &rewriter, Location loc, Type type,
               Value cmp) const override {
    return mtlCall(rewriter, loc, "llvm.mtl.simd_ballot", {type}, {cmp});
  }

  void barrier(Location loc, RewriterBase &rewriter,
               ttg::AddrSpace targets) const override {
    TritonLLVMOpBuilder(loc, rewriter).barrier(targets);
  }

  void warpSync(Location loc, RewriterBase &rewriter) const override {
    mtlCall(rewriter, loc, "llvm.mtl.simdgroup_barrier", {}, {});
  }

  // ctaId only names another CTA of a cluster; with num_ctas = 1 it is unused.
  void storeDShared(RewriterBase &rewriter, Location loc, Value ptr, Value,
                    Value val, Value pred) const override {
    predicatedStore(rewriter, loc, val, ptr, pred);
  }

  Value loadDShared(RewriterBase &rewriter, Location loc, Value ptr, Value,
                    Type elemTy, Value pred, Operation *) const override {
    return predicatedLoad(rewriter, loc, elemTy, ptr, pred);
  }

  Value shuffleXor(RewriterBase &rewriter, Location loc, Value val,
                   int i) const override {
    return mtlCall(rewriter, loc, "llvm.mtl.simd_shuffle_xor", {val.getType()},
                   {val, i32Const(rewriter, loc, i)});
  }
  Value shuffleUp(RewriterBase &rewriter, Location loc, Value val,
                  int i) const override {
    return mtlCall(rewriter, loc, "llvm.mtl.simd_shuffle_up", {val.getType()},
                   {val, i32Const(rewriter, loc, i)});
  }
  Value shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                   int i) const override {
    return mtlCall(rewriter, loc, "llvm.mtl.simd_shuffle", {val.getType()},
                   {val, i32Const(rewriter, loc, i)});
  }
  Value shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                   Value i) const override {
    return mtlCall(rewriter, loc, "llvm.mtl.simd_shuffle", {val.getType()},
                   {val, i});
  }

  Value permute(RewriterBase &rewriter, Location loc, Value, Value,
                Value) const override {
    return unsupported(rewriter, loc, "byte_permute", {rewriter.getI32Type()});
  }

  Value programId(RewriterBase &rewriter, Location loc, ModuleOp,
                  tt::ProgramIDDim axis) const override {
    static const char *names[] = {"llvm.mtl.threadgroup_position_in_grid.x",
                                  "llvm.mtl.threadgroup_position_in_grid.y",
                                  "llvm.mtl.threadgroup_position_in_grid.z"};
    return mtlCall(rewriter, loc, names[static_cast<int>(axis)],
                   {rewriter.getI32Type()}, {});
  }

  // false: Triton's shared shuffle tree performs the reduction.
  bool warpReduce(RewriterBase &, Location, SmallVector<Value> &, tt::ReduceOp,
                  unsigned, unsigned) const override {
    return false;
  }

  // MSL has no shader clock.
  Value getGlobalTimer(RewriterBase &rewriter, Location loc) const override {
    return unsupported(rewriter, loc,
                       "the global timer (Metal has no shader clock)",
                       {rewriter.getI64Type()});
  }
  // The printer maps "workgroup" to thread_scope_threadgroup and every other
  // scope to thread_scope_device (the host cannot observe memory while an MPS
  // kernel runs, so "sys" needs nothing wider).
  StringRef getAtomicSyncScope(tt::MemSyncScope scope) const override {
    return scope == tt::MemSyncScope::CTA ? "workgroup" : "agent";
  }
  // The atomic load, store and poll patterns below replace Triton's shared
  // ones, so these hooks are reached only from patterns that are not used.
  Value loadRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                    Type valueTy, Value pred,
                    tt::MemSyncScope scope) const override {
    return atomicLoad(rewriter, loc, ptr, valueTy, pred, scope);
  }
  void storeRelaxed(RewriterBase &rewriter, Location loc, Value ptr, Value val,
                    Value pred, tt::MemSyncScope scope) const override {
    atomicStore(rewriter, loc, ptr, val, pred, scope);
  }
  static Value atomicLoad(RewriterBase &rewriter, Location loc, Value ptr,
                          Type valueTy, Value pred, tt::MemSyncScope scope);
  static void atomicStore(RewriterBase &rewriter, Location loc, Value ptr,
                          Value val, Value pred, tt::MemSyncScope scope);

  // device_print and device_assert write to the kernel's debug buffer, which
  // the launcher reads after the kernel (the printer writes the records). The
  // format string, and an assert's message, file, function and line, stay
  // string globals; the printer moves them into the kernel's metadata.
  void printf(RewriterBase &rewriter, Value formatStr, int, ValueRange args,
              ArrayRef<bool> isSigned) const override {
    std::string signs;
    for (size_t i = 0; i < args.size(); ++i)
      signs += (i < isSigned.size() && !isSigned[i]) ? 'u' : 's';
    SmallVector<Value> operands{formatStr};
    operands.append(args.begin(), args.end());
    mtlCall(rewriter, formatStr.getLoc(), "llvm.mtl.debug_print." + signs, {},
            operands);
  }
  void printf(RewriterBase &rewriter, StringRef msg, ValueRange args,
              ArrayRef<bool> isSigned) const override {
    llvm::SmallString<64> text(msg);
    text.push_back('\0');
    Value str = LLVM::addStringToModule(rewriter.getUnknownLoc(), rewriter,
                                        "printfFormat_", text);
    printf(rewriter, str, int(text.size()), args, isSigned);
  }
  void assertFail(RewriterBase &rewriter, Location loc, StringRef message,
                  StringRef file, StringRef func, int line) const override {
    // Fields separated by the ASCII unit separator, which source text lacks.
    std::string text = (message + "\x1f" + file + "\x1f" + func + "\x1f" +
                        Twine(line))
                           .str();
    text.push_back('\0');
    Value str = LLVM::addStringToModule(loc, rewriter, "assertMessage_", text);
    mtlCall(rewriter, loc, "llvm.mtl.debug_assert", {}, {str});
  }

  int getSharedAddressSpace() const override { return kSharedAddressSpace; }
  int getAddressSpace(Attribute addressSpace) const override {
    return isa<ttg::SharedMemorySpaceAttr>(addressSpace) ? kSharedAddressSpace
                                                          : 1;
  }
};

// ---------------------------------------------------------------------------
// Ops every backend lowers itself.
// ---------------------------------------------------------------------------

struct LoadOpConversion : public ConvertOpToLLVMPattern<tt::LoadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(tt::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type elemTy =
        getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));
    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    SmallVector<Value> masks, others;
    if (adaptor.getMask())
      masks = unpackLLElements(loc, adaptor.getMask(), rewriter);
    if (adaptor.getOther())
      others = unpackLLElements(loc, adaptor.getOther(), rewriter);
    SmallVector<Value> results;
    for (size_t i = 0; i < ptrs.size(); ++i)
      results.push_back(predicatedLoad(rewriter, loc, elemTy, ptrs[i],
                                       masks.empty() ? Value() : masks[i],
                                       others.empty() ? Value() : others[i]));
    if (!isa<RankedTensorType>(op.getType())) {
      rewriter.replaceOp(op, results[0]);
      return success();
    }
    rewriter.replaceOp(op, packLLElements(loc, getTypeConverter(), results,
                                          rewriter, op.getType()));
    return success();
  }
};

struct StoreOpConversion : public ConvertOpToLLVMPattern<tt::StoreOp> {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const tt::TargetInfoBase &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tt::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    auto vals = unpackLLElements(loc, adaptor.getValue(), rewriter);
    SmallVector<Value> masks;
    if (adaptor.getMask())
      masks = unpackLLElements(loc, adaptor.getMask(), rewriter);
    // When several threads hold the same element (a scalar, or a layout that
    // broadcasts), only one of them stores it, as in Triton's own backends.
    // Otherwise a thread could read the location after another one's store.
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred =
        ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    for (size_t i = 0; i < ptrs.size(); ++i)
      predicatedStore(rewriter, loc, vals[i], ptrs[i],
                      ttg::maybeAnd(rewriter, loc, threadPred,
                                    masks.empty() ? Value() : masks[i]));
    rewriter.eraseOp(op);
    return success();
  }

  const tt::TargetInfoBase &targetInfo;
};

struct GetNumProgramsConversion
    : public ConvertOpToLLVMPattern<tt::GetNumProgramsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(tt::GetNumProgramsOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    static const char *names[] = {"llvm.mtl.threadgroups_per_grid.x",
                                  "llvm.mtl.threadgroups_per_grid.y",
                                  "llvm.mtl.threadgroups_per_grid.z"};
    rewriter.replaceOp(op, mtlCall(rewriter, op.getLoc(),
                                   names[op.getAxisAsInt()],
                                   {rewriter.getI32Type()}, {}));
    return success();
  }
};

struct ThreadIdConversion
    : public ConvertOpToLLVMPattern<::mlir::gpu::ThreadIdOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(::mlir::gpu::ThreadIdOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Threadgroups are one-dimensional (32 * num_warps threads in x).
    if (op.getDimension() != ::mlir::gpu::Dimension::x)
      return failure();
    rewriter.replaceOp(op, mtlCall(rewriter, op.getLoc(),
                                   "llvm.mtl.thread_index_in_threadgroup",
                                   {rewriter.getI32Type()}, {}));
    return success();
  }
};

struct WarpIdConversion : public ConvertOpToLLVMPattern<ttg::WarpIdOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(ttg::WarpIdOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, mtlCall(rewriter, op.getLoc(),
                                   "llvm.mtl.simdgroup_index_in_threadgroup",
                                   {rewriter.getI32Type()}, {}));
    return success();
  }
};

struct BarrierConversion : public ConvertOpToLLVMPattern<ttg::BarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(ttg::BarrierOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Flag bits for the printer: 1 = threadgroup memory, 2 = device memory.
    int flags = (op.hasLocal() ? 1 : 0) |
                (op.hasGlobalRead() || op.hasGlobalWrite() ? 2 : 0);
    mtlCall(rewriter, op.getLoc(), "llvm.mtl.threadgroup_barrier", {},
            {i32Const(rewriter, op.getLoc(), flags)});
    rewriter.eraseOp(op);
    return success();
  }
};

// ---------------------------------------------------------------------------
// Atomics. Triton keeps these per backend. Each element's atomic runs once
// (Triton's redundant-thread predicate ANDed with the mask) inside an scf.if,
// as LLVM atomicrmw, cmpxchg, or an atomic load or store, with the op's memory
// ordering and sync scope. The MSL printer decides what each becomes: Metal's
// atomics are relaxed only, so it writes the ordering as fences around them.
// Barriers before a release and after an acquire order the other threads of
// the program with the one that performs the atomic, as in Triton's NVIDIA and
// AMD backends; they cover device memory, which Metal's barriers order only
// when asked to.
// ---------------------------------------------------------------------------

std::string atomicScope(tt::MemSyncScope scope) {
  return scope == tt::MemSyncScope::CTA ? "workgroup" : "agent";
}

LLVM::AtomicOrdering atomicOrdering(tt::MemSemantic sem) {
  switch (sem) {
  case tt::MemSemantic::RELAXED:
    return LLVM::AtomicOrdering::monotonic;
  case tt::MemSemantic::ACQUIRE:
    return LLVM::AtomicOrdering::acquire;
  case tt::MemSemantic::RELEASE:
    return LLVM::AtomicOrdering::release;
  case tt::MemSemantic::ACQUIRE_RELEASE:
    return LLVM::AtomicOrdering::acq_rel;
  }
  return LLVM::AtomicOrdering::acq_rel;
}

void fullBarrier(RewriterBase &rewriter, Location loc) {
  mtlCall(rewriter, loc, "llvm.mtl.threadgroup_barrier", {},
          {i32Const(rewriter, loc, 3)});
}

bool releases(tt::MemSemantic sem) {
  return sem == tt::MemSemantic::RELEASE ||
         sem == tt::MemSemantic::ACQUIRE_RELEASE;
}
bool acquires(tt::MemSemantic sem) {
  return sem == tt::MemSemantic::ACQUIRE ||
         sem == tt::MemSemantic::ACQUIRE_RELEASE;
}

// Runs `body` when `pred` holds; the result is `body`'s value, or zero. With
// a null `type`, `body`'s value is discarded and the result is null.
Value predicated(RewriterBase &rewriter, Location loc, Value pred, Type type,
                 llvm::function_ref<Value()> body) {
  if (isConstTrue(pred)) {
    Value v = body();
    return type ? v : Value();
  }
  if (!type) {
    auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{}, pred, false);
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(ifOp.thenBlock());
    body();
    return Value();
  }
  auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{type}, pred, true);
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  scf::YieldOp::create(rewriter, loc, body());
  rewriter.setInsertionPointToStart(ifOp.elseBlock());
  scf::YieldOp::create(rewriter, loc,
                       Value(LLVM::ZeroOp::create(rewriter, loc, type)));
  return ifOp.getResult(0);
}

Value threadPredicate(ConversionPatternRewriter &rewriter, Location loc, Type ptrType,
                      const tt::TargetInfoBase &targetInfo) {
  Value pred = ttg::emitRedundantThreadPredicate(getFreeVariableMasks(ptrType),
                                                 rewriter, loc, targetInfo);
  if (!pred)
    pred = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI1Type(),
                                    rewriter.getBoolAttr(true));
  return pred;
}

Value MetalTargetInfo::atomicLoad(RewriterBase &rewriter, Location loc,
                                  Value ptr, Type valueTy, Value pred,
                                  tt::MemSyncScope scope) {
  return predicated(rewriter, loc, pred, valueTy, [&] {
    return Value(LLVM::LoadOp::create(
        rewriter, loc, valueTy, ptr, valueTy.getIntOrFloatBitWidth() / 8,
        /*isVolatile=*/false, /*isNonTemporal=*/false, /*isInvariant=*/false,
        /*isInvariantGroup=*/false, LLVM::AtomicOrdering::monotonic,
        atomicScope(scope)));
  });
}

void MetalTargetInfo::atomicStore(RewriterBase &rewriter, Location loc,
                                  Value ptr, Value val, Value pred,
                                  tt::MemSyncScope scope) {
  auto store = [&] {
    LLVM::StoreOp::create(rewriter, loc, val, ptr,
                          val.getType().getIntOrFloatBitWidth() / 8,
                          /*isVolatile=*/false, /*isNonTemporal=*/false,
                          /*isInvariantGroup=*/false,
                          LLVM::AtomicOrdering::monotonic, atomicScope(scope));
  };
  if (isConstTrue(pred))
    return store();
  auto ifOp = scf::IfOp::create(rewriter, loc, TypeRange{}, pred, false);
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointToStart(ifOp.thenBlock());
  store();
}

struct AtomicRMWOpConversion : public ConvertOpToLLVMPattern<tt::AtomicRMWOp> {
  AtomicRMWOpConversion(LLVMTypeConverter &converter,
                        const tt::TargetInfoBase &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tt::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type elemTy = getTypeConverter()->convertType(
        getElementTypeOrSelf(op.getResult().getType()));
    auto binOp = matchAtomicOp(op.getAtomicRmwOp());
    if (!binOp)
      return failure();
    // 64-bit atomics exist only as split or native non-returning forms, so
    // the old value a 64-bit atomic returns is never available.
    if (elemTy.getIntOrFloatBitWidth() == 64 && !op.getResult().use_empty()) {
      unsupported(rewriter, loc,
                  "a 64-bit atomic whose result is used (Metal's 64-bit "
                  "atomics do not return the old value)");
      rewriter.replaceOp(op, LLVM::UndefOp::create(
                                 rewriter, loc,
                                 getTypeConverter()->convertType(op.getType())));
      return success();
    }
    tt::MemSemantic sem = op.getSem();
    if (releases(sem))
      fullBarrier(rewriter, loc);

    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    auto vals = unpackLLElements(loc, adaptor.getVal(), rewriter);
    SmallVector<Value> masks;
    if (adaptor.getMask())
      masks = unpackLLElements(loc, adaptor.getMask(), rewriter);
    Value threadPred =
        threadPredicate(rewriter, loc, op.getPtr().getType(), targetInfo);
    std::string scope = atomicScope(op.getScope());
    SmallVector<Value> results;
    for (size_t i = 0; i < ptrs.size(); ++i) {
      Value pred = masks.empty() ? threadPred : b.and_(threadPred, masks[i]);
      auto rmw = [&] {
        return Value(LLVM::AtomicRMWOp::create(rewriter, loc, *binOp, ptrs[i],
                                               vals[i], atomicOrdering(sem),
                                               scope));
      };
      if (op.getResult().use_empty()) {
        // No value leaves the predicated region, so the printer sees an
        // atomic without uses (which 64-bit atomics require).
        predicated(rewriter, loc, pred, Type(), rmw);
        results.push_back(LLVM::ZeroOp::create(rewriter, loc, elemTy));
      } else {
        results.push_back(predicated(rewriter, loc, pred, elemTy, rmw));
      }
    }
    finishAtomic(op, sem, results, elemTy, threadPred, rewriter);
    return success();
  }

  void finishAtomic(Operation *op, tt::MemSemantic sem,
                    SmallVector<Value> &results, Type elemTy, Value threadPred,
                    ConversionPatternRewriter &rewriter) const {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    if (acquires(sem))
      fullBarrier(rewriter, loc);
    finalizeAtomicResults(op, rewriter, results, elemTy, b, threadPred,
                          targetInfo, getTypeConverter());
  }

  const tt::TargetInfoBase &targetInfo;
};

struct AtomicCASOpConversion : public ConvertOpToLLVMPattern<tt::AtomicCASOp> {
  AtomicCASOpConversion(LLVMTypeConverter &converter,
                        const tt::TargetInfoBase &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tt::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type elemTy = getTypeConverter()->convertType(
        getElementTypeOrSelf(op.getResult().getType()));
    unsigned bits = elemTy.getIntOrFloatBitWidth();
    if (bits == 64) {
      unsupported(rewriter, loc,
                  "64-bit atomic_cas (Metal has no 64-bit compare-exchange)");
      rewriter.replaceOp(op, LLVM::UndefOp::create(
                                 rewriter, loc,
                                 getTypeConverter()->convertType(op.getType())));
      return success();
    }
    tt::MemSemantic sem = op.getSem();
    if (releases(sem))
      fullBarrier(rewriter, loc);
    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    auto cmps = unpackLLElements(loc, adaptor.getCmp(), rewriter);
    auto vals = unpackLLElements(loc, adaptor.getVal(), rewriter);
    Value threadPred =
        threadPredicate(rewriter, loc, op.getPtr().getType(), targetInfo);
    std::string scope = atomicScope(op.getScope());
    Type intTy = rewriter.getIntegerType(bits);
    SmallVector<Value> results;
    for (size_t i = 0; i < ptrs.size(); ++i) {
      results.push_back(predicated(rewriter, loc, threadPred, elemTy, [&] {
        Value cmp = cmps[i], val = vals[i];
        if (elemTy != intTy) {
          cmp = b.bitcast(cmp, intTy);
          val = b.bitcast(val, intTy);
        }
        auto cas = LLVM::AtomicCmpXchgOp::create(
            rewriter, loc, ptrs[i], cmp, val, atomicOrdering(sem),
            LLVM::AtomicOrdering::monotonic, scope);
        Value old = b.extract_val(intTy, cas, 0);
        return elemTy != intTy ? b.bitcast(old, elemTy) : old;
      }));
    }
    if (acquires(sem))
      fullBarrier(rewriter, loc);
    finalizeAtomicResults(op, rewriter, results, elemTy, b, threadPred,
                          targetInfo, getTypeConverter());
    return success();
  }

  const tt::TargetInfoBase &targetInfo;
};

struct AtomicLoadOpConversion : public ConvertOpToLLVMPattern<tt::AtomicLoadOp> {
  AtomicLoadOpConversion(LLVMTypeConverter &converter,
                         const tt::TargetInfoBase &targetInfo,
                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tt::AtomicLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type elemTy = getTypeConverter()->convertType(
        getElementTypeOrSelf(op.getResult().getType()));
    tt::MemSemantic sem = op.getSem();
    if (releases(sem))
      fullBarrier(rewriter, loc);
    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    SmallVector<Value> masks;
    if (adaptor.getMask())
      masks = unpackLLElements(loc, adaptor.getMask(), rewriter);
    Value threadPred =
        threadPredicate(rewriter, loc, op.getPtr().getType(), targetInfo);
    SmallVector<Value> results;
    for (size_t i = 0; i < ptrs.size(); ++i) {
      Value pred = masks.empty() ? threadPred : b.and_(threadPred, masks[i]);
      Value v = MetalTargetInfo::atomicLoad(rewriter, loc, ptrs[i], elemTy,
                                            pred, op.getScope());
      if (acquires(sem))
        LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                              atomicScope(op.getScope()));
      results.push_back(v);
    }
    if (acquires(sem))
      fullBarrier(rewriter, loc);
    finalizeAtomicResults(op, rewriter, results, elemTy, b, threadPred,
                          targetInfo, getTypeConverter());
    return success();
  }

  const tt::TargetInfoBase &targetInfo;
};

struct AtomicStoreOpConversion
    : public ConvertOpToLLVMPattern<tt::AtomicStoreOp> {
  AtomicStoreOpConversion(LLVMTypeConverter &converter,
                          const tt::TargetInfoBase &targetInfo,
                          PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tt::AtomicStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    tt::MemSemantic sem = op.getSem();
    if (releases(sem)) {
      fullBarrier(rewriter, loc);
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                            atomicScope(op.getScope()));
    }
    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    auto vals = unpackLLElements(loc, adaptor.getValue(), rewriter);
    SmallVector<Value> masks;
    if (adaptor.getMask())
      masks = unpackLLElements(loc, adaptor.getMask(), rewriter);
    Value threadPred =
        threadPredicate(rewriter, loc, op.getPtr().getType(), targetInfo);
    for (size_t i = 0; i < ptrs.size(); ++i) {
      Value pred = masks.empty() ? threadPred : b.and_(threadPred, masks[i]);
      MetalTargetInfo::atomicStore(rewriter, loc, ptrs[i], vals[i], pred,
                                   op.getScope());
    }
    if (acquires(sem))
      fullBarrier(rewriter, loc);
    rewriter.eraseOp(op);
    return success();
  }

  const tt::TargetInfoBase &targetInfo;
};

// Polls each element until it holds the expected value. Without a clock there
// is no timeout; whether the loop ends depends on another program writing the
// location, which must already be running (Metal guarantees no forward
// progress for programs that have not started).
struct AtomicPollOpConversion : public ConvertOpToLLVMPattern<tt::AtomicPollOp> {
  AtomicPollOpConversion(LLVMTypeConverter &converter,
                         const tt::TargetInfoBase &targetInfo,
                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tt::AtomicPollOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    if (adaptor.getTimeout()) {
      unsupported(rewriter, loc,
                  "atomic_poll with a timeout (Metal has no shader clock)");
      rewriter.replaceOp(op, LLVM::UndefOp::create(
                                 rewriter, loc,
                                 getTypeConverter()->convertType(op.getType())));
      return success();
    }
    auto ptrs = unpackLLElements(loc, adaptor.getPtr(), rewriter);
    auto expected = unpackLLElements(loc, adaptor.getExpected(), rewriter);
    Value threadPred =
        threadPredicate(rewriter, loc, op.getPtr().getType(), targetInfo);
    std::string scope = atomicScope(op.getScope());
    for (auto [ptr, want] : llvm::zip_equal(ptrs, expected)) {
      auto ifOp =
          scf::IfOp::create(rewriter, loc, TypeRange{}, threadPred, false);
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(ifOp.thenBlock());
      auto loop = scf::WhileOp::create(rewriter, loc, TypeRange{}, ValueRange{});
      Block *before = rewriter.createBlock(&loop.getBefore());
      rewriter.setInsertionPointToStart(before);
      Value v = MetalTargetInfo::atomicLoad(rewriter, loc, ptr, want.getType(),
                                            b.true_val(), op.getScope());
      scf::ConditionOp::create(rewriter, loc, b.icmp_ne(v, want), ValueRange{});
      Block *after = rewriter.createBlock(&loop.getAfter());
      rewriter.setInsertionPointToStart(after);
      scf::YieldOp::create(rewriter, loc, ValueRange{});
      rewriter.setInsertionPointAfter(loop);
      if (acquires(op.getSem()))
        LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                              scope);
    }
    // Every element has its value before the program continues.
    fullBarrier(rewriter, loc);
    SmallVector<Value> results(ptrs.size(), b.true_val());
    rewriter.replaceOp(op, packLLElements(loc, getTypeConverter(), results,
                                          rewriter, op.getType()));
    return success();
  }

  const tt::TargetInfoBase &targetInfo;
};

// ---------------------------------------------------------------------------
// Math and libdevice. Functions Metal's standard library lacks, and every
// libdevice function (`tt.extern_elementwise`, whose symbols mtl-triton's
// libdevice module names `__mtl_<function>_<dtype>`), become
// `llvm.mtl.libdevice.<symbol>` calls, which the printer maps to MSL or to a
// function of its math prelude.
// ---------------------------------------------------------------------------

struct ExternElementwiseConversion
    : public ttg::ElementwiseOpConversionBase<tt::ExternElementwiseOp,
                                              ExternElementwiseConversion> {
  using Base = ttg::ElementwiseOpConversionBase<tt::ExternElementwiseOp,
                                                ExternElementwiseConversion>;
  using Base::Base;
  SmallVector<Value> createDestOps(tt::ExternElementwiseOp op,
                                   OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy,
                                   ttg::MultipleOperandsRange operands,
                                   Location loc) const {
    StringRef symbol = op.getSymbol();
    if (!symbol.starts_with("__mtl_"))
      return {unsupported(rewriter, loc,
                          ("the external function '" + symbol +
                           "' (only mtl-triton's libdevice functions are "
                           "available on Metal)")
                              .str(),
                          {elemTy})};
    return {mtlCall(rewriter, loc, ("llvm.mtl.libdevice." + symbol).str(),
                    {elemTy}, operands[0])};
  }
};

// Scalar math.erf (Triton's shared patterns make tensor ones scalar).
struct ErfConversion : public ConvertOpToLLVMPattern<math::ErfOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(math::ErfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<ShapedType>(op.getType()))
      return failure();
    rewriter.replaceOp(op, mtlCall(rewriter, op.getLoc(),
                                   "llvm.mtl.libdevice.__mtl_erf", 
                                   {op.getType()}, {adaptor.getOperand()}));
    return success();
  }
};

// The high half of an unsigned product: MSL's mulhi, instead of the shared
// pattern's 128-bit multiply, which MSL has no type for.
struct MulhiUIConversion
    : public ttg::ElementwiseOpConversionBase<tt::MulhiUIOp, MulhiUIConversion> {
  using Base =
      ttg::ElementwiseOpConversionBase<tt::MulhiUIOp, MulhiUIConversion>;
  using Base::Base;
  SmallVector<Value> createDestOps(tt::MulhiUIOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy,
                                   ttg::MultipleOperandsRange operands,
                                   Location loc) const {
    return {mtlCall(rewriter, loc, "llvm.mtl.libdevice.__mtl_umulhi", {elemTy},
                    operands[0])};
  }
};

// Triton's shared patterns address shared memory from this symbol; the printer
// declares it as one threadgroup array sized by the module's `ttg.shared`.
void declareSharedMemory(ModuleOp mod) {
  OpBuilder b(mod.getBodyRegion());
  auto arrayTy = LLVM::LLVMArrayType::get(b.getIntegerType(8), 0);
  LLVM::GlobalOp::create(b, mod.getLoc(), arrayTy, /*isConstant=*/false,
                         LLVM::Linkage::External, "global_smem", Attribute(),
                         /*alignment=*/16, kSharedAddressSpace);
}

// Folds the struct packing and unpacking the conversion leaves behind, and
// removes dead code, using only LLVM dialect patterns so no other dialect's ops
// are introduced (SCF's canonicalization would create arith.select).
LogicalResult cleanUp(ModuleOp mod) {
  MLIRContext *ctx = mod.getContext();
  RewritePatternSet patterns(ctx);
  for (RegisteredOperationName op : ctx->getRegisteredOperations())
    if (op.getDialectNamespace() == LLVM::LLVMDialect::getDialectNamespace())
      op.getCanonicalizationPatterns(patterns, ctx);
  if (failed(applyPatternsGreedily(mod, std::move(patterns))))
    return failure();
  PassManager pm(ctx);
  pm.addPass(createCSEPass());
  return pm.run(mod);
}

} // namespace

namespace mtl {

LogicalResult lowerToLLVM(ModuleOp mod, std::string &stage) {
  MLIRContext *ctx = mod.getContext();
  MetalTargetInfo targetInfo;

  stage = "shared memory allocation";
  {
    PassManager pm(ctx);
    // Matrix-path dots do not pass Triton's dot type inference (Dots.h).
    pm.enableVerifier(false);
    pm.addPass(ttg::createAllocateSharedMemory());
    pm.addPass(ttg::createTritonGPUGlobalScratchAllocationPass());
    if (failed(pm.run(mod)))
      return failure();
  }
  ModuleAllocation allocation(mod);
  ModuleMembarAnalysis membar(allocation);
  membar.run();

  LowerToLLVMOptions option(ctx);
  option.overrideIndexBitwidth(32);
  TritonGPUToLLVMTypeConverter typeConverter(ctx, option, targetInfo);

  stage = "function conversion";
  {
    ConversionTarget funcTarget(*ctx);
    funcTarget.addLegalDialect<LLVM::LLVMDialect>();
    funcTarget.addLegalOp<UnrealizedConversionCastOp>();
    RewritePatternSet funcPatterns(ctx);
    tt::populateFuncOpConversionPattern(typeConverter, funcPatterns, targetInfo,
                                        tt::patternBenefitDefault);
    if (failed(applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
      return failure();
  }
  declareSharedMemory(mod);
  ModuleAxisInfoAnalysis axisInfo(mod);

  stage = "op conversion";
  RewritePatternSet patterns(ctx);
  int benefit = tt::patternBenefitPrioritizeOverLLVMConversions;
  tt::populateConvertLayoutOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                            benefit);
  tt::populateElementwiseOpToLLVMPatterns(typeConverter, patterns, axisInfo,
                                          benefit);
  // Float arithmetic and conversions are per-backend in Triton (NVIDIA chooses
  // rounding and denormal modes there); Metal maps them to plain LLVM ops.
  patterns.add<ttg::ElementwiseOpConversion<arith::AddFOp, LLVM::FAddOp>,
               ttg::ElementwiseOpConversion<arith::SubFOp, LLVM::FSubOp>,
               ttg::ElementwiseOpConversion<arith::MulFOp, LLVM::FMulOp>,
               ttg::ElementwiseOpConversion<arith::DivFOp, LLVM::FDivOp>,
               ttg::ElementwiseOpConversion<arith::RemFOp, LLVM::FRemOp>,
               ttg::ElementwiseOpConversion<arith::NegFOp, LLVM::FNegOp>,
               ttg::ElementwiseOpConversion<arith::ExtFOp, LLVM::FPExtOp>,
               ttg::ElementwiseOpConversion<arith::TruncFOp, LLVM::FPTruncOp>,
               ttg::ElementwiseOpConversion<arith::FPToSIOp, LLVM::FPToSIOp>,
               ttg::ElementwiseOpConversion<arith::FPToUIOp, LLVM::FPToUIOp>,
               ttg::ElementwiseOpConversion<arith::SIToFPOp, LLVM::SIToFPOp>,
               ttg::ElementwiseOpConversion<arith::UIToFPOp, LLVM::UIToFPOp>,
               // MSL's division and sqrt are correctly rounded (safe math).
               ttg::ElementwiseOpConversion<tt::PreciseDivFOp, LLVM::FDivOp>,
               ttg::ElementwiseOpConversion<tt::PreciseSqrtOp, LLVM::SqrtOp>>(
      typeConverter, axisInfo, benefit);
  tt::populateReduceOpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                     benefit);
  tt::populateScanOpToLLVMPatterns(typeConverter, patterns, targetInfo, benefit);
  tt::populateGatherOpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                     benefit);
  tt::populateHistogramOpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                        benefit);
  tt::populateControlFlowOpToLLVMPattern(typeConverter, patterns, targetInfo,
                                         benefit);
  tt::populateSPMDOpToLLVMPattern(typeConverter, patterns, targetInfo, benefit);
  tt::populateViewOpToLLVMPatterns(typeConverter, patterns, benefit);
  tt::populateMemoryOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                     axisInfo, benefit);
  tt::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo, patterns,
                                       benefit);
  tt::populateAssertOpToLLVMPattern(typeConverter, patterns, targetInfo,
                                    benefit);
  tt::populatePrintOpToLLVMPattern(typeConverter, patterns, targetInfo,
                                   benefit);
  patterns.add<StoreOpConversion>(typeConverter, targetInfo, benefit);
  // Above the shared extern_elementwise and mulhiui patterns.
  patterns.add<ExternElementwiseConversion, MulhiUIConversion>(
      typeConverter, axisInfo, benefit + 1);
  patterns.add<ErfConversion>(typeConverter, benefit);
  populateDotPatterns(typeConverter, patterns, benefit);
  // Above the shared atomic load, store and poll patterns.
  patterns.add<AtomicRMWOpConversion, AtomicCASOpConversion,
               AtomicLoadOpConversion, AtomicStoreOpConversion,
               AtomicPollOpConversion>(typeConverter, targetInfo, benefit + 1);
  patterns.add<LoadOpConversion, GetNumProgramsConversion,
               ThreadIdConversion, WarpIdConversion, BarrierConversion>(
      typeConverter, benefit);
  arith::populateCeilFloorDivExpandOpsPatterns(patterns);
  arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  populateMathToLLVMConversionPatterns(typeConverter, patterns);
  ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
  // Early returns: Triton's frontend writes an `if` containing a return as
  // branches between blocks; the printer structures them again.
  cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);

  ConversionTarget target(*ctx);
  target.addLegalDialect<LLVM::LLVMDialect>();
  target.addIllegalDialect<tt::TritonDialect, ttg::TritonGPUDialect,
                           arith::ArithDialect, math::MathDialect,
                           ::mlir::gpu::GPUDialect, cf::ControlFlowDialect>();
  target.addLegalOp<UnrealizedConversionCastOp>();
  // scf ops stay, with their types converted; the printer emits for/if/while.
  scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter, patterns,
                                                       target);
  if (failed(applyPartialConversion(mod, target, std::move(patterns))))
    return failure();

  stage = "cast reconciliation";
  {
    PassManager pm(ctx);
    pm.addPass(createReconcileUnrealizedCastsPass());
    if (failed(pm.run(mod)))
      return failure();
  }
  stage = "clean-up";
  if (failed(cleanUp(mod)))
    return failure();
  stage = "verification";
  return verify(mod);
}

} // namespace mtl
