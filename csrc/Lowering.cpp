// TTGIR to LLVM dialect for Metal.
//
// Triton's shared patterns lower almost everything; they reach the target only
// through TargetInfoBase. MetalTargetInfo implements it by emitting plain LLVM
// dialect or `llvm.call_intrinsic "llvm.mtl.<builtin>"` calls, which the MSL
// printer maps to Metal builtins. A hook for a feature that is not supported
// yet emits `llvm.mtl.unsupported.<feature>`, which the printer reports as an
// error naming the feature, so lowering never aborts the process.

#include "Lowering.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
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

  // Reached only from atomic load, store and poll, which are not supported yet.
  Value getGlobalTimer(RewriterBase &rewriter, Location loc) const override {
    return unsupported(rewriter, loc, "global_timer", {rewriter.getI64Type()});
  }
  StringRef getAtomicSyncScope(tt::MemSyncScope) const override { return ""; }
  Value loadRelaxed(RewriterBase &rewriter, Location loc, Value, Type valueTy,
                    Value, tt::MemSyncScope) const override {
    return unsupported(rewriter, loc, "atomic_load", {valueTy});
  }
  void storeRelaxed(RewriterBase &rewriter, Location loc, Value, Value, Value,
                    tt::MemSyncScope) const override {
    unsupported(rewriter, loc, "atomic_store");
  }

  void printf(RewriterBase &rewriter, Value, int, ValueRange,
              ArrayRef<bool>) const override {
    unsupported(rewriter, rewriter.getUnknownLoc(), "device_print");
  }
  void printf(RewriterBase &rewriter, StringRef, ValueRange,
              ArrayRef<bool>) const override {
    unsupported(rewriter, rewriter.getUnknownLoc(), "device_print");
  }
  void assertFail(RewriterBase &rewriter, Location loc, StringRef, StringRef,
                  StringRef, int) const override {
    unsupported(rewriter, loc, "device_assert");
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
  patterns.add<LoadOpConversion, GetNumProgramsConversion,
               ThreadIdConversion, WarpIdConversion, BarrierConversion>(
      typeConverter, benefit);
  arith::populateCeilFloorDivExpandOpsPatterns(patterns);
  arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  populateMathToLLVMConversionPatterns(typeConverter, patterns);
  ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);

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
