#include "Dots.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LinearLayout.h"

#include <map>

// Triton's layout clean-up pass. Its header (TritonGPU/Transforms/Passes.h)
// includes NVIDIA dialect headers that the Triton SDK does not export; this is
// the declaration its generated Passes.h.inc makes.
namespace mlir::triton::gpu {
std::unique_ptr<::mlir::Pass> createTritonGPURemoveLayoutConversions();
}

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace mtl {
namespace {

constexpr int kFragment = 8;

int log2Exact(int64_t v) {
  int bits = 0;
  while ((int64_t(1) << bits) < v)
    ++bits;
  return bits;
}

// How a dot's output fragments are split over the program's SIMD-groups: a
// wm x wn grid, each SIMD-group's tile kept close to square. Doubling a side
// that has run out of fragments makes SIMD-groups repeat each other's work.
std::pair<int, int> splitWarps(int64_t fm, int64_t fn, int numWarps) {
  int wm = 1, wn = 1;
  while (wm * wn < numWarps) {
    if (fm / wm >= fn / wn && fm / wm > 1)
      wm *= 2;
    else if (fn / wn > 1)
      wn *= 2;
    else if (fm >= fn)
      wm *= 2;
    else
      wn *= 2;
  }
  return {wm, wn};
}

// A rows x cols tensor in SIMD-group-matrix fragments. Each SIMD-group holds
// fragRows x fragCols fragments; its warp-index bits first step along rows
// (`rowWarps` of them, 0 to broadcast), then along columns.
//
// Within a fragment, lane l holds row l1 + 2*l2 + 4*l4 and columns
// 2*l0 + 4*l3 and the next one (measured; the driver checks it on the device).
ttg::LinearEncodingAttr fragmentLayout(MLIRContext *ctx, int64_t rows,
                                       int64_t cols, int64_t fragRows,
                                       int64_t fragCols, int rowWarps,
                                       bool rowWarpsMove, int colWarps,
                                       bool colWarpsMove) {
  using Bases = std::vector<std::vector<int32_t>>;
  Bases reg = {{0, 1}};
  for (int i = 0; i < log2Exact(fragCols); ++i)
    reg.push_back({0, kFragment << i});
  for (int i = 0; i < log2Exact(fragRows); ++i)
    reg.push_back({kFragment << i, 0});
  Bases lane = {{0, 2}, {1, 0}, {2, 0}, {0, 4}, {4, 0}};
  Bases warp;
  for (int i = 0; i < log2Exact(rowWarps); ++i) {
    int64_t step = kFragment * fragRows << i;
    warp.push_back({rowWarpsMove && step < rows ? int32_t(step) : 0, 0});
  }
  for (int i = 0; i < log2Exact(colWarps); ++i) {
    int64_t step = kFragment * fragCols << i;
    warp.push_back({0, colWarpsMove && step < cols ? int32_t(step) : 0});
  }
  auto s = [&](StringRef n) { return StringAttr::get(ctx, n); };
  tt::LinearLayout::BasesT bases;
  bases.insert({s("register"), reg});
  bases.insert({s("lane"), lane});
  bases.insert({s("warp"), warp});
  bases.insert({s("block"), {}});
  tt::LinearLayout ll(std::move(bases),
                      {{s("dim0"), int32_t(rows)}, {s("dim1"), int32_t(cols)}},
                      /*requireSurjective=*/true);
  return ttg::LinearEncodingAttr::get(ctx, std::move(ll));
}

bool matrixElement(Type t) { return t.isF32() || t.isF16() || t.isBF16(); }

// The matrix path takes dots with the same input type (fp32, fp16, bf16), an fp32
// accumulator or fp16 with fp16 inputs, rank 2, and M, N, K multiples of 8.
bool takesMatrixPath(tt::DotOp dot) {
  auto aTy = dot.getA().getType(), bTy = dot.getB().getType();
  auto dTy = dot.getD().getType();
  Type a = aTy.getElementType(), d = dTy.getElementType();
  if (aTy.getRank() != 2 || a != bTy.getElementType() || !matrixElement(a))
    return false;
  if (!(d.isF32() || (d.isF16() && a.isF16())))
    return false;
  int64_t m = aTy.getShape()[0], k = aTy.getShape()[1], n = bTy.getShape()[1];
  return m % kFragment == 0 && n % kFragment == 0 && k % kFragment == 0;
}

Value convertTo(OpBuilder &b, Location loc, Value v, Attribute encoding) {
  auto t = cast<RankedTensorType>(v.getType());
  auto to = RankedTensorType::get(t.getShape(), t.getElementType(), encoding);
  return ttg::ConvertLayoutOp::create(b, loc, to, v);
}

void useMatrixPath(tt::DotOp dot, int numWarps) {
  MLIRContext *ctx = dot.getContext();
  auto aTy = dot.getA().getType(), dTy = dot.getD().getType();
  int64_t m = aTy.getShape()[0], k = aTy.getShape()[1];
  int64_t n = dTy.getShape()[1];
  int64_t fm = m / kFragment, fn = n / kFragment, fk = k / kFragment;
  auto [wm, wn] = splitWarps(fm, fn, numWarps);
  int64_t rowsPerWarp = std::max<int64_t>(1, fm / wm);
  int64_t colsPerWarp = std::max<int64_t>(1, fn / wn);
  auto cEnc = fragmentLayout(ctx, m, n, rowsPerWarp, colsPerWarp, wm, true, wn, true);
  auto aEnc = fragmentLayout(ctx, m, k, rowsPerWarp, fk, wm, true, wn, false);
  auto bEnc = fragmentLayout(ctx, k, n, fk, colsPerWarp, wm, false, wn, true);

  OpBuilder b(dot);
  Location loc = dot.getLoc();
  Value a = convertTo(b, loc, dot.getA(), aEnc);
  Value bv = convertTo(b, loc, dot.getB(), bEnc);
  Value c = convertTo(b, loc, dot.getC(), cEnc);
  auto resultTy = RankedTensorType::get(dTy.getShape(), dTy.getElementType(), cEnc);
  auto mma = tt::DotOp::create(b, loc, resultTy, a, bv, c,
                               dot.getInputPrecision(),
                               dot.getMaxNumImpreciseAcc());
  Value back = ttg::ConvertLayoutOp::create(b, loc, dTy, mma.getResult());
  dot.getResult().replaceAllUsesWith(back);
  dot.erase();
}

// Triton's FMA lowering multiplies in the accumulator's type. A 16-bit float
// accumulator is widened to fp32 for the dot and rounded once after it:
// rounding after every multiply-add loses several percent over a long K,
// while SIMD-group matrices and other GPUs' matrix units round far less often.
void promoteForFMA(tt::DotOp dot) {
  OpBuilder b(dot);
  Location loc = dot.getLoc();
  auto dTy = dot.getD().getType();
  Type acc = dTy.getElementType();
  bool widen = acc.isF16() || acc.isBF16();
  Type compute = widen ? Type(b.getF32Type()) : acc;
  auto withElement = [](RankedTensorType t, Type e) {
    return RankedTensorType::get(t.getShape(), e, t.getEncoding());
  };
  for (unsigned i = 0; i < 3; ++i) {
    Value v = dot->getOperand(i);
    auto t = cast<RankedTensorType>(v.getType());
    Type e = t.getElementType();
    if (e == compute)
      continue;
    Value p;
    if (isa<FloatType>(e) && isa<FloatType>(compute))
      p = arith::ExtFOp::create(b, loc, withElement(t, compute), v);
    else if (e.isInteger() && compute.isInteger())
      p = arith::ExtSIOp::create(b, loc, withElement(t, compute), v);
    else
      continue; // left to the lowering, which reports it
    dot->setOperand(i, p);
  }
  if (!widen)
    return;
  dot.getD().setType(withElement(dTy, compute));
  b.setInsertionPointAfter(dot);
  auto rounded = arith::TruncFOp::create(b, loc, dTy, dot.getD());
  dot.getD().replaceAllUsesExcept(rounded, rounded);
}

bool isFragmentDot(tt::DotOp dot) {
  return isa<ttg::LinearEncodingAttr>(dot.getD().getType().getEncoding()) &&
         isa<ttg::LinearEncodingAttr>(dot.getA().getType().getEncoding());
}

// The two registers of each fragment, by fragment (row, column), found from
// the layout at lane 0 of SIMD-group 0.
std::map<std::pair<int, int>, std::array<int, 2>>
fragmentRegisters(RankedTensorType type) {
  tt::LinearLayout ll = ttg::toLinearLayout(type);
  MLIRContext *ctx = type.getContext();
  auto s = [&](StringRef n) { return StringAttr::get(ctx, n); };
  std::map<std::pair<int, int>, std::array<int, 2>> out;
  int regs = ll.getInDimSize(s("register"));
  for (int r = 0; r < regs; ++r) {
    auto coords = ll.apply({{s("register"), r}, {s("lane"), 0},
                            {s("warp"), 0}, {s("block"), 0}});
    int row = coords[0].second, col = coords[1].second;
    out[{row / kFragment, col / kFragment}][col % 2] = r;
  }
  return out;
}

struct FragmentDotConversion : public ConvertOpToLLVMPattern<tt::DotOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(tt::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFragmentDot(op))
      return failure();
    Location loc = op.getLoc();
    auto aTy = op.getA().getType(), bTy = op.getB().getType();
    auto dTy = op.getD().getType();
    auto a = unpackLLElements(loc, adaptor.getA(), rewriter);
    auto b = unpackLLElements(loc, adaptor.getB(), rewriter);
    auto c = unpackLLElements(loc, adaptor.getC(), rewriter);
    auto aRegs = fragmentRegisters(aTy), bRegs = fragmentRegisters(bTy);
    auto cRegs = fragmentRegisters(dTy);
    int64_t fk = aTy.getShape()[1] / kFragment;

    Type inElem = getTypeConverter()->convertType(aTy.getElementType());
    Type accElem = getTypeConverter()->convertType(dTy.getElementType());
    auto inVec = VectorType::get({2}, inElem);
    auto accVec = VectorType::get({2}, accElem);
    auto pair = [&](VectorType t, ArrayRef<Value> vals, std::array<int, 2> r) {
      Value v = LLVM::UndefOp::create(rewriter, loc, t);
      for (int i = 0; i < 2; ++i)
        v = LLVM::InsertElementOp::create(
            rewriter, loc, v, vals[r[i]],
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(i)));
      return v;
    };
    SmallVector<Value> d(c.begin(), c.end());
    for (auto &[frag, regs] : cRegs) {
      auto [fi, fj] = frag;
      Value acc = pair(accVec, c, regs);
      for (int64_t kk = 0; kk < fk; ++kk) {
        Value av = pair(inVec, a, aRegs.at({fi, int(kk)}));
        Value bv = pair(inVec, b, bRegs.at({int(kk), fj}));
        acc = LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.mtl.mma",
                                              {accVec}, {av, bv, acc})
                  .getResult(0);
      }
      for (int i = 0; i < 2; ++i)
        d[regs[i]] = LLVM::ExtractElementOp::create(
            rewriter, loc, acc,
            LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                     rewriter.getI32IntegerAttr(i)));
    }
    Value result =
        packLLElements(loc, getTypeConverter(), d, rewriter, dTy);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// Every other dot: Triton's shared FMA lowering, on operands in Triton's
// dot-operand layouts.
struct FMADotConversion : public ConvertOpToLLVMPattern<tt::DotOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(tt::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<ttg::BlockedEncodingAttr>(op.getD().getType().getEncoding()))
      return rewriter.notifyMatchFailure(op, "not an FMA-path dot");
    Type acc = op.getD().getType().getElementType();
    if (op.getA().getType().getElementType() != acc ||
        op.getB().getType().getElementType() != acc)
      return rewriter.notifyMatchFailure(op, "operands not promoted");
    return convertFMADot(op, adaptor, getTypeConverter(), rewriter);
  }
};

} // namespace

int rewriteDots(ModuleOp mod, std::string &error) {
  int numWarps = ttg::lookupNumWarps(mod);
  SmallVector<tt::DotOp> dots;
  mod.walk([&](tt::DotOp d) { dots.push_back(d); });
  int matrix = 0;
  for (tt::DotOp dot : dots) {
    if (takesMatrixPath(dot)) {
      useMatrixPath(dot, numWarps);
      ++matrix;
    } else {
      promoteForFMA(dot);
    }
  }
  (void)error;
  return matrix;
}

LogicalResult prepareDots(ModuleOp mod, std::string &error) {
  int matrix = rewriteDots(mod, error);
  if (matrix < 0)
    return failure();
  if (matrix == 0)
    return success();
  PassManager pm(mod.getContext());
  pm.enableVerifier(false);
  pm.addPass(ttg::createTritonGPURemoveLayoutConversions());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  if (failed(pm.run(mod))) {
    error = "Triton's layout clean-up failed after the dot rewrite";
    return failure();
  }
  return success();
}

void populateDotPatterns(LLVMTypeConverter &typeConverter,
                         RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<FragmentDotConversion>(typeConverter,
                                      PatternBenefit(benefit.getBenefit() + 1));
  patterns.add<FMADotConversion>(typeConverter, benefit);
}

} // namespace mtl
