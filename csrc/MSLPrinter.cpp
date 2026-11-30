// LLVM dialect + scf to Metal Shading Language.
//
// The printer handles a closed set of ops; anything else is an error that
// names the op. The output is meant to be read:
//   - one statement per op, with constants written inline as literals
//   - kernel arguments named after the Triton parameters, other values after
//     the Triton variable they come from when the location names one
//   - a `// file:line` comment whenever the Triton source line changes
//   - no declarations for unused values
//
// Signless LLVM integers are printed as signed MSL types. Operations whose
// meaning depends on signedness (division, shifts, comparisons, extensions)
// convert to the unsigned type explicitly, and add, sub, mul and shl are done
// in the unsigned type so that overflow wraps as it does in LLVM, instead of
// being undefined behaviour in MSL's C++ rules.

#include "MSLPrinter.h"

#include <map>
#include "Prelude.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Path.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <optional>

using namespace mlir;

namespace mtl {
namespace {

constexpr unsigned kMaxBuffers = 31; // Metal's buffer argument table size

const llvm::StringSet<> &reservedWords() {
  static const llvm::StringSet<> words = {
      // C++ keywords that are valid Python identifiers
      "auto", "bool", "break", "case", "catch", "char", "class", "const",
      "constexpr", "continue", "default", "delete", "do", "double", "else",
      "enum", "explicit", "extern", "false", "float", "for", "friend", "goto",
      "if", "inline", "int", "long", "mutable", "namespace", "new", "operator",
      "private", "protected", "public", "register", "return", "short",
      "signed", "sizeof", "static", "struct", "switch", "template", "this",
      "throw", "true", "try", "typedef", "typename", "union", "unsigned",
      "using", "virtual", "void", "volatile", "while", "and", "or", "not",
      "xor", "nullptr",
      // MSL address spaces, function qualifiers and types
      "device", "constant", "thread", "threadgroup", "threadgroup_imageblock",
      "ray_data", "object_data", "kernel", "vertex", "fragment", "half",
      "bfloat", "uchar", "ushort", "uint", "ulong", "size_t", "ptrdiff_t",
      "metal", "array", "vec", "select", "min", "max", "abs", "fabs",
      "sqrt", "exp", "log", "sin", "cos", "fma", "as_type"};
  return words;
}

std::string sanitize(StringRef name) {
  std::string out;
  for (char c : name)
    out += (isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
  if (out.empty() || isdigit(static_cast<unsigned char>(out[0])))
    out = "v_" + out;
  if (reservedWords().contains(out) || StringRef(out).starts_with("mtl_"))
    out += "_";
  return out;
}

std::optional<std::pair<std::string, unsigned>> fileLine(Location loc) {
  if (auto f = dyn_cast<FileLineColLoc>(loc))
    return std::make_pair(llvm::sys::path::filename(f.getFilename()).str(),
                          f.getLine());
  if (auto n = dyn_cast<NameLoc>(loc))
    return fileLine(n.getChildLoc());
  if (auto c = dyn_cast<CallSiteLoc>(loc))
    return fileLine(c.getCallee());
  if (auto fused = dyn_cast<FusedLoc>(loc))
    for (Location sub : fused.getLocations())
      if (auto r = fileLine(sub))
        return r;
  return std::nullopt;
}

std::optional<std::string> nameHint(Location loc) {
  if (auto n = dyn_cast<NameLoc>(loc))
    return n.getName().str();
  if (auto c = dyn_cast<CallSiteLoc>(loc))
    return nameHint(c.getCallee());
  if (auto fused = dyn_cast<FusedLoc>(loc))
    for (Location sub : fused.getLocations())
      if (auto r = nameHint(sub))
        return r;
  return std::nullopt;
}

std::string fmtFloat(double d) {
  char buf[64];
  snprintf(buf, sizeof buf, "%.9g", d);
  std::string s = buf;
  if (s.find_first_of(".en") == std::string::npos)
    s += ".0";
  return s;
}

// GPU families on which a feature was measured to behave as the backend
// assumes; elsewhere a kernel that needs it fails with an error naming it.
bool measuredFamily(StringRef family) { return family == "apple9"; }

class Printer {
public:
  Printer(ModuleOp mod, bool fpFusion) : mod(mod), fpFusion(fpFusion) {}
  PrintedKernel run();

private:
  ModuleOp mod;
  bool fpFusion;
  PrintedKernel result;
  llvm::DenseMap<Value, std::string> names;
  // For pointer values: the element type their expression is typed as.
  llvm::DenseMap<Value, std::string> ptrElem;
  llvm::DenseMap<Type, std::string> structNames;
  std::string structDefs;
  // SIMD-group multiply-accumulate helpers, by input and accumulator type.
  std::map<std::string, std::string> mmaHelpers;
  std::string body;
  int indent = 1;
  unsigned nextId = 0;
  std::optional<std::pair<std::string, unsigned>> lastLine;
  bool usesDebug = false;
  bool usesPid = false, usesNpid = false, usesTid = false, usesSgid = false,
       usesLane = false, usesSmem = false, usesAtomicHelpers = false,
       usesMathPrelude = false;
  // String globals (printf formats, assert messages), by the values that
  // point at them.
  llvm::DenseMap<Value, std::string> strings;
  // The Apple GPU family the module targets ("apple9"), from ttg.target.
  std::string family;

  // Errors ----------------------------------------------------------------
  bool failed() const { return !result.error.empty(); }
  void fail(Operation *op, const Twine &msg, bool unsupported) {
    if (failed())
      return;
    std::string where;
    if (op)
      if (auto fl = fileLine(op->getLoc()))
        where = " (" + fl->first + ":" + std::to_string(fl->second) + ")";
    result.error = msg.str() + where;
    result.unsupported = unsupported;
  }
  void unsupportedOp(Operation *op) {
    fail(op, "cannot print '" + op->getName().getStringRef() + "' as MSL",
         true);
  }

  // Output ----------------------------------------------------------------
  void line(const std::string &s) {
    body.append(2 * indent, ' ');
    body += s;
    body += '\n';
  }
  void noteLocation(Operation *op) {
    auto fl = fileLine(op->getLoc());
    if (!fl || fl == lastLine)
      return;
    lastLine = fl;
    line("// " + fl->first + ":" + std::to_string(fl->second));
  }
  std::string fresh(Operation *op) {
    std::string base = "v";
    if (op)
      if (auto hint = nameHint(op->getLoc()))
        base = sanitize(*hint);
    return base + "_" + std::to_string(nextId++);
  }

  // Types -----------------------------------------------------------------
  std::string scalarName(Type t, Operation *op) {
    if (auto i = dyn_cast<IntegerType>(t)) {
      switch (i.getWidth()) {
      case 1: return "bool";
      case 8: return "char";
      case 16: return "short";
      case 32: return "int";
      case 64: return "long";
      }
    }
    if (t.isF16())
      return "half";
    if (t.isF32())
      return "float";
    if (t.isBF16()) {
      if (!measuredFamily(family))
        fail(op, "mtl-triton: bfloat16 is not supported on " + family +
                     " yet (its rounding has been measured on apple9 only)",
             true);
      return "bfloat";
    }
    if (t.isF64()) {
      fail(op, "fp64 is not supported: Metal has no double type on the GPU",
           true);
      return "";
    }
    std::string s;
    llvm::raw_string_ostream os(s);
    os << t;
    fail(op, "type " + s + " has no MSL equivalent", true);
    return "";
  }
  std::string addressSpace(Type t, Operation *op) {
    auto p = cast<LLVM::LLVMPointerType>(t);
    if (p.getAddressSpace() == 1)
      return "device";
    if (p.getAddressSpace() == 3)
      return "threadgroup";
    fail(op, "pointer address space " + Twine(p.getAddressSpace()) +
                 " has no MSL equivalent",
         false);
    return "";
  }
  std::string typeName(Type t, Operation *op) {
    if (auto v = dyn_cast<VectorType>(t)) {
      std::string e = scalarName(v.getElementType(), op);
      int64_t n = v.getNumElements();
      if (v.getRank() == 1 && n >= 2 && n <= 4)
        return e + std::to_string(n);
      return "array<" + e + ", " + std::to_string(n) + ">";
    }
    if (isa<LLVM::LLVMPointerType>(t))
      return addressSpace(t, op) + " uchar*";
    if (auto st = dyn_cast<LLVM::LLVMStructType>(t))
      return structName(st, op);
    if (auto a = dyn_cast<LLVM::LLVMArrayType>(t))
      return "array<" + typeName(a.getElementType(), op) + ", " +
             std::to_string(a.getNumElements()) + ">";
    return scalarName(t, op);
  }
  std::string unsignedName(Type t, Operation *op) {
    std::string s = typeName(t, op);
    for (const char *p : {"char", "short", "int", "long"})
      if (StringRef(s).starts_with(p))
        return "u" + s;
    return s;
  }
  std::string structName(LLVM::LLVMStructType st, Operation *op) {
    auto it = structNames.find(st);
    if (it != structNames.end())
      return it->second;
    std::string fields;
    unsigned i = 0;
    for (Type f : st.getBody())
      fields += "  " + typeName(f, op) + " f" + std::to_string(i++) + ";\n";
    std::string name = "S" + std::to_string(structNames.size());
    structNames[st] = name;
    structDefs += "struct " + name + " {\n" + fields + "};\n\n";
    return name;
  }

  // Values ----------------------------------------------------------------
  std::string val(Value v) {
    auto it = names.find(v);
    if (it != names.end())
      return it->second;
    fail(v.getDefiningOp(), "internal error: value used before definition",
         false);
    return "?";
  }
  // `val`, parenthesised unless it is a plain identifier or number.
  std::string opnd(Value v) {
    std::string s = val(v);
    for (char c : s)
      if (!(isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.'))
        return "(" + s + ")";
    return s;
  }
  // A pointer value as a pointer to `elem` in its address space.
  std::string ptrAs(Value v, const std::string &elem, Operation *op) {
    auto it = ptrElem.find(v);
    if (it != ptrElem.end() && it->second == elem)
      return val(v);
    return "(" + addressSpace(v.getType(), op) + " " + elem + "*)" + opnd(v);
  }
  // `v` as stored into a variable declared with typeName(v.getType()).
  std::string valAsDeclared(Value v, Operation *op) {
    if (isa<LLVM::LLVMPointerType>(v.getType()))
      return ptrAs(v, "uchar", op);
    return val(v);
  }
  void def(Operation *op, Value r, const std::string &expr,
           std::string type = "") {
    if (type.empty())
      type = typeName(r.getType(), op);
    std::string name = fresh(op);
    line(type + " " + name + " = " + expr + ";");
    names[r] = name;
  }
  std::string declare(Operation *op, Type t) {
    std::string name = fresh(op);
    line(typeName(t, op) + " " + name + ";");
    return name;
  }

  // Literals --------------------------------------------------------------
  std::string intLiteral(APInt v, Type t) {
    unsigned w = cast<IntegerType>(t).getWidth();
    v = v.sextOrTrunc(w);
    if (w == 1)
      return v.isZero() ? "false" : "true";
    int64_t s = v.getSExtValue();
    std::string digits = std::to_string(s);
    auto signedLit = [&](const std::string &lit) {
      return s < 0 ? "(" + lit + ")" : lit;
    };
    switch (w) {
    case 8: return "char(" + digits + ")";
    case 16: return "short(" + digits + ")";
    case 32: return s == INT32_MIN ? "int(0x80000000u)" : signedLit(digits);
    case 64:
      return s == INT64_MIN ? "long(0x8000000000000000ul)"
                            : signedLit(digits + "l");
    }
    return signedLit(digits);
  }
  std::string floatLiteral(APFloat v, Type t, Operation *op) {
    std::string ty = scalarName(t, op);
    if (!v.isFinite()) {
      char buf[64];
      uint64_t bits = v.bitcastToAPInt().getZExtValue();
      if (t.isF32())
        snprintf(buf, sizeof buf, "as_type<float>(0x%08" PRIx64 "u)", bits);
      else
        snprintf(buf, sizeof buf, "as_type<%s>(ushort(0x%04" PRIx64 "))",
                 ty.c_str(), bits);
      return buf;
    }
    bool lost = false;
    v.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
    std::string f = fmtFloat(v.convertToFloat()) + "f";
    if (f[0] == '-')
      f = "(" + f + ")";
    return t.isF32() ? f : ty + "(" + f + ")";
  }
  std::string literal(Attribute a, Type t, Operation *op) {
    if (auto v = dyn_cast<VectorType>(t)) {
      auto dense = dyn_cast<DenseElementsAttr>(a);
      if (!dense) {
        unsupportedOp(op);
        return "";
      }
      std::string parts;
      Type e = v.getElementType();
      if (dense.isSplat()) {
        parts = isa<IntegerType>(e)
                    ? intLiteral(dense.getSplatValue<APInt>(), e)
                    : floatLiteral(dense.getSplatValue<APFloat>(), e, op);
      } else if (isa<IntegerType>(e)) {
        for (APInt x : dense.getValues<APInt>())
          parts += (parts.empty() ? "" : ", ") + intLiteral(x, e);
      } else {
        for (APFloat x : dense.getValues<APFloat>())
          parts += (parts.empty() ? "" : ", ") + floatLiteral(x, e, op);
      }
      return typeName(t, op) + "(" + parts + ")";
    }
    if (auto i = dyn_cast<IntegerAttr>(a)) {
      if (isa<IntegerType>(t))
        return intLiteral(i.getValue(), t);
    }
    if (auto f = dyn_cast<FloatAttr>(a))
      return floatLiteral(f.getValue(), t, op);
    unsupportedOp(op);
    return "";
  }
  std::optional<int64_t> constInt(Value v) {
    if (auto c = v.getDefiningOp<LLVM::ConstantOp>())
      if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
        return i.getValue().getSExtValue();
    return std::nullopt;
  }

  // Expressions -----------------------------------------------------------
  // Integer add, sub, mul and shl wrap; done in the unsigned type.
  std::string wrapping(Operation *op, StringRef sym) {
    Type t = op->getResult(0).getType();
    if (getElementTypeOrSelf(t).isInteger(1)) {
      if (sym == "*")
        return opnd(op->getOperand(0)) + " && " + opnd(op->getOperand(1));
      return opnd(op->getOperand(0)) + " != " + opnd(op->getOperand(1));
    }
    std::string ty = typeName(t, op), u = unsignedName(t, op);
    return ty + "(" + u + "(" + val(op->getOperand(0)) + ") " + sym.str() +
           " " + u + "(" + val(op->getOperand(1)) + "))";
  }
  std::string unsignedBinary(Operation *op, StringRef sym) {
    Type t = op->getResult(0).getType();
    std::string ty = typeName(t, op), u = unsignedName(t, op);
    return ty + "(" + u + "(" + val(op->getOperand(0)) + ") " + sym.str() +
           " " + u + "(" + val(op->getOperand(1)) + "))";
  }
  std::string binary(Operation *op, StringRef sym) {
    return opnd(op->getOperand(0)) + " " + sym.str() + " " +
           opnd(op->getOperand(1));
  }
  std::string mathCall(Operation *op, StringRef fn, bool precise) {
    Type t = op->getResult(0).getType();
    Type elem = getElementTypeOrSelf(t);
    // The math library has no bfloat overloads: compute in float, which holds
    // every bfloat exactly, and round once.
    bool viaFloat = elem.isBF16();
    std::string args;
    for (Value v : op->getOperands())
      args += (args.empty() ? "" : ", ") +
              (viaFloat ? "float(" + val(v) + ")" : val(v));
    std::string call = ((precise && (elem.isF32() || viaFloat)) ? "precise::" : "") +
                       fn.str() + "(" + args + ")";
    return viaFloat ? typeName(t, op) + "(" + call + ")" : call;
  }

  bool emitICmp(LLVM::ICmpOp op) {
    using P = LLVM::ICmpPredicate;
    Value l = op.getLhs(), r = op.getRhs();
    std::string a, b;
    if (isa<LLVM::LLVMPointerType>(l.getType())) {
      a = ptrAs(l, "uchar", op);
      b = ptrAs(r, "uchar", op);
    } else if (llvm::is_contained({P::ult, P::ule, P::ugt, P::uge},
                                  op.getPredicate())) {
      std::string u = unsignedName(l.getType(), op);
      a = u + "(" + val(l) + ")";
      b = u + "(" + val(r) + ")";
    } else {
      a = opnd(l);
      b = opnd(r);
    }
    const char *sym = nullptr;
    switch (op.getPredicate()) {
    case P::eq: sym = "=="; break;
    case P::ne: sym = "!="; break;
    case P::slt: case P::ult: sym = "<"; break;
    case P::sle: case P::ule: sym = "<="; break;
    case P::sgt: case P::ugt: sym = ">"; break;
    case P::sge: case P::uge: sym = ">="; break;
    }
    def(op, op.getResult(), a + " " + sym + " " + b);
    return true;
  }

  bool emitFCmp(LLVM::FCmpOp op) {
    using P = LLVM::FCmpPredicate;
    std::string a = opnd(op.getLhs()), b = opnd(op.getRhs()), e;
    switch (op.getPredicate()) {
    case P::_false: e = "false"; break;
    case P::_true: e = "true"; break;
    case P::oeq: e = a + " == " + b; break;
    case P::ogt: e = a + " > " + b; break;
    case P::oge: e = a + " >= " + b; break;
    case P::olt: e = a + " < " + b; break;
    case P::ole: e = a + " <= " + b; break;
    case P::one: e = "(" + a + " < " + b + ") || (" + a + " > " + b + ")"; break;
    case P::ord: e = "!isnan(" + a + ") && !isnan(" + b + ")"; break;
    case P::ueq: e = "!((" + a + " < " + b + ") || (" + a + " > " + b + "))"; break;
    case P::ugt: e = "!(" + a + " <= " + b + ")"; break;
    case P::uge: e = "!(" + a + " < " + b + ")"; break;
    case P::ult: e = "!(" + a + " >= " + b + ")"; break;
    case P::ule: e = "!(" + a + " > " + b + ")"; break;
    case P::une: e = a + " != " + b; break;
    case P::uno: e = "isnan(" + a + ") || isnan(" + b + ")"; break;
    }
    if (isa<VectorType>(op.getLhs().getType())) {
      unsupportedOp(op);
      return false;
    }
    def(op, op.getResult(), e);
    return true;
  }

  bool emitCast(Operation *op) {
    Value src = op->getOperand(0);
    Value res = op->getResult(0);
    Type from = getElementTypeOrSelf(src.getType());
    Type to = getElementTypeOrSelf(res.getType());
    std::string t = typeName(res.getType(), op);
    std::string s = val(src);
    bool fromBool = from.isInteger(1);
    std::string e;
    if (isa<LLVM::TruncOp>(op))
      e = to.isInteger(1) ? t + "(" + opnd(src) + " & 1)" : t + "(" + s + ")";
    else if (isa<LLVM::ZExtOp, LLVM::UIToFPOp>(op))
      e = fromBool ? t + "(" + s + ")"
                   : t + "(" + unsignedName(src.getType(), op) + "(" + s + "))";
    else if (isa<LLVM::SExtOp, LLVM::SIToFPOp>(op))
      e = fromBool ? "(" + s + " ? " + t + "(-1) : " + t + "(0))"
                   : t + "(" + s + ")";
    else if (isa<LLVM::FPToUIOp>(op))
      e = t + "(" + unsignedName(res.getType(), op) + "(" + s + "))";
    else // fpext, fptrunc, fptosi
      e = t + "(" + s + ")";
    def(op, res, e);
    return true;
  }

  bool emitIntrinsicCall(LLVM::CallIntrinsicOp op) {
    StringRef name = op.getIntrin();
    if (!name.consume_front("llvm.mtl.")) {
      unsupportedOp(op);
      return false;
    }
    if (name.consume_front("libdevice."))
      return emitLibdevice(op, name);
    if (name.consume_front("debug_print."))
      return emitDebugPrint(op, name);
    if (name == "debug_assert")
      return emitDebugAssert(op);
    if (name.consume_front("unsupported.")) {
      fail(op, "mtl-triton: " + name.str() + " is not supported yet", true);
      return false;
    }
    auto args = op.getArgs();
    auto builtin = [&](const std::string &expr) {
      def(op, op.getResult(0), "int(" + expr + ")");
      return true;
    };
    if (name == "thread_index_in_threadgroup")
      return usesTid = true, builtin("mtl_tid");
    if (name == "simdgroup_index_in_threadgroup")
      return usesSgid = true, builtin("mtl_sgid");
    if (name == "thread_index_in_simdgroup")
      return usesLane = true, builtin("mtl_lane");
    if (name.consume_front("threadgroup_position_in_grid."))
      return usesPid = true, builtin("mtl_pid." + name.str());
    if (name.consume_front("threadgroups_per_grid."))
      return usesNpid = true, builtin("mtl_npid." + name.str());
    if (name == "threadgroup_barrier") {
      int64_t flags = constInt(args[0]).value_or(3);
      std::string f = flags == 0   ? "mem_flags::mem_none"
                      : flags == 1 ? "mem_flags::mem_threadgroup"
                      : flags == 2 ? "mem_flags::mem_device"
                                   : "mem_flags::mem_device | "
                                     "mem_flags::mem_threadgroup";
      line("threadgroup_barrier(" + f + ");");
      return true;
    }
    if (name == "simdgroup_barrier") {
      line("simdgroup_barrier(mem_flags::mem_none);");
      return true;
    }
    if (name == "simd_shuffle_xor" || name == "simd_shuffle_up" ||
        name == "simd_shuffle") {
      // MSL's shuffles take 8-, 16- and 32-bit integers, half and float
      // (and vectors of them); other types move as bits of one of those.
      Type t = args[0].getType();
      std::string lane = "ushort(" + val(args[1]) + ")";
      auto shuffle = [&](const std::string &x) {
        return name.str() + "(" + x + ", " + lane + ")";
      };
      std::string x = val(args[0]);
      std::string expr;
      if (isa<LLVM::LLVMPointerType>(t)) {
        // Pointers cross lanes as their 64 bits.
        std::string bits = "as_type<uint2>(ulong(" + ptrAs(args[0], "uchar", op) + "))";
        def(op, op.getResult(0),
            "(" + addressSpace(t, op) + " uchar*)as_type<ulong>(" + shuffle(bits) + ")");
        ptrElem[op.getResult(0)] = "uchar";
        return !failed();
      }
      if (t.isInteger(1))
        expr = shuffle("uchar(" + x + ")") + " != 0";
      else if (t.isBF16())
        expr = "as_type<bfloat>(" + shuffle("as_type<ushort>(" + x + ")") + ")";
      else if (t.isInteger(64))
        expr = "as_type<long>(" + shuffle("as_type<uint2>(" + x + ")") + ")";
      else if (t.isIntOrFloat() && t.getIntOrFloatBitWidth() <= 32)
        expr = shuffle(x);
      else {
        unsupportedOp(op);
        return false;
      }
      def(op, op.getResult(0), expr);
      return true;
    }
    if (name == "mma") {
      // One SIMD-group 8x8x8 multiply-accumulate. Each lane passes its two
      // elements of A, B and C (the fragment layout the dot rewrite chose)
      // and gets its two elements of the result.
      Type in = cast<VectorType>(args[0].getType()).getElementType();
      Type acc = cast<VectorType>(args[2].getType()).getElementType();
      std::string a = typeName(in, op), c = typeName(acc, op);
      std::string fn = "mtl_mma_" + a + "_" + c;
      if (!mmaHelpers.count(fn))
        mmaHelpers[fn] =
            "inline " + c + "2 " + fn + "(" + a + "2 a, " + a + "2 b, " + c +
            "2 c) {\n"
            "  simdgroup_matrix<" + a + ", 8, 8> ma, mb;\n"
            "  simdgroup_matrix<" + c + ", 8, 8> mc;\n"
            "  ma.thread_elements()[0] = a[0]; ma.thread_elements()[1] = a[1];\n"
            "  mb.thread_elements()[0] = b[0]; mb.thread_elements()[1] = b[1];\n"
            "  mc.thread_elements()[0] = c[0]; mc.thread_elements()[1] = c[1];\n"
            "  simdgroup_multiply_accumulate(mc, ma, mb, mc);\n"
            "  return " + c + "2(mc.thread_elements()[0], mc.thread_elements()[1]);\n"
            "}\n";
      def(op, op.getResult(0),
          fn + "(" + val(args[0]) + ", " + val(args[1]) + ", " + val(args[2]) + ")");
      return !failed();
    }
    if (name == "simd_ballot") {
      std::string t = typeName(op.getResult(0).getType(), op);
      def(op, op.getResult(0),
          t + "(static_cast<simd_vote::vote_t>(simd_ballot(" + val(args[0]) +
              ")))");
      return true;
    }
    unsupportedOp(op);
    return false;
  }

  // libdevice -------------------------------------------------------------
  // `llvm.mtl.libdevice.__mtl_<function>_<dtypes>` calls (mtl_triton's
  // libdevice module, math.erf, tt.mulhiui). Templates use $0, $1, ... for the
  // arguments; a template naming an mtl_ function needs the math prelude.
  // Floating-point arguments of fp16 or bf16 are computed in float.
  static const llvm::StringMap<const char *> &libdeviceTable() {
    static const llvm::StringMap<const char *> t = {
        // integers; a _u32/_u64 key overrides for unsigned arguments
        {"clz", "int(clz($0))"},
        {"popc", "int(popcount($0))"},
        {"ffs", "($0 == 0 ? 0 : int(ctz($0)) + 1)"},
        {"brev", "reverse_bits($0)"},
        {"mulhi", "mulhi($0, $1)"},
        {"mulhi_u32", "as_type<int>(mulhi(as_type<uint>($0), as_type<uint>($1)))"},
        {"mulhi_u64", "as_type<long>(mulhi(as_type<ulong>($0), as_type<ulong>($1)))"},
        {"mul24", "mul24($0, $1)"},
        {"mul24_u32", "as_type<int>(mul24(as_type<uint>($0), as_type<uint>($1)))"},
        {"hadd", "hadd($0, $1)"},
        {"hadd_u32", "as_type<int>(hadd(as_type<uint>($0), as_type<uint>($1)))"},
        {"rhadd", "rhadd($0, $1)"},
        {"rhadd_u32", "as_type<int>(rhadd(as_type<uint>($0), as_type<uint>($1)))"},
        {"sad", "int(absdiff($0, $1) + as_type<uint>($2))"},
        {"sad_u32", "as_type<int>(absdiff(as_type<uint>($0), as_type<uint>($1)) + as_type<uint>($2))"},
        {"abs_i32", "abs($0)"},
        {"abs_i64", "abs($0)"},
        {"abs", "fabs($0)"},
        // rounding and classification
        {"floor", "floor($0)"},
        {"ceil", "ceil($0)"},
        {"trunc", "trunc($0)"},
        {"round", "round($0)"},
        {"rint", "rint($0)"},
        {"nearbyint", "rint($0)"},
        {"llrint", "long(rint($0))"},
        {"llround", "long(round($0))"},
        {"isnan", "int(isnan($0))"},
        {"isinf", "int(isinf($0))"},
        {"finitef", "int(isfinite($0))"},
        {"signbit", "int(signbit($0))"},
        {"ilogb", "ilogb($0)"},
        {"logb", "mtl_logb($0)"},
        {"saturatef", "saturate($0)"},
        {"copysign", "copysign($0, $1)"},
        {"nextafter", "nextafter($0, $1)"},
        {"fdim", "fdim($0, $1)"},
        {"fmod", "fmod($0, $1)"},
        {"remainder", "mtl_remainder($0, $1)"},
        {"ldexp", "ldexp($0, $1)"},
        {"scalbn", "ldexp($0, $1)"},
        // round-to-nearest arithmetic (Metal's own rounding)
        {"add_rn", "$0 + $1"},
        {"sub_rn", "$0 - $1"},
        {"mul_rn", "$0 * $1"},
        {"div_rn", "$0 / $1"},
        {"rcp_rn", "1.0f / $0"},
        {"sqrt_rn", "sqrt($0)"},
        {"rsqrt_rn", "precise::rsqrt($0)"},
        {"fma_rn", "fma($0, $1, $2)"},
        {"fma", "fma($0, $1, $2)"},
        {"fast_dividef", "fast::divide($0, $1)"},
        // conversions
        {"float2int_rn", "int(rint($0))"},
        {"float2int_rz", "int($0)"},
        {"float2int_rd", "int(floor($0))"},
        {"float2int_ru", "int(ceil($0))"},
        {"float2uint_rn", "as_type<int>(uint(rint($0)))"},
        {"float2uint_rz", "as_type<int>(uint($0))"},
        {"float2uint_rd", "as_type<int>(uint(floor($0)))"},
        {"float2uint_ru", "as_type<int>(uint(ceil($0)))"},
        {"float2ll_rn", "long(rint($0))"},
        {"float2ll_rz", "long($0)"},
        {"float2ll_rd", "long(floor($0))"},
        {"float2ll_ru", "long(ceil($0))"},
        {"float2ull_rn", "as_type<long>(ulong(rint($0)))"},
        {"float2ull_rz", "as_type<long>(ulong($0))"},
        {"float2ull_rd", "as_type<long>(ulong(floor($0)))"},
        {"float2ull_ru", "as_type<long>(ulong(ceil($0)))"},
        {"int2float_rn", "float($0)"},
        {"uint2float_rn", "float(as_type<uint>($0))"},
        {"ll2float_rn", "float($0)"},
        {"ull2float_rn", "float(as_type<ulong>($0))"},
        {"int_as_float", "as_type<float>($0)"},
        {"uint_as_float", "as_type<float>($0)"},
        {"float_as_int", "as_type<int>($0)"},
        {"float_as_uint", "as_type<int>($0)"},
        // powers, exponentials, logarithms
        {"sqrt", "sqrt($0)"},
        {"rsqrt", "precise::rsqrt($0)"},
        {"cbrt", "mtl_cbrt($0)"},
        {"rcbrt", "1.0f / mtl_cbrt($0)"},
        {"exp", "precise::exp($0)"},
        {"exp2", "precise::exp2($0)"},
        {"exp10", "precise::exp10($0)"},
        {"expm1", "mtl_expm1($0)"},
        {"log", "precise::log($0)"},
        {"log2", "precise::log2($0)"},
        {"log10", "precise::log10($0)"},
        {"log1p", "mtl_log1p($0)"},
        {"pow", "precise::pow($0, $1)"},
        {"pown", "mtl_pown($0, $1)"},
        {"hypot", "mtl_hypot($0, $1)"},
        {"rhypot", "1.0f / mtl_hypot($0, $1)"},
        {"norm3d", "mtl_norm3d($0, $1, $2)"},
        {"rnorm3d", "1.0f / mtl_norm3d($0, $1, $2)"},
        {"norm4d", "mtl_norm4d($0, $1, $2, $3)"},
        {"rnorm4d", "1.0f / mtl_norm4d($0, $1, $2, $3)"},
        // trigonometric and hyperbolic
        {"sin", "precise::sin($0)"},
        {"cos", "precise::cos($0)"},
        {"tan", "precise::tan($0)"},
        {"sinpi", "precise::sinpi($0)"},
        {"cospi", "precise::cospi($0)"},
        {"asin", "precise::asin($0)"},
        {"acos", "precise::acos($0)"},
        {"atan", "precise::atan($0)"},
        {"atan2", "precise::atan2($0, $1)"},
        {"sinh", "precise::sinh($0)"},
        {"cosh", "precise::cosh($0)"},
        {"tanh", "precise::tanh($0)"},
        {"asinh", "precise::asinh($0)"},
        {"acosh", "precise::acosh($0)"},
        {"atanh", "precise::atanh($0)"},
        // fast variants
        {"fast_sinf", "fast::sin($0)"},
        {"fast_cosf", "fast::cos($0)"},
        {"fast_tanf", "fast::tan($0)"},
        {"fast_expf", "fast::exp($0)"},
        {"fast_exp10f", "fast::exp10($0)"},
        {"fast_logf", "fast::log($0)"},
        {"fast_log2f", "fast::log2($0)"},
        {"fast_log10f", "fast::log10($0)"},
        {"fast_tanhf", "fast::tanh($0)"},
        {"fast_powf", "fast::pow($0, $1)"},
        // special functions (math prelude)
        {"erf", "mtl_erf($0)"},
        {"erfc", "mtl_erfc($0)"},
        {"erfcx", "mtl_erfcx($0)"},
        {"erfinv", "mtl_erfinv($0)"},
        {"erfcinv", "mtl_erfcinv($0)"},
        {"normcdf", "mtl_normcdf($0)"},
        {"normcdfinv", "mtl_normcdfinv($0)"},
        {"lgamma", "mtl_lgamma($0)"},
        {"tgamma", "mtl_tgamma($0)"},
        {"j0", "mtl_j0($0)"},
        {"j1", "mtl_j1($0)"},
        {"jn", "mtl_jn($0, $1)"},
        {"y0", "mtl_y0($0)"},
        {"y1", "mtl_y1($0)"},
        {"yn", "mtl_yn($0, $1)"},
        {"cyl_bessel_i0", "mtl_i0($0)"},
        {"cyl_bessel_i1", "mtl_i1($0)"},
    };
    return t;
  }

  bool emitLibdevice(LLVM::CallIntrinsicOp op, StringRef symbol) {
    StringRef fn = symbol;
    if (!fn.consume_front("__mtl_")) {
      unsupportedOp(op);
      return false;
    }
    // Strip the argument dtypes; remember the first one.
    static const llvm::StringSet<> dtypes = {"f32", "f16", "bf16", "i32",
                                             "i64", "u32", "u64"};
    std::string first;
    while (true) {
      auto [head, tail] = fn.rsplit('_');
      if (tail.empty() || head.empty() || !dtypes.contains(tail))
        break;
      first = tail.str();
      fn = head;
    }
    auto args = op.getArgs();
    std::string key = fn.str();
    if (key == "umulhi") // tt.mulhiui: the high half of an unsigned product
      key = op.getResult(0).getType().isInteger(64) ? "mulhi_u64" : "mulhi_u32";
    if (key == "pow" && args.size() == 2 && isa<IntegerType>(args[1].getType()))
      key = "pown";
    const auto &table = libdeviceTable();
    auto it = table.find(key + "_" + first);
    if (it == table.end())
      it = table.find(key);
    if (it == table.end()) {
      fail(op, "mtl-triton: libdevice function '" + fn.str() +
                   "' has no Metal implementation",
           true);
      return false;
    }
    std::string expr = it->second;
    if (StringRef(expr).contains("mtl_"))
      usesMathPrelude = true;
    for (int i = int(args.size()) - 1; i >= 0; --i) {
      Value a = args[i];
      Type t = a.getType();
      std::string v = (t.isF16() || t.isBF16()) ? "float(" + val(a) + ")"
                                                : opnd(a);
      std::string ph = "$" + std::to_string(i);
      for (size_t at; (at = expr.find(ph)) != std::string::npos;)
        expr.replace(at, ph.size(), v);
    }
    Type rt = op.getResult(0).getType();
    std::string rty = typeName(rt, op);
    if (rt.isF16() || rt.isBF16())
      expr = rty + "(" + expr + ")";
    def(op, op.getResult(0), expr);
    return !failed();
  }

  // `llvm.intr.*` ops, by name.
  bool emitLLVMIntrinsic(Operation *op, StringRef name) {
    Type t = op->getNumResults() ? op->getResult(0).getType() : Type();
    if (name == "assume" || name.starts_with("lifetime"))
      return true;
    static const llvm::StringMap<std::pair<const char *, bool>> fns = {
        {"fabs", {"fabs", false}},   {"maxnum", {"fmax", false}},
        {"minnum", {"fmin", false}}, {"sqrt", {"sqrt", true}},
        {"exp", {"exp", true}},      {"exp2", {"exp2", true}},
        {"log", {"log", true}},      {"log2", {"log2", true}},
        {"sin", {"sin", true}},      {"cos", {"cos", true}},
        {"floor", {"floor", false}}, {"ceil", {"ceil", false}},
        {"trunc", {"trunc", false}}, {"round", {"round", false}},
        {"rint", {"rint", false}},   {"fma", {"fma", true}},
        // fmuladd allows but does not require fusion; fma rounds once.
        {"fmuladd", {"fma", true}},
        {"copysign", {"copysign", false}}, {"pow", {"pow", true}},
        {"smax", {"max", false}},    {"smin", {"min", false}}};
    auto it = fns.find(name);
    if (it != fns.end()) {
      def(op, op->getResult(0),
          mathCall(op, it->second.first, it->second.second));
      return true;
    }
    if (name == "umax" || name == "umin") {
      std::string u = unsignedName(t, op);
      def(op, op->getResult(0),
          typeName(t, op) + "(" + name.drop_front(1).str() + "(" + u + "(" +
              val(op->getOperand(0)) + "), " + u + "(" +
              val(op->getOperand(1)) + ")))");
      return true;
    }
    // Bit counts; MSL's clz and ctz give the bit width for zero, which is
    // what LLVM's ctlz and cttz give unless zero is poison.
    static const llvm::StringMap<const char *> bits = {
        {"ctpop", "popcount"}, {"ctlz", "clz"}, {"cttz", "ctz"}};
    if (auto b = bits.find(name); b != bits.end() && t.isInteger() &&
                                  !t.isInteger(1)) {
      def(op, op->getResult(0),
          std::string(b->second) + "(" + val(op->getOperand(0)) + ")");
      return true;
    }
    if (name == "abs") {
      def(op, op->getResult(0), "abs(" + val(op->getOperand(0)) + ")");
      return true;
    }
    unsupportedOp(op);
    return false;
  }

  // Ops -------------------------------------------------------------------
  bool emitOp(Operation *op) {
    if (op->getNumResults() > 0 && op->use_empty() && isMemoryEffectFree(op))
      return true;

    if (auto c = dyn_cast<LLVM::ConstantOp>(op)) {
      names[c.getResult()] = literal(c.getValue(), c.getType(), op);
      return !failed();
    }
    if (isa<LLVM::UndefOp, LLVM::PoisonOp, LLVM::ZeroOp>(op)) {
      // Only the start of insert chains: each chain writes "{}" itself.
      if (llvm::all_of(op->getUses(), [](OpOperand &u) {
            return isInsertChainContainer(u);
          }))
        return true;
      noteLocation(op);
      def(op, op->getResult(0), "{}");
      return !failed();
    }
    // An insertelement or insertvalue whose only use continues the chain is
    // written by the chain's last insert.
    if (isa<LLVM::InsertElementOp, LLVM::InsertValueOp>(op) &&
        op->getResult(0).hasOneUse() &&
        isInsertChainContainer(*op->getResult(0).getUses().begin()))
      return true;
    if (auto a = dyn_cast<LLVM::AddressOfOp>(op)) {
      if (a.getGlobalName() != "global_smem") {
        auto global = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
            op, a.getGlobalNameAttr());
        auto text = global ? dyn_cast_if_present<StringAttr>(global.getValueOrNull())
                           : StringAttr();
        if (!text) {
          unsupportedOp(op);
          return false;
        }
        strings[a.getResult()] = text.getValue().str();
        return true;
      }
      usesSmem = true;
      names[a.getResult()] = "mtl_smem";
      return true;
    }

    noteLocation(op);
    StringRef opName = op->getName().getStringRef();
    if (opName.consume_front("llvm.intr."))
      return emitLLVMIntrinsic(op, opName);

    Value r = op->getNumResults() ? op->getResult(0) : Value();
    if (isa<LLVM::AddOp>(op))
      def(op, r, wrapping(op, "+"));
    else if (isa<LLVM::SubOp>(op))
      def(op, r, wrapping(op, "-"));
    else if (isa<LLVM::MulOp>(op))
      def(op, r, wrapping(op, "*"));
    else if (isa<LLVM::ShlOp>(op))
      def(op, r, unsignedBinary(op, "<<"));
    else if (isa<LLVM::LShrOp>(op))
      def(op, r, unsignedBinary(op, ">>"));
    else if (isa<LLVM::UDivOp>(op))
      def(op, r, unsignedBinary(op, "/"));
    else if (isa<LLVM::URemOp>(op))
      def(op, r, unsignedBinary(op, "%"));
    else if (isa<LLVM::AShrOp>(op))
      def(op, r, binary(op, ">>"));
    else if (isa<LLVM::SDivOp, LLVM::FDivOp>(op))
      def(op, r, binary(op, "/"));
    else if (isa<LLVM::SRemOp>(op))
      def(op, r, binary(op, "%"));
    else if (isa<LLVM::AndOp>(op))
      def(op, r, binary(op, "&"));
    else if (isa<LLVM::OrOp>(op))
      def(op, r, binary(op, "|"));
    else if (isa<LLVM::XOrOp>(op))
      def(op, r, r.getType().isInteger(1) ? binary(op, "!=") : binary(op, "^"));
    else if (isa<LLVM::FAddOp>(op))
      def(op, r, binary(op, "+"));
    else if (isa<LLVM::FSubOp>(op))
      def(op, r, binary(op, "-"));
    else if (isa<LLVM::FMulOp>(op))
      def(op, r, binary(op, "*"));
    else if (isa<LLVM::FRemOp>(op))
      def(op, r, mathCall(op, "fmod", true));

    else if (isa<LLVM::FNegOp>(op))
      def(op, r, "-" + opnd(op->getOperand(0)));
    else if (auto c = dyn_cast<LLVM::ICmpOp>(op))
      return emitICmp(c);
    else if (auto c = dyn_cast<LLVM::FCmpOp>(op))
      return emitFCmp(c);
    else if (auto s = dyn_cast<LLVM::SelectOp>(op)) {
      std::string t = valAsDeclared(s.getTrueValue(), op);
      std::string f = valAsDeclared(s.getFalseValue(), op);
      if (isa<VectorType>(s.getCondition().getType()))
        def(op, r, "select(" + f + ", " + t + ", " + val(s.getCondition()) + ")");
      else
        def(op, r, opnd(s.getCondition()) + " ? " + t + " : " + f);
    } else if (isa<LLVM::TruncOp, LLVM::ZExtOp, LLVM::SExtOp, LLVM::FPExtOp,
                   LLVM::FPTruncOp, LLVM::FPToSIOp, LLVM::FPToUIOp,
                   LLVM::SIToFPOp, LLVM::UIToFPOp>(op))
      return emitCast(op);
    else if (auto b = dyn_cast<LLVM::BitcastOp>(op)) {
      if (b.getArg().getType() == r.getType()) {
        names[r] = val(b.getArg());
        if (ptrElem.count(b.getArg()))
          ptrElem[r] = ptrElem[b.getArg()];
      } else {
        std::string t = typeName(r.getType(), op);
        def(op, r, "as_type<" + t + ">(" + val(b.getArg()) + ")");
      }
    } else if (auto g = dyn_cast<LLVM::GEPOp>(op)) {
      if (auto it = strings.find(g.getBase()); it != strings.end()) {
        strings[g.getResult()] = it->second;  // the string's first character
        return true;
      }
      return emitGEP(g);
    }
    else if (auto p = dyn_cast<LLVM::PtrToIntOp>(op))
      // Pointers cross layouts through shared memory as 64-bit integers.
      def(op, r, typeName(r.getType(), op) + "(ulong(" +
                     ptrAs(p.getArg(), "uchar", op) + "))");
    else if (auto p = dyn_cast<LLVM::IntToPtrOp>(op)) {
      std::string space = addressSpace(r.getType(), op);
      def(op, r, "(" + space + " uchar*)ulong(" + val(p.getArg()) + ")");
      ptrElem[r] = "uchar";
    }
    else if (auto l = dyn_cast<LLVM::LoadOp>(op)) {
      if (l.getOrdering() != LLVM::AtomicOrdering::not_atomic)
        return emitAtomicLoad(l);
      if (l.getVolatile_()) {
        unsupportedOp(op);
        return false;
      }
      std::string t = typeName(r.getType(), op);
      def(op, r, "*" + ptrAs(l.getAddr(), t, op));
    } else if (auto s = dyn_cast<LLVM::StoreOp>(op)) {
      if (s.getOrdering() != LLVM::AtomicOrdering::not_atomic)
        return emitAtomicStore(s);
      if (s.getVolatile_()) {
        unsupportedOp(op);
        return false;
      }
      std::string t = typeName(s.getValue().getType(), op);
      line("*" + ptrAs(s.getAddr(), t, op) + " = " +
           valAsDeclared(s.getValue(), op) + ";");
    } else if (auto e = dyn_cast<LLVM::ExtractValueOp>(op)) {
      std::string path = memberPath(e.getContainer().getType(), e.getPosition(), op);
      def(op, r, opnd(e.getContainer()) + path);
    } else if (isa<LLVM::InsertValueOp, LLVM::InsertElementOp>(op))
      return emitInsertChain(op);
    else if (auto e = dyn_cast<LLVM::ExtractElementOp>(op))
      def(op, r, opnd(e.getVector()) + "[" + val(e.getPosition()) + "]");
    else if (auto c = dyn_cast<LLVM::CallIntrinsicOp>(op))
      return emitIntrinsicCall(c);
    else if (auto a = dyn_cast<LLVM::AtomicRMWOp>(op))
      return emitAtomicRMW(a);
    else if (auto a = dyn_cast<LLVM::AtomicCmpXchgOp>(op))
      return emitCmpXchg(a);
    else if (auto f = dyn_cast<LLVM::FenceOp>(op)) {
      line(fence(f.getSyncscope().value_or("")));
    }
    else if (isa<LLVM::CallOp>(op)) {
      fail(op, "mtl-triton: calls to functions that were not inlined are "
               "not supported yet",
           true);
      return false;
    } else if (auto i = dyn_cast<scf::IfOp>(op))
      return emitIf(i);
    else if (auto f = dyn_cast<scf::ForOp>(op))
      return emitFor(f);
    else if (auto w = dyn_cast<scf::WhileOp>(op))
      return emitWhile(w);
    else {
      unsupportedOp(op);
      return false;
    }
    return !failed();
  }

  // Debug buffer ----------------------------------------------------------
  // A kernel that prints or asserts takes `device atomic_uint* mtl_debug`
  // last. Words 0 to 15 are the header the launcher writes and reads: [0] the
  // next free word, [1] the capacity in words, [2] records dropped because the
  // buffer was full, [3] set by the first failing assert, which writes [4]
  // its assert id, [5..7] the program id and [8] the thread. Records follow:
  // the format id plus one, the thread, then the values (one word each, two
  // for 64-bit values).
  std::string stringArg(Operation *op, Value v) {
    auto it = strings.find(v);
    if (it == strings.end()) {
      fail(op, "internal error: debug format is not a string constant", false);
      return "";
    }
    std::string text = it->second;
    while (!text.empty() && text.back() == '\0')
      text.pop_back();
    return text;
  }

  bool emitDebugPrint(LLVM::CallIntrinsicOp op, StringRef signs) {
    auto args = op.getArgs();
    std::string format = stringArg(op, args[0]);
    std::string kinds;
    SmallVector<std::string> words;
    for (auto [i, v] : llvm::enumerate(args.drop_front())) {
      Type t = v.getType();
      bool isSigned = i < signs.size() && signs[i] == 's';
      std::string x = val(v);
      if (isa<LLVM::LLVMPointerType>(t)) {
        kinds += 'p';
        std::string bits = "ulong(" + ptrAs(v, "uchar", op) + ")";
        words.push_back("uint(" + bits + ")");
        words.push_back("uint(" + bits + " >> 32)");
      } else if (isa<FloatType>(t)) {
        kinds += 'f';
        words.push_back("as_type<uint>(float(" + x + "))");
      } else if (t.isInteger(64)) {
        kinds += isSigned ? 'I' : 'U';
        words.push_back("uint(as_type<ulong>(" + x + "))");
        words.push_back("uint(as_type<ulong>(" + x + ") >> 32)");
      } else if (auto it = dyn_cast<IntegerType>(t)) {
        kinds += isSigned ? 'i' : 'u';
        unsigned w = it.getWidth();
        if (isSigned)
          words.push_back("as_type<uint>(int(" + x + "))");
        else
          words.push_back(w == 1    ? "uint(" + x + ")"
                          : w == 8  ? "uint(as_type<uchar>(" + x + "))"
                          : w == 16 ? "uint(as_type<ushort>(" + x + "))"
                                    : "as_type<uint>(" + x + ")");
      } else {
        unsupportedOp(op);
        return false;
      }
    }
    if (failed())
      return false;
    size_t id = 0;
    while (id < result.debugFormats.size() &&
           result.debugFormats[id] != std::make_pair(format, kinds))
      ++id;
    if (id == result.debugFormats.size())
      result.debugFormats.emplace_back(format, kinds);
    usesDebug = usesTid = true;
    std::string size = std::to_string(words.size() + 2) + "u";
    std::string at = fresh(nullptr);
    line("uint " + at + " = atomic_fetch_add_explicit(mtl_debug, " + size +
         ", memory_order_relaxed);");
    line("if (" + at + " + " + size + " <= mtl_debug_capacity) {");
    ++indent;
    std::string rec = fresh(nullptr);
    line("device uint* " + rec + " = (device uint*)mtl_debug + " + at + ";");
    line(rec + "[0] = " + std::to_string(id + 1) + "u;");
    line(rec + "[1] = mtl_tid;");
    for (auto [i, w] : llvm::enumerate(words))
      line(rec + "[" + std::to_string(i + 2) + "] = " + w + ";");
    --indent;
    line("} else {");
    line("  atomic_fetch_add_explicit(mtl_debug + 2, 1u, memory_order_relaxed);");
    line("}");
    return true;
  }

  bool emitDebugAssert(LLVM::CallIntrinsicOp op) {
    std::string text = stringArg(op, op.getArgs()[0]);
    SmallVector<StringRef, 4> fields;
    StringRef(text).split(fields, '\x1f');
    if (failed() || fields.size() != 4) {
      fail(op, "internal error: malformed assert message", false);
      return false;
    }
    size_t id = result.debugAsserts.size();
    result.debugAsserts.push_back(
        {fields[0].str(), fields[1].str(), fields[2].str(), fields[3].str()});
    usesDebug = usesTid = usesPid = true;
    // The first failure in the launch records itself; a strong
    // compare-exchange, so a spurious failure cannot lose it.
    std::string e = fresh(nullptr);
    line("uint " + e + " = 0u;");
    line("while (!atomic_compare_exchange_weak_explicit(mtl_debug + 3, &" + e +
         ", 1u, memory_order_relaxed, memory_order_relaxed) && " + e +
         " == 0u) {}");
    line("if (" + e + " == 0u) {");
    line("  device uint* mtl_r = (device uint*)mtl_debug;");
    line("  mtl_r[4] = " + std::to_string(id) +
         "u; mtl_r[5] = mtl_pid.x; mtl_r[6] = mtl_pid.y; mtl_r[7] = mtl_pid.z;"
         " mtl_r[8] = mtl_tid;");
    line("}");
    return true;
  }

  // Atomics ---------------------------------------------------------------
  // Metal's atomics are relaxed only; acquire and release are seq_cst fences
  // after and before the relaxed atomic, at the op's scope.
  std::string fence(StringRef syncscope) {
    return std::string("atomic_thread_fence(mem_flags::mem_device | "
                       "mem_flags::mem_threadgroup, memory_order_seq_cst, ") +
           (syncscope == "workgroup" ? "thread_scope_threadgroup"
                                     : "thread_scope_device") +
           ");";
  }
  static bool fenceBefore(LLVM::AtomicOrdering o) {
    using O = LLVM::AtomicOrdering;
    return o == O::release || o == O::acq_rel || o == O::seq_cst;
  }
  static bool fenceAfter(LLVM::AtomicOrdering o) {
    using O = LLVM::AtomicOrdering;
    return o == O::acquire || o == O::acq_rel || o == O::seq_cst;
  }
  // Writes `expr` (an atomic) between the fences its ordering needs, as the
  // definition of `r` when `r` is used.
  bool emitAtomic(Operation *op, Value r, const std::string &expr,
                  LLVM::AtomicOrdering ordering, StringRef syncscope,
                  std::string type = "") {
    if (failed())
      return false;
    if (fenceBefore(ordering))
      line(fence(syncscope));
    if (r && !r.use_empty())
      def(op, r, expr, type);
    else
      line(expr + ";");
    if (fenceAfter(ordering))
      line(fence(syncscope));
    return !failed();
  }
  bool atomicError(Operation *op, const Twine &what) {
    fail(op, "mtl-triton: " + what, true);
    return false;
  }
  std::string relaxed(const std::string &fn, const std::string &ptr,
                      const std::string &arg) {
    return fn + "(" + ptr + (arg.empty() ? "" : ", " + arg) +
           ", memory_order_relaxed)";
  }

  bool emitAtomicRMW(LLVM::AtomicRMWOp op) {
    using B = LLVM::AtomicBinOp;
    Value ptr = op.getPtr(), v = op.getVal(), r = op.getResult();
    Type t = v.getType();
    std::string space = addressSpace(ptr.getType(), op);
    bool shared = space == "threadgroup";
    unsigned bits = t.getIntOrFloatBitWidth();
    B kind = op.getBinOp();
    std::string ty = typeName(t, op), x = val(v), expr;
    static const llvm::DenseMap<unsigned, const char *> fetchNames = {
        {unsigned(B::add), "add"}, {unsigned(B::sub), "sub"},
        {unsigned(B::_and), "and"}, {unsigned(B::_or), "or"},
        {unsigned(B::_xor), "xor"}, {unsigned(B::max), "max"},
        {unsigned(B::min), "min"},  {unsigned(B::umax), "max"},
        {unsigned(B::umin), "min"}, {unsigned(B::fadd), "add"},
        {unsigned(B::fsub), "sub"}, {unsigned(B::xchg), "xchg"}};
    auto nameIt = fetchNames.find(unsigned(kind));
    std::string fn = nameIt == fetchNames.end() ? "" : nameIt->second;
    bool isUnsigned = kind == B::umax || kind == B::umin;
    std::string opName = "atomic " + (fn.empty() ? std::string("op") : fn);

    if (bits == 32 && t.isInteger() && !fn.empty() && kind != B::fadd &&
        kind != B::fsub) {
      std::string at = isUnsigned ? "atomic_uint" : "atomic_int";
      std::string arg = isUnsigned ? "uint(" + x + ")" : x;
      std::string call =
          kind == B::xchg
              ? relaxed("atomic_exchange_explicit", ptrAs(ptr, at, op), arg)
              : relaxed("atomic_fetch_" + fn + "_explicit", ptrAs(ptr, at, op),
                        arg);
      expr = isUnsigned ? "int(" + call + ")" : call;
    } else if (t.isF32() && (kind == B::fadd || kind == B::xchg)) {
      if (kind == B::fadd && !shared)
        expr = relaxed("atomic_fetch_add_explicit",
                       ptrAs(ptr, "atomic_float", op), x);
      else if (kind == B::fadd) {
        usesAtomicHelpers = true;
        expr = "mtl_rmw32<mtl_op_add<float>>(" + ptrAs(ptr, "float", op) +
               ", " + x + ")";
      } else
        expr = "as_type<float>(" +
               relaxed("atomic_exchange_explicit",
                       ptrAs(ptr, "atomic_uint", op),
                       "as_type<uint>(" + x + ")") +
               ")";
    } else if (bits == 16 && !fn.empty() && kind != B::fsub) {
      // half, bfloat, short; unsigned max and min compare as ushort.
      std::string et = isUnsigned ? "ushort" : ty;
      bool floatOp = kind == B::fadd || kind == B::xchg;
      bool intOp = t.isInteger() && kind != B::fadd;
      if (!floatOp && !intOp)
        return atomicError(op, opName + " on " + ty + " is not supported");
      std::string opStruct =
          "mtl_op_" + (kind == B::xchg ? std::string("xchg") : fn) + "<" + et +
          ">";
      std::string arg = isUnsigned ? "as_type<ushort>(" + x + ")" : x;
      std::string call = "mtl_rmw16<" + opStruct + ">(" +
                         ptrAs(ptr, et, op) + ", " + arg + ")";
      usesAtomicHelpers = true;
      expr = isUnsigned ? "as_type<" + ty + ">(" + call + ")" : call;
    } else if (bits == 64 && t.isInteger()) {
      if (!r.use_empty())
        return atomicError(op, "a 64-bit atomic whose result is used is not "
                               "supported (Metal's 64-bit atomics do not "
                               "return the old value)");
      if (kind == B::add || kind == B::_and || kind == B::_or ||
          kind == B::_xor) {
        usesAtomicHelpers = true;
        expr = "mtl_" + fn + "64(" + ptrAs(ptr, "long", op) + ", " + x + ")";
      } else if (isUnsigned) {
        if (shared)
          return atomicError(op, "64-bit atomic max and min on shared memory "
                                 "are not supported");
        if (!measuredFamily(family))
          return atomicError(op, "64-bit atomic max and min are not supported "
                                 "on " + family + " yet (measured on apple9 "
                                 "only)");
        expr = relaxed("atomic_" + fn + "_explicit",
                       ptrAs(ptr, "atomic_ulong", op), "ulong(" + x + ")");
      } else if (kind == B::max || kind == B::min)
        return atomicError(op, "signed 64-bit atomic max and min are not "
                               "supported (Metal has no signed 64-bit atomics)");
      else
        return atomicError(op, "64-bit atomic_xchg is not supported (Metal "
                               "has no 64-bit exchange)");
      return emitAtomic(op, Value(), expr, op.getOrdering(),
                        op.getSyncscope().value_or(""));
    } else {
      return atomicError(op, opName + " on " + ty + " is not supported");
    }
    return emitAtomic(op, r, expr, op.getOrdering(),
                      op.getSyncscope().value_or(""), ty);
  }

  bool emitCmpXchg(LLVM::AtomicCmpXchgOp op) {
    Value ptr = op.getPtr(), r = op.getResult();
    Type t = op.getVal().getType();
    unsigned bits = t.getIntOrFloatBitWidth();
    std::string ty = typeName(t, op), expr;
    if (bits == 32 && t.isInteger()) {
      usesAtomicHelpers = true;
      expr = "mtl_cas(" + ptrAs(ptr, "atomic_int", op) + ", " +
             val(op.getCmp()) + ", " + val(op.getVal()) + ")";
    } else if (bits == 16 && t.isInteger()) {
      usesAtomicHelpers = true;
      expr = "mtl_cas16(" + ptrAs(ptr, "short", op) + ", " + val(op.getCmp()) +
             ", " + val(op.getVal()) + ")";
    } else {
      return atomicError(op, "atomic_cas on " + ty + " is not supported");
    }
    if (fenceBefore(op.getSuccessOrdering()))
      line(fence(op.getSyncscope().value_or("")));
    std::string old = fresh(op);
    line(ty + " " + old + " = " + expr + ";");
    if (!r.use_empty())
      def(op, r, "{" + old + ", " + old + " == " + opnd(op.getCmp()) + "}");
    if (fenceAfter(op.getSuccessOrdering()))
      line(fence(op.getSyncscope().value_or("")));
    return !failed();
  }

  bool emitAtomicLoad(LLVM::LoadOp op) {
    Value ptr = op.getAddr(), r = op.getResult();
    Type t = r.getType();
    std::string ty = typeName(t, op), expr;
    unsigned bits = t.isIntOrFloat() ? t.getIntOrFloatBitWidth() : 0;
    if (bits == 32) {
      std::string load = relaxed("atomic_load_explicit",
                                 ptrAs(ptr, "atomic_int", op), "");
      expr = t.isInteger() ? load : "as_type<" + ty + ">(" + load + ")";
    } else if (bits == 16 || bits == 8) {
      usesAtomicHelpers = true;
      expr = "mtl_load" + std::to_string(bits) + "(" + ptrAs(ptr, ty, op) + ")";
    } else {
      return atomicError(op, "atomic loads of " + ty + " are not supported "
                             "(Metal's atomics are 32-bit)");
    }
    return emitAtomic(op, r, expr, op.getOrdering(),
                      op.getSyncscope().value_or(""), ty);
  }

  bool emitAtomicStore(LLVM::StoreOp op) {
    Value ptr = op.getAddr(), v = op.getValue();
    Type t = v.getType();
    std::string ty = typeName(t, op), expr;
    unsigned bits = t.isIntOrFloat() ? t.getIntOrFloatBitWidth() : 0;
    if (bits == 32) {
      std::string x = t.isInteger() ? val(v) : "as_type<int>(" + val(v) + ")";
      expr = relaxed("atomic_store_explicit", ptrAs(ptr, "atomic_int", op), x);
    } else if (bits == 16 || bits == 8) {
      usesAtomicHelpers = true;
      expr = "mtl_rmw" + std::to_string(bits) + "<mtl_op_xchg<" + ty + ">>(" +
             ptrAs(ptr, ty, op) + ", " + val(v) + ")";
    } else {
      return atomicError(op, "atomic stores of " + ty + " are not supported "
                             "(Metal's atomics are 32-bit)");
    }
    return emitAtomic(op, Value(), expr, op.getOrdering(),
                      op.getSyncscope().value_or(""));
  }

  // Insert chains --------------------------------------------------------
  // A chain of insertelement (or insertvalue) ops, each the only use of the
  // one before, builds one vector or struct. It is written as one variable
  // updated in place, not one copy per insert: besides being shorter, a
  // chain of array copies stored to threadgroup memory made Metal's
  // compiler service crash (measured on macOS 26, AGXMetalG16X).
  static bool isInsertChainContainer(OpOperand &use) {
    Operation *user = use.getOwner();
    if (auto e = dyn_cast<LLVM::InsertElementOp>(user))
      return use.get() == e.getVector() && e.getVector() != e.getValue();
    if (auto v = dyn_cast<LLVM::InsertValueOp>(user))
      return use.get() == v.getContainer() && v.getContainer() != v.getValue();
    return false;
  }
  static Value insertContainer(Operation *op) {
    if (auto e = dyn_cast<LLVM::InsertElementOp>(op))
      return e.getVector();
    return cast<LLVM::InsertValueOp>(op).getContainer();
  }
  static bool isUndefLike(Value v) {
    Operation *def = v.getDefiningOp();
    return def && isa<LLVM::UndefOp, LLVM::PoisonOp, LLVM::ZeroOp>(def);
  }

  bool emitInsertChain(Operation *last) {
    SmallVector<Operation *> chain{last};
    Value base = insertContainer(last);
    while (Operation *prev = base.getDefiningOp()) {
      if (!isa<LLVM::InsertElementOp, LLVM::InsertValueOp>(prev) ||
          !base.hasOneUse())
        break;
      chain.push_back(prev);
      base = insertContainer(prev);
    }
    std::reverse(chain.begin(), chain.end());
    Value r = last->getResult(0);
    Type t = r.getType();

    // A whole vector or array from constant positions: one initializer.
    auto vt = dyn_cast<VectorType>(t);
    if (vt && isUndefLike(base) && vt.getRank() == 1) {
      int64_t n = vt.getNumElements();
      SmallVector<std::string> elems(n);
      bool constant = true;
      for (Operation *op : chain) {
        auto e = cast<LLVM::InsertElementOp>(op);
        APInt pos;
        if (!matchPattern(e.getPosition(), m_ConstantInt(&pos)) ||
            pos.getZExtValue() >= uint64_t(n)) {
          constant = false;
          break;
        }
        elems[pos.getZExtValue()] = valAsDeclared(e.getValue(), op);
      }
      if (constant) {
        std::string zero = typeName(vt.getElementType(), last) + "(0)";
        std::string init;
        for (int64_t i = 0; i < n; ++i)
          init += (i ? ", " : "") + (elems[i].empty() ? zero : elems[i]);
        std::string type = typeName(t, last);
        // vector<1xT> is array<T, 1>, as are vectors of more than 4.
        bool mslVector = n >= 2 && n <= 4;
        def(last, r, mslVector ? type + "(" + init + ")" : "{" + init + "}");
        return !failed();
      }
    }

    def(last, r, isUndefLike(base) ? "{}" : val(base));
    for (Operation *op : chain) {
      if (auto e = dyn_cast<LLVM::InsertElementOp>(op))
        line(names[r] + "[" + val(e.getPosition()) + "] = " +
             valAsDeclared(e.getValue(), op) + ";");
      else {
        auto v = cast<LLVM::InsertValueOp>(op);
        line(names[r] + memberPath(v.getContainer().getType(), v.getPosition(), op) +
             " = " + valAsDeclared(v.getValue(), op) + ";");
      }
    }
    return !failed();
  }

  std::string memberPath(Type t, ArrayRef<int64_t> position, Operation *op) {
    std::string path;
    for (int64_t i : position) {
      if (auto st = dyn_cast<LLVM::LLVMStructType>(t)) {
        path += ".f" + std::to_string(i);
        t = st.getBody()[i];
      } else if (auto a = dyn_cast<LLVM::LLVMArrayType>(t)) {
        path += "[" + std::to_string(i) + "]";
        t = a.getElementType();
      } else {
        unsupportedOp(op);
      }
    }
    return path;
  }

  bool emitGEP(LLVM::GEPOp op) {
    auto indices = op.getIndices();
    if (indices.size() != 1) {
      unsupportedOp(op);
      return false;
    }
    std::string idx;
    auto first = *indices.begin();
    if (auto v = llvm::dyn_cast_if_present<Value>(first))
      idx = opnd(v);
    else
      idx = std::to_string(cast<IntegerAttr>(first).getInt());
    Type elemTy = op.getElemType();
    std::string elem =
        elemTy.isInteger(8) ? "uchar" : typeName(elemTy, op.getOperation());
    std::string space = addressSpace(op.getType(), op);
    std::string base = ptrAs(op.getBase(), elem, op);
    if (StringRef(base).starts_with("("))
      base = "(" + base + ")";
    def(op, op.getResult(), base + " + " + idx, space + " " + elem + "*");
    ptrElem[op.getResult()] = elem;
    return !failed();
  }

  // Structured control flow -----------------------------------------------
  // Emits a block's ops; its terminator assigns `targets` (scf.yield) or, for
  // scf.condition, assigns them and breaks when the condition is false.
  bool emitBlock(Block &block, ArrayRef<std::string> targets) {
    for (Operation &op : block.without_terminator())
      if (!emitOp(&op))
        return false;
    Operation *term = block.getTerminator();
    OperandRange values = term->getOperands();
    Value cond;
    if (auto c = dyn_cast<scf::ConditionOp>(term)) {
      cond = c.getCondition();
      values = c.getArgs();
    } else if (!isa<scf::YieldOp>(term)) {
      unsupportedOp(term);
      return false;
    }
    assign(term, targets, values);
    if (cond)
      line("if (!" + opnd(cond) + ") break;");
    return !failed();
  }

  void assign(Operation *op, ArrayRef<std::string> targets,
              OperandRange values) {
    SmallVector<std::string> exprs;
    bool viaTemps = false;
    for (auto [i, v] : llvm::enumerate(values)) {
      exprs.push_back(valAsDeclared(v, op));
      viaTemps |= targets.size() > 1 && isa<BlockArgument>(v) &&
                  exprs.back() != targets[i];
    }
    if (viaTemps) {
      SmallVector<std::string> temps;
      for (auto [i, v] : llvm::enumerate(values)) {
        temps.push_back(fresh(nullptr));
        line(typeName(v.getType(), op) + " " + temps.back() + " = " +
             exprs[i] + ";");
      }
      exprs = temps;
    }
    for (auto [t, e] : llvm::zip(targets, exprs))
      if (t != e)
        line(t + " = " + e + ";");
  }

  bool emitIf(scf::IfOp op) {
    SmallVector<std::string> results;
    for (Value r : op.getResults()) {
      results.push_back(declare(op, r.getType()));
      names[r] = results.back();
    }
    line("if (" + val(op.getCondition()) + ") {");
    ++indent;
    if (!emitBlock(*op.thenBlock(), results))
      return false;
    --indent;
    Block *elseBlock = op.elseBlock();
    if (elseBlock && !(elseBlock->getOperations().size() == 1 &&
                       results.empty())) {
      line("} else {");
      ++indent;
      if (!emitBlock(*elseBlock, results))
        return false;
      --indent;
    }
    line("}");
    return true;
  }

  bool emitFor(scf::ForOp op) {
    SmallVector<std::string> iters;
    for (auto [init, arg, res] :
         llvm::zip(op.getInitArgs(), op.getRegionIterArgs(), op.getResults())) {
      std::string name = fresh(op);
      line(typeName(arg.getType(), op) + " " + name + " = " +
           valAsDeclared(init, op) + ";");
      iters.push_back(name);
      names[arg] = name;
      names[res] = name;
    }
    Value iv = op.getInductionVar();
    std::string ivName = fresh(op), ty = typeName(iv.getType(), op);
    names[iv] = ivName;
    std::string lb = val(op.getLowerBound()), ub = val(op.getUpperBound()),
                step = val(op.getStep());
    if (iv.getType().isInteger(64)) {
      // Metal's compiler service crashes on some loops whose 64-bit counter
      // has runtime bounds and feeds a loop-carried value, such as a sum of
      // the counter (measured on macOS 26, AGXMetalG16X); loops counted in 32
      // bits compile. So a 64-bit loop runs in chunks of at most 2^31 steps.
      std::string lt = op.getUnsignedCmp() ? "ulong(" + lb + ") < ulong(" + ub + ")"
                                           : lb + " < " + ub;
      std::string d = "(ulong(" + ub + ") - ulong(" + lb + "))";
      std::string trip = ivName + "_trip", done = ivName + "_done",
                  n = ivName + "_n", j = ivName + "_j";
      line("ulong " + trip + " = " + lt + " ? " + d + " / ulong(" + step +
           ") + ulong(" + d + " % ulong(" + step + ") != 0) : 0ul;");
      line("for (ulong " + done + " = 0; " + done + " < " + trip + ";) {");
      ++indent;
      line("uint " + n + " = uint(min(" + trip + " - " + done +
           ", 0x80000000ul));");
      line("for (uint " + j + " = 0; " + j + " < " + n + "; ++" + j + ") {");
      ++indent;
      line(ty + " " + ivName + " = " + ty + "(ulong(" + lb + ") + (" + done +
           " + " + j + ") * ulong(" + step + "));");
      if (!emitBlock(*op.getBody(), iters))
        return false;
      --indent;
      line("}");
      line(done + " += " + n + ";");
      --indent;
      line("}");
      return true;
    }
    if (op.getUnsignedCmp()) {
      std::string u = unsignedName(iv.getType(), op);
      line("for (" + ty + " " + ivName + " = " + lb + "; " + u + "(" + ivName +
           ") < " + u + "(" + ub + "); " + ivName + " += " + step + ") {");
    } else {
      line("for (" + ty + " " + ivName + " = " + lb + "; " + ivName + " < " +
           ub + "; " + ivName + " += " + step + ") {");
    }
    ++indent;
    if (!emitBlock(*op.getBody(), iters))
      return false;
    --indent;
    line("}");
    return true;
  }

  bool emitWhile(scf::WhileOp op) {
    SmallVector<std::string> state, results;
    for (auto [init, arg] : llvm::zip(op.getInits(), op.getBeforeArguments())) {
      std::string name = fresh(op);
      line(typeName(arg.getType(), op) + " " + name + " = " +
           valAsDeclared(init, op) + ";");
      state.push_back(name);
      names[arg] = name;
    }
    for (auto [res, arg] : llvm::zip(op.getResults(), op.getAfterArguments())) {
      results.push_back(declare(op, res.getType()));
      names[res] = results.back();
      names[arg] = results.back();
    }
    line("while (true) {");
    ++indent;
    if (!emitBlock(op.getBefore().front(), results))
      return false;
    if (!emitBlock(op.getAfter().front(), state))
      return false;
    --indent;
    line("}");
    return true;
  }

  // Branches --------------------------------------------------------------
  // Control flow inside loops and ifs is structured (scf). The kernel body
  // itself can be a graph of blocks: Triton's frontend writes an `if` that
  // contains a `return` as branches, and Triton's shared lowering patterns
  // build if-thens from branches (asserts, shared-memory atomics). Neither
  // makes a loop, so the graph is acyclic, and it is written as nested
  // if/else. At a conditional branch the join is the first block, in reverse
  // post-order, that both successors reach, and each arm is written up to
  // it. When they reach none in common, one arm only returns: it is written
  // inside an `if`, and the other continues after it. Block arguments are
  // variables declared at the top of the kernel, assigned on each branch into
  // their block. A block reached twice means the graph is not of this kind:
  // an internal error, never wrong code.
  llvm::DenseMap<Block *, unsigned> blockOrder; // reverse post-order
  llvm::DenseMap<Block *, SmallVector<std::string>> blockArgs;
  llvm::SmallPtrSet<Block *, 8> emitted;
  int armDepth = 0;

  void postOrder(Block *b, llvm::SmallPtrSetImpl<Block *> &seen,
                 SmallVectorImpl<Block *> &out) {
    if (!seen.insert(b).second)
      return;
    for (Block *s : b->getSuccessors())
      postOrder(s, seen, out);
    out.push_back(b);
  }
  llvm::SmallPtrSet<Block *, 16> reachable(Block *from) {
    llvm::SmallPtrSet<Block *, 16> seen;
    SmallVector<Block *> stack{from};
    while (!stack.empty()) {
      Block *b = stack.pop_back_val();
      if (seen.insert(b).second)
        for (Block *s : b->getSuccessors())
          stack.push_back(s);
    }
    return seen;
  }
  // The first block, in reverse post-order, that both `a` and `b` reach.
  Block *firstCommon(Block *a, Block *b) {
    auto fromB = reachable(b);
    Block *best = nullptr;
    for (Block *x : reachable(a))
      if (fromB.contains(x) &&
          (!best || blockOrder.lookup(x) < blockOrder.lookup(best)))
        best = x;
    return best;
  }

  // Declares the variables that hold the kernel body's block arguments.
  void declareBlockArgs(LLVM::LLVMFuncOp fn) {
    SmallVector<Block *> post;
    llvm::SmallPtrSet<Block *, 16> seen;
    postOrder(&fn.getBody().front(), seen, post);
    for (auto [i, b] : llvm::enumerate(llvm::reverse(post)))
      blockOrder[b] = i;
    for (Block &b : fn.getBody()) {
      if (&b == &fn.getBody().front())
        continue;
      for (BlockArgument a : b.getArguments()) {
        std::string name = "v_" + std::to_string(nextId++);
        line(typeName(a.getType(), fn) + " " + name + ";");
        names[a] = name;
        if (isa<LLVM::LLVMPointerType>(a.getType()))
          ptrElem[a] = "uchar";
        blockArgs[&b].push_back(name);
      }
    }
  }

  // One arm of an `if`: the branch's assignments into `dest`, then `dest` and
  // its successors up to `join`.
  bool emitArm(Operation *term, Block *dest, OperandRange values, Block *join) {
    ++indent;
    ++armDepth;
    if (!values.empty())
      assign(term, blockArgs[dest], values);
    bool ok = dest == join || emitBlocks(dest, join);
    --indent;
    --armDepth;
    return ok && !failed();
  }

  // Writes `block` and its successors up to `join` (the kernel's end when
  // null).
  bool emitBlocks(Block *block, Block *join) {
    auto unstructured = [&](Operation *op) {
      // Branches that are not an if-then can come from lowering a feature
      // that is not supported yet: name it if there is one.
      Operation *gap = nullptr;
      auto fn = dyn_cast<LLVM::LLVMFuncOp>(op);
      if (!fn)
        fn = op->getParentOfType<LLVM::LLVMFuncOp>();
      fn.walk([&](Operation *o) {
        auto c = dyn_cast<LLVM::CallIntrinsicOp>(o);
        if (c && c.getIntrin().starts_with("llvm.mtl.unsupported.")) {
          gap = o;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (auto c = dyn_cast_if_present<LLVM::CallIntrinsicOp>(gap))
        emitIntrinsicCall(c);
      else
        fail(op, "internal error: kernel has unstructured control flow", false);
      return false;
    };
    while (true) {
      if (!emitted.insert(block).second)
        return unstructured(block->getParentOp());
      for (Operation &op : block->without_terminator())
        if (!emitOp(&op))
          return false;
      Operation *term = block->getTerminator();
      noteLocation(term);
      if (isa<LLVM::ReturnOp>(term)) {
        if (armDepth > 0)
          line("return;");
        return true;
      }
      if (auto br = dyn_cast<LLVM::BrOp>(term)) {
        Block *next = br.getDest();
        if (br.getNumOperands() != 0)
          assign(term, blockArgs[next], br.getDestOperands());
        if (next == join)
          return true;
        block = next;
        continue;
      }
      auto cbr = dyn_cast<LLVM::CondBrOp>(term);
      if (!cbr)
        return (unsupportedOp(term), false);
      Block *t = cbr.getTrueDest(), *f = cbr.getFalseDest();
      OperandRange tv = cbr.getTrueDestOperands(),
                   fv = cbr.getFalseDestOperands();
      std::string cond = opnd(cbr.getCondition());
      // Both arms may be the same block with different values: an if/else of
      // assignments.
      Block *mid = t == f ? t : firstCommon(t, f);
      if (!mid) {
        // One arm never reaches the other: the one that cannot reach `join`
        // returns on every path, so it goes in the `if`.
        bool tReturns = !join || !reachable(t).contains(join);
        bool fReturns = !join || !reachable(f).contains(join);
        if (!tReturns && !fReturns)
          return unstructured(term);
        bool inner = tReturns && (!fReturns || reachable(t).size() <=
                                                   reachable(f).size());
        line("if (" + (inner ? cond : "!" + cond) + ") {");
        if (!(inner ? emitArm(term, t, tv, join) : emitArm(term, f, fv, join)))
          return false;
        line("}");
        Block *rest = inner ? f : t;
        OperandRange restValues = inner ? fv : tv;
        if (!restValues.empty())
          assign(term, blockArgs[rest], restValues);
        if (rest == join)
          return true;
        block = rest;
        continue;
      }
      bool tEmpty = t == mid && tv.empty(), fEmpty = f == mid && fv.empty();
      if (tEmpty) {
        line("if (!" + cond + ") {");
        if (!emitArm(term, f, fv, mid))
          return false;
      } else {
        line("if (" + cond + ") {");
        if (!emitArm(term, t, tv, mid))
          return false;
        if (!fEmpty) {
          line("} else {");
          if (!emitArm(term, f, fv, mid))
            return false;
        }
      }
      line("}");
      if (mid == join)
        return true;
      block = mid;
    }
  }

  // Kernel ----------------------------------------------------------------
  std::string argName(BlockArgument arg, llvm::StringSet<> &used) {
    std::string name;
    if (auto hint = nameHint(arg.getLoc()))
      name = sanitize(*hint);
    else
      name = "arg" + std::to_string(arg.getArgNumber());
    while (used.contains(name))
      name += "_";
    used.insert(name);
    return name;
  }

  bool emitKernel(LLVM::LLVMFuncOp fn, std::string &params) {
    Block &entry = fn.getBody().front();
    unsigned numArgs = entry.getNumArguments();
    // Triton's function conversion appends two pointers (global scratch and
    // profile scratch); they are omitted unless the kernel uses them.
    unsigned numParams = numArgs >= 2 ? numArgs - 2 : numArgs;
    for (unsigned i = numParams; i < numArgs; ++i)
      if (!entry.getArgument(i).use_empty()) {
        fail(fn, "mtl-triton: kernels that need global scratch memory are not "
                 "supported yet",
             true);
        return false;
      }
    llvm::StringSet<> used;
    unsigned buffer = 0;
    for (unsigned i = 0; i < numParams; ++i) {
      BlockArgument arg = entry.getArgument(i);
      std::string name = argName(arg, used);
      std::string decl;
      if (isa<LLVM::LLVMPointerType>(arg.getType())) {
        std::string elem = "uchar";
        if (auto t = fn.getArgAttrOfType<TypeAttr>(i, "tt.pointee_type"))
          elem = t.getValue().isInteger(8) ? "char" : typeName(t.getValue(), fn);
        decl = addressSpace(arg.getType(), fn) + " " + elem + "* " + name;
        ptrElem[arg] = elem;
      } else {
        decl = "constant " + typeName(arg.getType(), fn) + "& " + name;
      }
      if (failed())
        return false;
      params += (params.empty() ? "" : ",\n") + ("    " + decl) +
                " [[buffer(" + std::to_string(buffer++) + ")]]";
      names[arg] = name;
    }
    if (buffer > kMaxBuffers) {
      fail(fn, "mtl-triton: the kernel has " + Twine(buffer) +
                   " runtime arguments; Metal allows at most " +
                   Twine(kMaxBuffers),
           true);
      return false;
    }
    declareBlockArgs(fn);
    if (!emitBlocks(&entry, nullptr))
      return false;
    if (usesDebug) {
      if (buffer + 1 > kMaxBuffers) {
        fail(fn, "mtl-triton: the kernel has " + Twine(buffer) +
                     " runtime arguments, and printing or asserting needs one "
                     "more; Metal allows at most " + Twine(kMaxBuffers),
             true);
        return false;
      }
      params += (params.empty() ? "" : ",\n") + ("    device atomic_uint* mtl_debug [[buffer(" +
                std::to_string(buffer) + ")]]");
      result.debugBuffer = true;
    }
    auto builtin = [&](bool used, const char *decl) {
      if (used)
        params += (params.empty() ? "" : ",\n") + std::string("    ") + decl;
    };
    builtin(usesPid, "uint3 mtl_pid [[threadgroup_position_in_grid]]");
    builtin(usesNpid, "uint3 mtl_npid [[threadgroups_per_grid]]");
    builtin(usesTid, "uint mtl_tid [[thread_index_in_threadgroup]]");
    builtin(usesSgid, "uint mtl_sgid [[simdgroup_index_in_threadgroup]]");
    builtin(usesLane, "uint mtl_lane [[thread_index_in_simdgroup]]");
    return true;
  }
};

PrintedKernel Printer::run() {
  SmallVector<LLVM::LLVMFuncOp> kernels;
  mod.walk([&](LLVM::LLVMFuncOp fn) {
    if (!fn.isExternal())
      kernels.push_back(fn);
  });
  if (kernels.size() != 1) {
    fail(nullptr,
         "mtl-triton: calls to functions that were not inlined are not "
         "supported yet",
         true);
    return result;
  }
  LLVM::LLVMFuncOp fn = kernels.front();
  // The MSL function name; a name MSL reserves (Triton tests often call their
  // kernel `kernel`) gets a trailing underscore. The driver looks the kernel
  // up by this name.
  result.name = sanitize(fn.getName());
  if (auto shared = mod->getAttrOfType<IntegerAttr>("ttg.shared"))
    result.sharedBytes = shared.getInt();
  if (auto target = mod->getAttrOfType<StringAttr>("ttg.target"))
    family = target.getValue().rsplit(':').second.str();

  std::string params;
  if (!emitKernel(fn, params))
    return result;

  std::string out;
  out += "// Generated by mtl-triton from the Triton kernel '" + result.name +
         "'.\n";
  out += "#include <metal_stdlib>\nusing namespace metal;\n";
  if (usesAtomicHelpers)
    out += kAtomicPrelude;
  // The math prelude's float-float arithmetic must not be contracted.
  if (usesMathPrelude)
    out += std::string("#pragma METAL fp contract(off)\n") + kMathPrelude;
  out += fpFusion ? "#pragma METAL fp contract(fast)\n\n"
                  : "#pragma METAL fp contract(off)\n\n";
  for (auto &[name, body] : mmaHelpers)
    out += body;
  if (!mmaHelpers.empty())
    out += "\n";
  out += structDefs;
  out += "kernel void " + result.name + "(\n" + params + ") {\n";
  if (usesDebug)
    out += "  uint mtl_debug_capacity = ((device uint*)mtl_debug)[1];\n";
  if (usesSmem) {
    int64_t words = std::max<int64_t>(1, (result.sharedBytes + 15) / 16);
    out += "  threadgroup float4 mtl_smem_storage[" + std::to_string(words) +
           "];  // " + std::to_string(result.sharedBytes) +
           " bytes of shared memory\n";
    out += "  threadgroup uchar* mtl_smem = (threadgroup uchar*)"
           "mtl_smem_storage;\n";
  }
  out += body;
  out += "}\n";
  result.msl = std::move(out);
  result.ok = true;
  return result;
}

} // namespace

PrintedKernel printMSL(ModuleOp mod, bool fpFusion) {
  return Printer(mod, fpFusion).run();
}

std::string describeLocation(Location loc) {
  auto fl = fileLine(loc);
  return fl ? fl->first + ":" + std::to_string(fl->second) : "";
}

} // namespace mtl
