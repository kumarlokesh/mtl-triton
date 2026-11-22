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
  std::string body;
  int indent = 1;
  unsigned nextId = 0;
  std::optional<std::pair<std::string, unsigned>> lastLine;
  bool usesPid = false, usesNpid = false, usesTid = false, usesSgid = false,
       usesLane = false, usesSmem = false;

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
    if (isa<LLVM::AtomicRMWOp, LLVM::AtomicCmpXchgOp, LLVM::FenceOp>(op))
      return fail(op, "atomic operations are not supported yet", true);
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
    if (t.isBF16())
      return "bfloat";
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
        unsupportedOp(op);
        return false;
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
    } else if (auto g = dyn_cast<LLVM::GEPOp>(op))
      return emitGEP(g);
    else if (auto l = dyn_cast<LLVM::LoadOp>(op)) {
      if (l.getVolatile_() || l.getOrdering() != LLVM::AtomicOrdering::not_atomic) {
        fail(op, "mtl-triton: atomic and volatile loads are not supported yet",
             true);
        return false;
      }
      std::string t = typeName(r.getType(), op);
      def(op, r, "*" + ptrAs(l.getAddr(), t, op));
    } else if (auto s = dyn_cast<LLVM::StoreOp>(op)) {
      if (s.getVolatile_() || s.getOrdering() != LLVM::AtomicOrdering::not_atomic) {
        fail(op, "mtl-triton: atomic and volatile stores are not supported yet",
             true);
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
  // Control flow is structured (scf) except for what Triton's shared
  // lowering patterns build with branches: an if-then whose block falls
  // through to the join block, as for asserts and shared-memory atomics.
  // That shape is written as an `if`; any other is an internal error.
  //
  // Writes `block` and its successors up to `join` (the kernel's return when
  // null).
  bool emitBlocks(Block *block, Block *join) {
    auto unstructured = [&](Operation *op) {
      // Branches that are not an if-then come from lowering a feature that
      // is not supported yet (atomics, polling): name it if there is one.
      Operation *gap = nullptr;
      op->getParentOfType<LLVM::LLVMFuncOp>().walk([&](Operation *o) {
        auto c = dyn_cast<LLVM::CallIntrinsicOp>(o);
        if (isa<LLVM::AtomicRMWOp, LLVM::AtomicCmpXchgOp>(o) ||
            (c && c.getIntrin().starts_with("llvm.mtl.unsupported."))) {
          gap = o;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (auto c = dyn_cast_if_present<LLVM::CallIntrinsicOp>(gap))
        emitIntrinsicCall(c);
      else if (gap)
        unsupportedOp(gap);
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
        if (join)
          return unstructured(term);
        return true;
      }
      if (auto br = dyn_cast<LLVM::BrOp>(term)) {
        Block *next = br.getDest();
        if (br.getNumOperands() != 0)
          return unstructured(term);
        if (next == join)
          return true;
        if (next->getSinglePredecessor() != block)
          return unstructured(term);
        block = next;
        continue;
      }
      auto cbr = dyn_cast<LLVM::CondBrOp>(term);
      if (!cbr || cbr.getNumOperands() != 1)
        return cbr ? unstructured(term) : (unsupportedOp(term), false);
      Block *then = cbr.getTrueDest(), *rest = cbr.getFalseDest();
      std::string cond = opnd(cbr.getCondition());
      if (then->getSinglePredecessor() != block) {
        std::swap(then, rest);
        cond = "!" + cond;
      }
      if (then == rest || then->getSinglePredecessor() != block ||
          rest == join || std::distance(rest->pred_begin(), rest->pred_end()) != 2)
        return unstructured(term);
      line("if (" + cond + ") {");
      ++indent;
      if (!emitBlocks(then, rest))
        return false;
      --indent;
      line("}");
      block = rest;
    }
  }
  llvm::SmallPtrSet<Block *, 8> emitted;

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
    if (!emitBlocks(&entry, nullptr))
      return false;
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

  std::string params;
  if (!emitKernel(fn, params))
    return result;

  std::string out;
  out += "// Generated by mtl-triton from the Triton kernel '" + result.name +
         "'.\n";
  out += "#include <metal_stdlib>\nusing namespace metal;\n";
  out += fpFusion ? "#pragma METAL fp contract(fast)\n\n"
                  : "#pragma METAL fp contract(off)\n\n";
  out += structDefs;
  out += "kernel void " + result.name + "(\n" + params + ") {\n";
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
