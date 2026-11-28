// The plain C++ interface between the MLIR code (built without RTTI or
// exceptions, like LLVM) and the Python module.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mtl {

struct CompileResult {
  bool ok = false;
  // When !ok: `unsupported` means a Triton feature that is not supported yet;
  // otherwise the error is a compiler failure.
  bool unsupported = false;
  std::string error;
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

// TTGIR module text, as Triton prints it, to MSL source.
// `fpFusion`: Triton's enable_fp_fusion option.
CompileResult compileTTGIR(const std::string &ttgir, bool fpFusion);

struct RewriteResult {
  bool ok = false;
  std::string error;
  std::string ttgir;
  int matrixDots = 0;
};

// The dot rewrite that compileTTGIR starts with, for inspection: TTGIR text
// in, TTGIR text out.
RewriteResult rewriteDotsTTGIR(const std::string &ttgir);

} // namespace mtl
