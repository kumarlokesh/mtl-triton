// The plain C++ interface between the MLIR code (built without RTTI or
// exceptions, like LLVM) and the Python module.
#pragma once

#include <cstdint>
#include <string>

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
};

// TTGIR module text, as Triton prints it, to MSL source.
// `fpFusion`: Triton's enable_fp_fusion option.
CompileResult compileTTGIR(const std::string &ttgir, bool fpFusion);

} // namespace mtl
