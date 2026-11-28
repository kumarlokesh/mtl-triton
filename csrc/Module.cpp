// mtl_triton._C: compiled with RTTI and exceptions, unlike the MLIR code.
#include "Compile.h"
#include "Device.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

NB_MODULE(_C, m) {
  m.doc() = "mtl-triton native code: TTGIR to Metal Shading Language, and "
            "Metal device queries.";
  m.attr("build_id") = MTL_BUILD_ID;
  m.attr("triton_sha") = MTL_TRITON_SHA;

  m.def(
      "rewrite_dots",
      [](const std::string &ttgir) {
        mtl::RewriteResult r;
        {
          nb::gil_scoped_release release;
          r = mtl::rewriteDotsTTGIR(ttgir);
        }
        nb::dict d;
        d["ok"] = r.ok;
        d["error"] = r.error;
        d["ttgir"] = r.ttgir;
        d["matrix_dots"] = r.matrixDots;
        return d;
      },
      nb::arg("ttgir"),
      "Give tl.dot ops their Metal layouts (TTGIR text in and out). Returns a "
      "dict with ok, error, ttgir and matrix_dots (the dots that use "
      "SIMD-group matrices).");

  m.def(
      "compile_ttgir",
      [](const std::string &ttgir, bool enableFpFusion) {
        mtl::CompileResult r;
        {
          nb::gil_scoped_release release;
          r = mtl::compileTTGIR(ttgir, enableFpFusion);
        }
        nb::dict d;
        d["ok"] = r.ok;
        d["unsupported"] = r.unsupported;
        d["error"] = r.error;
        d["msl"] = r.msl;
        d["name"] = r.name;
        d["shared"] = r.sharedBytes;
        if (r.debugBuffer) {
          nb::list formats, asserts;
          for (auto &[format, kinds] : r.debugFormats)
            formats.append(nb::make_tuple(format, kinds));
          for (auto &a : r.debugAsserts)
            asserts.append(nb::make_tuple(a[0], a[1], a[2], std::stoi(a[3])));
          nb::dict debug;
          debug["formats"] = formats;
          debug["asserts"] = asserts;
          d["debug"] = debug;
        } else {
          d["debug"] = nb::none();
        }
        return d;
      },
      nb::arg("ttgir"), nb::arg("enable_fp_fusion") = true,
      "Lower TTGIR text to MSL. Returns a dict with ok, unsupported, error, "
      "msl, name, shared (bytes of threadgroup memory) and debug (None, or the "
      "print formats and assert messages of a kernel with a debug buffer).");

  m.def(
      "device_info",
      []() {
        mtl::DeviceInfo info = mtl::deviceInfo();
        nb::dict d;
        d["present"] = info.present;
        d["name"] = info.name;
        d["family"] = info.family;
        d["max_threadgroup_memory"] = info.maxThreadgroupMemory;
        d["max_threads_per_threadgroup"] = info.maxThreadsPerThreadgroup;
        d["core_count"] = info.coreCount;
        return d;
      },
      "The system default Metal device: name, highest Apple GPU family, "
      "limits, and GPU core count (0 if unknown).");
}
