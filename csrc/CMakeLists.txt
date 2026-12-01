cmake_minimum_required(VERSION 3.20)
# The oldest supported macOS; the wheel's platform tag says the same, and the
# Triton SDK was built for it (scripts/build_triton.sh).
set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "Minimum macOS version")
project(mtl_triton_native C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The Triton SDK that scripts/build_triton.sh exports: Triton's headers and an
# archive of its compiled libraries, for exactly one Triton commit.
set(TRITON_SDK "" CACHE PATH "Directory exported by scripts/build_triton.sh")
if(NOT EXISTS "${TRITON_SDK}/lib/libTritonCore.a")
  message(FATAL_ERROR "No Triton SDK at '${TRITON_SDK}'; run `make build-triton`")
endif()
file(READ "${TRITON_SDK}/triton_sha" MTL_TRITON_SHA)
string(STRIP "${MTL_TRITON_SHA}" MTL_TRITON_SHA)

# The LLVM and MLIR that built that Triton (its prebuilt package).
file(READ "${TRITON_SDK}/llvm_dir" LLVM_DIR)
string(STRIP "${LLVM_DIR}" LLVM_DIR)
get_filename_component(MLIR_DIR "${LLVM_DIR}/../mlir" ABSOLUTE)
find_package(MLIR REQUIRED CONFIG)

# Python's stable ABI (3.12+): one extension, and one wheel, for every later Python.
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module
             Development.SABIModule)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

# The build ID enters Triton's cache key: the Triton commit plus a hash of
# every source file here, so any change to the generated MSL misses the cache.
file(GLOB _hashed RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
     "${CMAKE_CURRENT_SOURCE_DIR}/*.mm" "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
list(SORT _hashed)
set(_hash_input "")
foreach(f ${_hashed})
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${f}" _h)
  string(APPEND _hash_input "${f}:${_h}")
endforeach()
string(SHA256 _src_hash "${_hash_input}")
string(SUBSTRING "${MTL_TRITON_SHA}" 0 8 _triton_short)
string(SUBSTRING "${_src_hash}" 0 16 _src_short)
set(MTL_BUILD_ID "${_triton_short}-${_src_short}")
message(STATUS "mtl_triton._C build id: ${MTL_BUILD_ID}")

# MLIR-side code: no RTTI or exceptions, like LLVM and Triton.
add_library(mtl_lowering STATIC Compile.cpp Dots.cpp Lowering.cpp MSLPrinter.cpp)
target_compile_options(mtl_lowering PRIVATE -fno-rtti -fno-exceptions)
target_include_directories(mtl_lowering PRIVATE
  "${TRITON_SDK}/include" ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_compile_definitions(mtl_lowering PRIVATE ${LLVM_DEFINITIONS})
target_link_libraries(mtl_lowering PUBLIC
  "${TRITON_SDK}/lib/libTritonCore.a"
  MLIRIR MLIRParser MLIRPass MLIRTransforms MLIRSupport MLIRLLVMDialect
  MLIRGPUDialect MLIRSCFDialect MLIRSCFTransforms MLIRArithDialect
  MLIRArithTransforms MLIRArithToLLVM MLIRMathDialect MLIRMathToLLVM
  MLIRControlFlowDialect MLIRControlFlowToLLVM MLIRUBDialect MLIRUBToLLVM
  MLIRIndexToLLVM MLIRSCFToControlFlow MLIRReconcileUnrealizedCasts
  MLIRNVVMDialect MLIRROCDLDialect MLIRTargetLLVMIRExport
  MLIRGPUToNVVMTransforms MLIRGPUToROCDLTransforms
  MLIRNVVMToLLVMIRTranslation MLIRROCDLToLLVMIRTranslation LLVMPasses)

# The Python module: RTTI and exceptions on.
nanobind_add_module(_C NB_STATIC STABLE_ABI Module.cpp Device.mm)
target_compile_definitions(_C PRIVATE
  MTL_BUILD_ID="${MTL_BUILD_ID}" MTL_TRITON_SHA="${MTL_TRITON_SHA}")
target_compile_options(_C PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(_C PRIVATE mtl_lowering "-framework Metal" "-framework Foundation"
  "-framework IOKit")
