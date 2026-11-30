cmake_minimum_required(VERSION 3.15...3.26)

# LANGUAGES NONE: no compiler is needed to decide whether this interpreter
# gets the extension at all (the cp312 stable-ABI guard below may skip it),
# and source installs on older interpreters must not fail for lack of a
# C++ toolchain.  CXX is enabled after the guard, right before nanobind.
project(tvb_library LANGUAGES NONE)

option(TVB_CPP_BUILD_EXTENSION "Build the _cpp_hybrid C++ extension" ON)
option(TVB_CPP_BUILD_TESTS "Build standalone pure-C++ unit tests via CTest" OFF)
option(TVB_CPP_SANITIZERS "Enable ASan/UBSan on cph_unit_tests" OFF)

# Gate -march=native behind SKBUILD_STATE: local editable builds optimize for
# the build host CPU by default; wheel/CI/non-editable builds stay portable.
if(SKBUILD_STATE STREQUAL "editable" AND NOT CMAKE_CROSSCOMPILING)
  set(_tvb_native_default ON)
else()
  set(_tvb_native_default OFF)
endif()
option(TVB_CPP_NATIVE_ARCH
  "Optimize _cpp_hybrid for build host CPU (-march=native)"
  ${_tvb_native_default})
option(TVB_CPP_MULTI_ISA
  "Compile SSE4.2 + AVX2 kernel TUs with runtime dispatch on portable x86_64 builds"
  ON)

# Clean x86_64 target detection (exclude Emscripten and arm64-only / multi-arch macOS).
set(_tvb_proc "${CMAKE_SYSTEM_PROCESSOR}")
if(NOT _tvb_proc)
  set(_tvb_proc "${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
set(_tvb_is_x86_64 OFF)
if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  if(CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _tvb_n_osx_arches)
    if(_tvb_n_osx_arches EQUAL 1 AND CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
      set(_tvb_is_x86_64 ON)
    endif()
  elseif(_tvb_proc MATCHES "^(x86_64|AMD64|amd64)$")
    set(_tvb_is_x86_64 ON)
  endif()
endif()

set(_tvb_use_multi_isa_x86 OFF)
if(_tvb_is_x86_64 AND TVB_CPP_MULTI_ISA AND NOT TVB_CPP_NATIVE_ARCH)
  set(_tvb_use_multi_isa_x86 ON)
endif()

set(_tvb_skip_extension OFF)
if(NOT TVB_CPP_BUILD_EXTENSION)
  message(STATUS "TVB_CPP_BUILD_EXTENSION=OFF: skipping the cpp_hybrid extension; building the pure-Python package only")
  set(_tvb_skip_extension ON)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT _tvb_skip_extension)
if (NOT SKBUILD)
  message(WARNING "\
  This CMake file is meant to be executed using 'scikit-build'. Running
  it directly will almost certainly not produce the desired result. If
  you are a user trying to install this package, please use the command
  below, which will install all necessary build dependencies, compile
  the package in an isolated environment, and then install it.
  =====================================================================
   $ pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
   $ pip install nanobind scikit-build-core[pyproject]
   $ pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to re-run the above
  after editing C++ files.")
endif()

if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  # WebAssembly/Emscripten (e.g. emscripten-forge): do not run the host-Python
  # < 3.12 guard here; nanobind needs Python::Interpreter and Python::Module,
  # while target Python in emscripten-forge is 3.13 (whose wasm binary cannot be
  # executed directly by CMake's FindPython Interpreter probe on the build host).
  enable_language(CXX)
  find_package(Python 3.8 QUIET COMPONENTS Interpreter Development.Module)
  if(NOT TARGET Python::Module)
    if(NOT Python_INCLUDE_DIR AND PYTHON_INCLUDE_DIRS)
      set(Python_INCLUDE_DIR "${PYTHON_INCLUDE_DIRS}")
    elseif(NOT Python_INCLUDE_DIR AND DEFINED ENV{PREFIX})
      file(GLOB _tvb_py_incs "$ENV{PREFIX}/include/python3.*")
      list(GET _tvb_py_incs 0 Python_INCLUDE_DIR)
    endif()
    add_library(Python::Module INTERFACE IMPORTED)
    if(Python_INCLUDE_DIR)
      set_target_properties(Python::Module PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${Python_INCLUDE_DIR}")
    endif()
  endif()
  if(NOT TARGET Python::Interpreter)
    add_executable(Python::Interpreter IMPORTED)
    if(Python_EXECUTABLE)
      set_target_properties(Python::Interpreter PROPERTIES
        IMPORTED_LOCATION "${Python_EXECUTABLE}")
    endif()
  endif()
  if(NOT Python_VERSION OR Python_VERSION VERSION_LESS "3.10")
    if(PYTHON_VERSION AND NOT PYTHON_VERSION VERSION_LESS "3.10")
      set(Python_VERSION "${PYTHON_VERSION}")
    else()
      set(Python_VERSION "3.13")
    endif()
  endif()
  if(NOT DEFINED Python_SOABI AND NOT DEFINED SKBUILD_SOABI)
    set(Python_SOABI "cpython-313-wasm32-emscripten")
  endif()
  if(NOT DEFINED Python_SOSABI AND NOT DEFINED SKBUILD_SOSABI)
    set(Python_SOSABI "abi3")
  endif()
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(
    _cpp_hybrid
    NB_STATIC NOMINSIZE
    tvb/simulator/backend/cpp_hybrid/_core.cpp
    tvb/simulator/backend/cpp_hybrid/cpp/nb_ir.cpp
  )

  target_compile_options(_cpp_hybrid PRIVATE
    -O3 -funroll-loops -ffp-contract=off -msimd128 -fexceptions -Wno-unknown-pragmas
  )
  target_link_options(_cpp_hybrid PRIVATE
    -fexceptions -sLINKABLE=1 -sEXPORT_ALL=1 -sWASM=1 -sSIDE_MODULE=1
    -sWASM_BIGINT -sALLOW_MEMORY_GROWTH=1
  )
else()
  # Interpreter only: the version guard below must run before anything that
  # needs development headers or a compiler
  find_package(Python 3.8 REQUIRED COMPONENTS Interpreter)

  # The extension targets the cp312 stable ABI (pyproject py-api = cp312);
  # nanobind cannot build it against an older interpreter's headers.  On
  # Python < 3.12 install the pure-Python package without the extension: the
  # backend test surface is collection-ignored there (backend conftest.py),
  # and the cp312-abi3 wheels serve the compiled surface (support matrix in
  # tvb/simulator/backend/cpp_hybrid/README.md).
  if(Python_VERSION VERSION_LESS 3.12)
    message(STATUS "Python ${Python_VERSION} < 3.12: skipping the cpp_hybrid "
        "extension (cp312 stable ABI); building the pure-Python package only")
    set(_tvb_skip_extension ON)
  else()
    # From here on the extension is built: compiler and development headers
    enable_language(CXX)
    find_package(Python 3.8
      REQUIRED COMPONENTS Interpreter Development.Module
      OPTIONAL_COMPONENTS Development.SABIModule)

    # Import nanobind through CMake's find_package mechanism
    find_package(nanobind CONFIG REQUIRED)

    # The C++ hybrid simulator backend (see tvb/simulator/backend/cpp_hybrid/).
    # LIBRARY_OUTPUT_DIRECTORY places the built module directly in the package
    # directory — this is what makes in-place editable installs work, because
    # scikit-build-core's inplace editable mode runs `cmake --build` (which honours
    # the target output dir) but not `cmake --install`.
    nanobind_add_module(
      _cpp_hybrid
      STABLE_ABI NB_STATIC LTO NOMINSIZE
      tvb/simulator/backend/cpp_hybrid/_core.cpp
      tvb/simulator/backend/cpp_hybrid/cpp/nb_ir.cpp
    )

    # Float-exactness parity with the reference backends: keep fast-math OFF
    # and FP contraction OFF. -march=native is gated by TVB_CPP_NATIVE_ARCH
    # (ON for local editable builds, OFF for portable wheel/CI builds).
    # On portable x86_64 builds, _core.cpp stays at universal x86-64 baseline
    # (SSE2) while SSE4.2 and AVX2 kernel TUs compile with -fno-lto and are
    # selected at runtime via CPUID.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(_cpp_hybrid PRIVATE
        -O3 -funroll-loops -fopenmp-simd -ffp-contract=off
      )
      if(TVB_CPP_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
        target_compile_options(_cpp_hybrid PRIVATE -march=native)
      elseif(_tvb_use_multi_isa_x86)
        target_sources(_cpp_hybrid PRIVATE
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        )
        target_compile_definitions(_cpp_hybrid PRIVATE CPH_MULTI_ISA_X86=1)
        set_source_files_properties(
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-fma;-ffp-contract=off;-fno-lto"
        )
        set_source_files_properties(
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-fma;-ffp-contract=off;-fno-lto"
        )
      endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$" AND NOT MSVC)
      target_compile_options(_cpp_hybrid PRIVATE
        -O3 -funroll-loops -ffp-contract=off -Wno-unknown-pragmas
      )
      include(CheckCXXCompilerFlag)
      check_cxx_compiler_flag("-fopenmp-simd" _tvb_have_fopenmp_simd)
      if(_tvb_have_fopenmp_simd)
        target_compile_options(_cpp_hybrid PRIVATE -fopenmp-simd)
      endif()
      set(_n_osx_arches 0)
      if(CMAKE_OSX_ARCHITECTURES)
        list(LENGTH CMAKE_OSX_ARCHITECTURES _n_osx_arches)
      endif()
      if(TVB_CPP_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING AND _n_osx_arches LESS_EQUAL 1)
        target_compile_options(_cpp_hybrid PRIVATE -march=native)
      elseif(_tvb_use_multi_isa_x86)
        target_sources(_cpp_hybrid PRIVATE
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        )
        target_compile_definitions(_cpp_hybrid PRIVATE CPH_MULTI_ISA_X86=1)
        set_source_files_properties(
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-fma;-ffp-contract=off;-fno-lto"
        )
        set_source_files_properties(
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-fma;-ffp-contract=off;-fno-lto"
        )
      endif()
    elseif(MSVC)
      target_compile_options(_cpp_hybrid PRIVATE /O2 /fp:precise)
      if(_tvb_use_multi_isa_x86)
        target_sources(_cpp_hybrid PRIVATE
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        )
        target_compile_definitions(_cpp_hybrid PRIVATE CPH_MULTI_ISA_X86=1)
        set_source_files_properties(
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/GL-"
        )
        set_source_files_properties(
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
          PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/GL-"
        )
      endif()
    endif()
  endif()
endif()
endif()  # NOT _tvb_skip_extension

# ---------------------------------------------------------------------------
# Build-time generation of the expression-driven dfun kernels and metadata.
#
# tvb/simulator/backend/cpp_hybrid/dfungen.py translates each supported
# model's ``state_variable_dfuns`` expression strings into:
#   - models_gen.cpp          (legacy extern "C" dispatch + cph_builtin_entry)
#   - models_gen.json         (JSON metadata mirror)
#   - models_kernels_gen.hpp  (Layer 3 header-only template <int W> SIMD kernels)
#   - models_meta_gen.cpp     (Layer 0 rich metadata table for ModelRegistry)
#
# Shared between `_cpp_hybrid` and `cph_ir_unit_tests` (works even with
# -DTVB_CPP_BUILD_EXTENSION=OFF -DTVB_CPP_BUILD_TESTS=ON).
#
# Turn off with:  cmake -DTVB_CPP_GENERATE_MODELS=OFF  (or, through
# scikit-build-core:  pip install -Ccmake.args=-DTVB_CPP_GENERATE_MODELS=OFF)
# ---------------------------------------------------------------------------
option(TVB_CPP_GENERATE_MODELS
  "Generate expression-driven C++ dfuns with dfungen and compile them into _cpp_hybrid"
  ON)
option(TVB_CPP_FORCE_REGENERATE
  "Always invoke dfungen even if pre-generated sources exist in generated/"
  OFF)
option(TVB_CPP_USE_PREGENERATED
  "Allow consuming bundled tvb_library/generated/ inside a live git checkout"
  OFF)
set(TVB_CPP_PREGENERATED_DIR "" CACHE PATH
  "Directory containing pre-generated models_gen.cpp, models_kernels_gen.hpp, models_meta_gen.cpp, and models_gen.json")

# Validate a pre-generated dfungen directory (all 4 files present, non-empty,
# and passing provenance/symbol checks). Sets ${out_valid} to ON/OFF and
# ${out_reason} to a human-readable diagnostic on failure.
function(_tvb_validate_pregenerated_dir dir out_valid out_reason)
  set(${out_valid} OFF PARENT_SCOPE)
  if(NOT IS_DIRECTORY "${dir}")
    set(${out_reason} "directory does not exist: ${dir}" PARENT_SCOPE)
    return()
  endif()

  foreach(_req_file models_gen.cpp models_kernels_gen.hpp models_meta_gen.cpp models_gen.json)
    set(_full "${dir}/${_req_file}")
    if(NOT EXISTS "${_full}")
      set(${out_reason} "missing required file ${_req_file} in ${dir}" PARENT_SCOPE)
      return()
    endif()
    file(SIZE "${_full}" _fsize)
    if(_fsize EQUAL 0)
      set(${out_reason} "required file ${_req_file} is empty in ${dir}" PARENT_SCOPE)
      return()
    endif()
  endforeach()

  file(READ "${dir}/models_gen.json" _meta_json)
  string(FIND "${_meta_json}" "\"kernel_def_fingerprint\"" _pos_kdf)
  string(FIND "${_meta_json}" "\"mid\"" _pos_mid)
  string(FIND "${_meta_json}" "\"svar_names\"" _pos_svar)
  string(FIND "${_meta_json}" "\"MontbrioPazoRoxin\"" _pos_mpr)
  if(_pos_kdf EQUAL -1 OR _pos_mid EQUAL -1 OR _pos_svar EQUAL -1 OR _pos_mpr EQUAL -1)
    set(${out_reason}
      "models_gen.json in ${dir} failed provenance/schema validation (missing kernel_def_fingerprint/mid/svar_names/MontbrioPazoRoxin)"
      PARENT_SCOPE)
    return()
  endif()

  file(READ "${dir}/models_gen.cpp" _gen_cpp_txt)
  string(FIND "${_gen_cpp_txt}" "cph_builtin_dfun" _pos_entry)
  string(FIND "${_gen_cpp_txt}" "cph_builtin_count" _pos_cnt)
  if(_pos_entry EQUAL -1 OR _pos_cnt EQUAL -1)
    set(${out_reason}
      "models_gen.cpp in ${dir} missing cph_builtin_dfun/cph_builtin_count entry points (re-run dfungen with --entry-name cph_builtin_dfun)"
      PARENT_SCOPE)
    return()
  endif()

  file(READ "${dir}/models_kernels_gen.hpp" _kern_hpp_txt)
  string(FIND "${_kern_hpp_txt}" "dfun_gen_dispatch" _pos_disp)
  if(_pos_disp EQUAL -1)
    set(${out_reason}
      "models_kernels_gen.hpp in ${dir} missing dfun_gen_dispatch"
      PARENT_SCOPE)
    return()
  endif()

  file(READ "${dir}/models_meta_gen.cpp" _meta_cpp_txt)
  string(FIND "${_meta_cpp_txt}" "cph_gen_model_meta_count" _pos_mcnt)
  if(_pos_mcnt EQUAL -1)
    set(${out_reason}
      "models_meta_gen.cpp in ${dir} missing cph_gen_model_meta_count"
      PARENT_SCOPE)
    return()
  endif()

  set(${out_valid} ON PARENT_SCOPE)
  set(${out_reason} "" PARENT_SCOPE)
endfunction()

set(_tvb_have_gen_models OFF)
set(_tvb_have_gen_target OFF)
set(_tvb_gen_include_dir "")
set(_tvb_gen_cpp "")
set(_tvb_gen_kernels "")
set(_tvb_gen_meta_cpp "")

if(TVB_CPP_GENERATE_MODELS AND (NOT _tvb_skip_extension OR TVB_CPP_BUILD_TESTS))
  set(_tvb_bundled_gen_dir "${CMAKE_CURRENT_SOURCE_DIR}/generated")

  # Priority 1: explicit TVB_CPP_PREGENERATED_DIR always wins and MUST pass
  # validation — never silently fall back to live generation or stale files.
  if(NOT "${TVB_CPP_PREGENERATED_DIR}" STREQUAL "")
    _tvb_validate_pregenerated_dir("${TVB_CPP_PREGENERATED_DIR}" _tvb_pregen_ok _tvb_pregen_err)
    if(NOT _tvb_pregen_ok)
      message(FATAL_ERROR
        "TVB_CPP_PREGENERATED_DIR='${TVB_CPP_PREGENERATED_DIR}' failed validation: "
        "${_tvb_pregen_err}. Refusing to fall back silently.")
    endif()
    message(STATUS "Using pre-generated dfuns from ${TVB_CPP_PREGENERATED_DIR}")
    set(_tvb_gen_include_dir "${TVB_CPP_PREGENERATED_DIR}")
    set(_tvb_gen_cpp "${TVB_CPP_PREGENERATED_DIR}/models_gen.cpp")
    set(_tvb_gen_kernels "${TVB_CPP_PREGENERATED_DIR}/models_kernels_gen.hpp")
    set(_tvb_gen_meta_cpp "${TVB_CPP_PREGENERATED_DIR}/models_meta_gen.cpp")
    set(_tvb_have_gen_models ON)
  else()
    set(_tvb_gen_python "${Python_EXECUTABLE}")
    if(NOT _tvb_gen_python AND Python3_EXECUTABLE)
      set(_tvb_gen_python "${Python3_EXECUTABLE}")
    endif()
    if(NOT _tvb_gen_python)
      find_package(Python 3.8 QUIET COMPONENTS Interpreter)
      if(Python_EXECUTABLE)
        set(_tvb_gen_python "${Python_EXECUTABLE}")
      endif()
    endif()
    if(NOT _tvb_gen_python)
      find_package(Python3 QUIET COMPONENTS Interpreter)
      if(Python3_EXECUTABLE)
        set(_tvb_gen_python "${Python3_EXECUTABLE}")
      endif()
    endif()

    # Priority 2: auto-detect bundled generated/ ONLY in non-editable extracted
    # sdists (no parent/local .git checkout) — unless TVB_CPP_USE_PREGENERATED=ON
    # is explicitly requested (e.g. a CI job testing bundled generated/ in a
    # checkout). Inside a live git checkout, default to live dfungen generation
    # into ${CMAKE_CURRENT_BINARY_DIR}/_cph_gen (pure Python + numpy only), so
    # stale files under tvb_library/generated/ can never poison dev/wheel builds.
    set(_tvb_in_git_checkout OFF)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../.git" OR EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
      set(_tvb_in_git_checkout ON)
    endif()

    set(_tvb_use_bundled_gen OFF)
    if(NOT TVB_CPP_FORCE_REGENERATE AND NOT SKBUILD_STATE STREQUAL "editable")
      if(NOT _tvb_in_git_checkout OR TVB_CPP_USE_PREGENERATED)
        if(EXISTS "${_tvb_bundled_gen_dir}")
          _tvb_validate_pregenerated_dir("${_tvb_bundled_gen_dir}" _tvb_bundled_ok _tvb_bundled_err)
          if(_tvb_bundled_ok)
            set(_tvb_use_bundled_gen ON)
          elseif(TVB_CPP_USE_PREGENERATED)
            message(FATAL_ERROR
              "TVB_CPP_USE_PREGENERATED=ON but bundled ${_tvb_bundled_gen_dir} failed validation: "
              "${_tvb_bundled_err}")
          else()
            message(WARNING
              "Bundled ${_tvb_bundled_gen_dir} failed validation (${_tvb_bundled_err}); "
              "falling back to live dfungen generation")
          endif()
        elseif(TVB_CPP_USE_PREGENERATED)
          message(FATAL_ERROR
            "TVB_CPP_USE_PREGENERATED=ON but bundled directory ${_tvb_bundled_gen_dir} does not exist")
        endif()
      endif()
    endif()

    if(_tvb_use_bundled_gen)
      message(STATUS "Using bundled pre-generated dfuns from ${_tvb_bundled_gen_dir}")
      set(_tvb_gen_include_dir "${_tvb_bundled_gen_dir}")
      set(_tvb_gen_cpp "${_tvb_bundled_gen_dir}/models_gen.cpp")
      set(_tvb_gen_kernels "${_tvb_bundled_gen_dir}/models_kernels_gen.hpp")
      set(_tvb_gen_meta_cpp "${_tvb_bundled_gen_dir}/models_meta_gen.cpp")
      set(_tvb_have_gen_models ON)
    elseif(_tvb_gen_python)
      # Priority 3: live dfungen.py generation (pure Python + numpy only).
      # Always emit into ${CMAKE_CURRENT_BINARY_DIR}/_cph_gen — NEVER into
      # ${CMAKE_CURRENT_SOURCE_DIR}/generated — so inplace editable builds
      # (where binary_dir == source_dir) cannot poison non-editable builds.
      set(_tvb_dfungen ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp_hybrid/dfungen.py)
      set(_tvb_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/_cph_gen)
      set(_tvb_gen_cpp ${_tvb_gen_dir}/models_gen.cpp)
      set(_tvb_gen_json ${_tvb_gen_dir}/models_gen.json)
      set(_tvb_gen_kernels ${_tvb_gen_dir}/models_kernels_gen.hpp)
      set(_tvb_gen_meta_cpp ${_tvb_gen_dir}/models_meta_gen.cpp)

      # Regeneration triggers.  CONFIGURE_DEPENDS re-globs at build time, so a
      # model file being added or removed re-runs configure ("GLOB mismatch!").
      # The glob results are then written into a manifest whose mtime the custom
      # command depends on: mtime comparison alone cannot notice a *deleted*
      # dependency, so without the manifest a removed model would leave a stale
      # generated table (and stale model ids) behind.
      file(GLOB _tvb_model_modules CONFIGURE_DEPENDS
           "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/models/*.py")
      file(MAKE_DIRECTORY "${_tvb_gen_dir}")
      set(_tvb_gen_manifest ${_tvb_gen_dir}/models_gen.deps)
      set(_tvb_manifest_changed TRUE)
      if(EXISTS "${_tvb_gen_manifest}")
        file(READ "${_tvb_gen_manifest}" _tvb_old_manifest)
        if(_tvb_old_manifest STREQUAL "${_tvb_model_modules}")
          set(_tvb_manifest_changed FALSE)
        endif()
      endif()
      if(_tvb_manifest_changed)
        file(WRITE "${_tvb_gen_manifest}" "${_tvb_model_modules}")
      endif()

      # dfungen is run as a script, not with -m: importing it as a submodule would
      # execute tvb/simulator/backend/cpp_hybrid/__init__.py, which imports the
      # very extension being built.  Preserve any existing PYTHONPATH so pip's
      # isolated build overlay remains visible.
      if(CMAKE_HOST_WIN32)
        set(_tvb_pathsep ";")
      else()
        set(_tvb_pathsep ":")
      endif()
      if(DEFINED ENV{PYTHONPATH})
        set(_tvb_pythonpath "${CMAKE_CURRENT_SOURCE_DIR}${_tvb_pathsep}$ENV{PYTHONPATH}")
      else()
        set(_tvb_pythonpath "${CMAKE_CURRENT_SOURCE_DIR}")
      endif()

      add_custom_command(
        OUTPUT "${_tvb_gen_cpp}" "${_tvb_gen_json}" "${_tvb_gen_kernels}" "${_tvb_gen_meta_cpp}"
        COMMAND ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${_tvb_pythonpath}"
          ${_tvb_gen_python} "${_tvb_dfungen}"
          --emit "${_tvb_gen_cpp}"
          --meta "${_tvb_gen_json}"
          --emit-kernels "${_tvb_gen_kernels}"
          --emit-meta-cpp "${_tvb_gen_meta_cpp}"
          --entry-name cph_builtin_dfun
          --strict
          --only-supported
        DEPENDS "${_tvb_dfungen}" "${_tvb_gen_manifest}" ${_tvb_model_modules}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        VERBATIM
        COMMENT "dfungen: emitting expression-driven C++ dfuns, kernels header, and metadata (strict, supported set)"
      )

      add_custom_target(tvb_cpp_generated_dfuns
        DEPENDS "${_tvb_gen_cpp}" "${_tvb_gen_json}" "${_tvb_gen_kernels}" "${_tvb_gen_meta_cpp}")

      set(_tvb_gen_include_dir "${_tvb_gen_dir}")
      set(_tvb_have_gen_models ON)
      set(_tvb_have_gen_target ON)
    else()
      message(WARNING "TVB_CPP_GENERATE_MODELS=ON but no Python interpreter or pre-generated dfuns found")
    endif()
  endif()
elseif(NOT TVB_CPP_GENERATE_MODELS)
  message(STATUS "TVB_CPP_GENERATE_MODELS=OFF: no build-time dfun generation")
endif()

if(NOT _tvb_skip_extension)
set_target_properties(_cpp_hybrid PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  LIBRARY_OUTPUT_DIRECTORY tvb/simulator/backend/cpp_hybrid
)

# Register internal C++ headers so editing any cph_*.hpp triggers rebuilds.
set(_tvb_cph_headers)
foreach(_cph_hdr
  tvb/simulator/backend/cpp_hybrid/cph_abi.hpp
  tvb/simulator/backend/cpp_hybrid/cph_isa_probe.hpp
  tvb/simulator/backend/cpp_hybrid/cph_monitors.hpp
  tvb/simulator/backend/cpp_hybrid/cph_balloon_windkessel.hpp
  tvb/simulator/backend/cpp_hybrid/cph_coupling.hpp
  tvb/simulator/backend/cpp_hybrid/cph_dfuns.hpp
  tvb/simulator/backend/cpp_hybrid/cph_handwritten_dfuns.inc
  tvb/simulator/backend/cpp_hybrid/cph_monitor_bindings.hpp
  tvb/simulator/backend/cpp_hybrid/cph_stim.hpp
  tvb/simulator/backend/cpp_hybrid/cph_rng.hpp
  tvb/simulator/backend/cpp_hybrid/cph_features.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_enums.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_equations.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_isa_dispatch.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_model_registry.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_ir_specs.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_compiled_network.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_monitor_plan.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_monitor_engines.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_runner.hpp
  tvb/simulator/backend/cpp_hybrid/cpp/cph_sweep.hpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_cph_hdr}")
    list(APPEND _tvb_cph_headers "${CMAKE_CURRENT_SOURCE_DIR}/${_cph_hdr}")
  endif()
endforeach()
if(_tvb_cph_headers)
  target_sources(_cpp_hybrid PRIVATE ${_tvb_cph_headers})
  set_source_files_properties(
    tvb/simulator/backend/cpp_hybrid/_core.cpp
    tvb/simulator/backend/cpp_hybrid/cpp/nb_ir.cpp
    PROPERTIES OBJECT_DEPENDS "${_tvb_cph_headers}"
  )
  if(_tvb_use_multi_isa_x86)
    set_property(
      SOURCE
        tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
        tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cph_headers}"
    )
  endif()
endif()

if(_tvb_have_gen_models)
  if(_tvb_have_gen_target)
    add_dependencies(_cpp_hybrid tvb_cpp_generated_dfuns)
  endif()
  target_sources(_cpp_hybrid PRIVATE "${_tvb_gen_cpp}" "${_tvb_gen_meta_cpp}")
  target_include_directories(_cpp_hybrid PRIVATE "${_tvb_gen_include_dir}")
  target_compile_definitions(_cpp_hybrid PRIVATE
    CPH_HAVE_BUILTIN_GEN=1
    CPH_HAVE_GEN_KERNELS_HPP=1
  )
  set_property(
    SOURCE
      tvb/simulator/backend/cpp_hybrid/_core.cpp
      tvb/simulator/backend/cpp_hybrid/cpp/nb_ir.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
  )
  if(_tvb_use_multi_isa_x86)
    set_property(
      SOURCE
        tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
        tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
    )
  endif()
endif()

# Wheel-build placement (editable mode uses LIBRARY_OUTPUT_DIRECTORY above):
# install the extension side-by-side with the cpp_hybrid package files.
install(TARGETS _cpp_hybrid
  LIBRARY DESTINATION tvb/simulator/backend/cpp_hybrid
  NAMELINK_SKIP
)
endif()  # NOT _tvb_skip_extension

# ---------------------------------------------------------------------------
# Standalone pure-C++ unit tests via CTest (zero Python/nanobind dependency;
# works even with -DTVB_CPP_BUILD_EXTENSION=OFF).
# ---------------------------------------------------------------------------
if(TVB_CPP_BUILD_TESTS)
  enable_language(CXX)
  enable_testing()
  if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    find_package(Threads REQUIRED)
  endif()

  set(_tvb_test_sources
    tvb/simulator/backend/cpp_hybrid/tests/test_cph_unit.cpp
  )
  if(_tvb_use_multi_isa_x86)
    list(APPEND _tvb_test_sources
      tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
      tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
    )
  endif()

  add_executable(cph_unit_tests ${_tvb_test_sources})
  set_target_properties(cph_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(cph_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp_hybrid
  )

  if(_tvb_use_multi_isa_x86 AND _tvb_have_gen_target)
    add_dependencies(cph_unit_tests tvb_cpp_generated_dfuns)
  endif()

  if(MSVC)
    target_compile_options(cph_unit_tests PRIVATE /O2 /fp:precise /GL-)
    if(_tvb_use_multi_isa_x86)
      target_compile_definitions(cph_unit_tests PRIVATE CPH_MULTI_ISA_X86=1)
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/GL-"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/GL-"
      )
    endif()
  else()
    target_compile_options(cph_unit_tests PRIVATE
      -O2 -ffp-contract=off -Wno-unknown-pragmas
    )
    if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      target_compile_options(cph_unit_tests PRIVATE -msimd128 -fexceptions)
      target_link_options(cph_unit_tests PRIVATE -fexceptions)
    endif()
    if(_tvb_use_multi_isa_x86)
      target_compile_definitions(cph_unit_tests PRIVATE CPH_MULTI_ISA_X86=1)
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-fma;-ffp-contract=off;-fno-lto"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-fma;-ffp-contract=off;-fno-lto"
      )
    endif()
    if(TVB_CPP_SANITIZERS)
      target_compile_options(cph_unit_tests PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
      )
      target_link_options(cph_unit_tests PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()

  add_test(NAME cph_unit_tests COMMAND cph_unit_tests)

  set(_tvb_ir_test_sources
    tvb/simulator/backend/cpp_hybrid/tests/test_cph_ir_unit.cpp
  )
  if(_tvb_use_multi_isa_x86)
    list(APPEND _tvb_ir_test_sources
      tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
      tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
    )
  endif()

  add_executable(cph_ir_unit_tests ${_tvb_ir_test_sources})
  set_target_properties(cph_ir_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(cph_ir_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp_hybrid
  )
  if(TARGET Threads::Threads)
    target_link_libraries(cph_ir_unit_tests PRIVATE Threads::Threads)
  endif()
  if(_tvb_use_multi_isa_x86)
    target_compile_definitions(cph_ir_unit_tests PRIVATE CPH_MULTI_ISA_X86=1)
  endif()
  if(_tvb_have_gen_models)
    if(_tvb_have_gen_target)
      add_dependencies(cph_ir_unit_tests tvb_cpp_generated_dfuns)
    endif()
    target_sources(cph_ir_unit_tests PRIVATE
      "${_tvb_gen_cpp}"
      "${_tvb_gen_meta_cpp}"
    )
    target_include_directories(cph_ir_unit_tests PRIVATE
      "${_tvb_gen_include_dir}"
    )
    target_compile_definitions(cph_ir_unit_tests PRIVATE
      CPH_HAVE_BUILTIN_GEN=1
      CPH_HAVE_GEN_KERNELS_HPP=1
    )
    set_property(
      SOURCE tvb/simulator/backend/cpp_hybrid/tests/test_cph_ir_unit.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
    )
    if(_tvb_use_multi_isa_x86)
      set_property(
        SOURCE
          tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
          tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
      )
    endif()
  endif()
  if(MSVC)
    target_compile_options(cph_ir_unit_tests PRIVATE /O2 /fp:precise /GL-)
    if(_tvb_use_multi_isa_x86)
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/GL-"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/GL-"
      )
    endif()
  else()
    target_compile_options(cph_ir_unit_tests PRIVATE
      -O2 -ffp-contract=off -Wno-unknown-pragmas
    )
    if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      target_compile_options(cph_ir_unit_tests PRIVATE -msimd128 -fexceptions)
      target_link_options(cph_ir_unit_tests PRIVATE -fexceptions)
    endif()
    if(_tvb_use_multi_isa_x86)
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-fma;-ffp-contract=off;-fno-lto"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp_hybrid/cph_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-fma;-ffp-contract=off;-fno-lto"
      )
    endif()
    if(TVB_CPP_SANITIZERS)
      target_compile_options(cph_ir_unit_tests PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
      )
      target_link_options(cph_ir_unit_tests PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()
  add_test(NAME cph_ir_unit_tests COMMAND cph_ir_unit_tests)
endif()
