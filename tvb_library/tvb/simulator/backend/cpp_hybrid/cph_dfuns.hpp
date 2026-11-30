#pragma once
// Hand-written SIMD model dfuns, generic dfun dispatch, and state clamping
// for tvb cpp_hybrid.
//
// Pure C++17 header (no nanobind headers).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cph_abi.hpp"

#ifdef CPH_HAVE_GEN_KERNELS_HPP
#include "models_kernels_gen.hpp"
#endif

#ifndef CPH_PI_F
#define CPH_PI_F 3.14159265358979323846f
#endif

// Portability: GCC/Clang inline hints; MSVC ignores them (attributes are
// only optimization hints here, not required for correctness).
#if defined(_MSC_VER) && !defined(__clang__)
#ifndef CPH_INLINE_HINT
#define CPH_INLINE_HINT inline
#endif
#ifndef CPH_NOINLINE
#define CPH_NOINLINE
#endif
#else
#ifndef CPH_INLINE_HINT
#define CPH_INLINE_HINT __attribute__((always_inline)) inline
#endif
#ifndef CPH_NOINLINE
#define CPH_NOINLINE __attribute__((noinline))
#endif
#endif
#ifndef CPH_INLINE
#define CPH_INLINE CPH_INLINE_HINT
#endif

namespace cph {

// Runtime-injected generic dfun (the ctypes fallback library compiled by
// dfungen.generate_lib).  int-returning to match the entry dfungen emits: 1
// when the id is in the runtime library's table, 0 when it is not (that is
// what lets dfun_dispatch hard-fail instead of silently never-evolving when
// neither table covers the id).
typedef int (*cph_generic_fn_t)(int, float *, const float *, int, int, int,
                                int, const float *, const float *, int, int);
inline cph_generic_fn_t cph_generic_fn = nullptr;

// ---- model dfuns -----------------------------------------------------------
// x layout (n_svar, n_node, n_modes, W): x[((svar*n_node + node)*n_modes + mode)*W + i]
// c: (n_cvar, n_node, n_modes, W) coupling per cvar for this subnet
// p: (n_node, n_parm, W): p[(node*n_parm + k)*W + i]
// dx same layout as x. Clamping applied after integration.
//
// The 10 formerly duplicated hand-written kernels (ids 0..9) have been retired
// in favor of the dfungen-emitted Layer 3 kernels in models_kernels_gen.hpp.
// Only the 3 custom non-expression models (10..12) remain hand-written, plus
// legacy alias MOD_MPR (id 0 -> dfun_MontbrioPazoRoxin_w + clamp_mpr).

static constexpr int MOD_MPR = 0;      // legacy alias -> dfun_MontbrioPazoRoxin_w
static constexpr int MOD_ZER1 = 10;    // ZerlautAdaptationFirstOrder
static constexpr int MOD_ZER2 = 11;    // ZerlautAdaptationSecondOrder
static constexpr int MOD_CRBL = 12;    // CerebellarMF

// state access helper: (svar, node, mode, lane) layout
#define XOFF(sv) (((size_t)(sv) * (size_t)n_node * (size_t)n_modes + (size_t)node * (size_t)n_modes + (size_t)mode) * (size_t)W)

template <int W>
CPH_NOINLINE static void clamp_mpr(float *x, int node, int mode, int n_node,
                             int n_modes) {
  float *r = x + XOFF(0);
  for (int i = 0; i < W; i++) r[i] = r[i] * (r[i] > 0.f);
}
#undef XOFF

// Hand-written Zerlaut1, Zerlaut2, CerebellarMF, and legacy MPR kernels
// shared identically with cph_isa_sse42.cpp and cph_isa_avx2.cpp.
#include "cph_handwritten_dfuns.inc"

template <int W>
CPH_NOINLINE static void dfun_dispatch(
    int model_id, float *dx, const float *x, int node, int mode, int n_node,
    int n_modes, const float *c, const float *p, int n_parm, int n_cvar,
    cph_generic_fn_t generic_fn = nullptr, const float *derived = nullptr,
    const float *lc = nullptr) {
  (void)n_cvar;
  (void)derived;
  (void)lc;
  if (model_id >= 100) {
    // Generic (expression-generated) dfuns: x/c laid out node-major
    // (n_svar, n_node, n_modes, W); works for single- and multi-mode.
    // Compiled-in Layer 3 template <int W> kernels serve built-in ids first;
    // only when that table does not cover it (user-defined models added after
    // the build) does the runtime-injected library get a turn.
#ifdef CPH_HAVE_GEN_KERNELS_HPP
    if (cph::gen::dfun_gen_dispatch<W>(model_id, dx, x, node, mode, n_node,
                                       n_modes, c, p, n_parm, derived, lc))
      return;
#elif defined(CPH_HAVE_BUILTIN_GEN)
    if (::cph_builtin_dfun(model_id, dx, x, node, mode, n_node, n_modes,
                           c, p, n_parm, W))
      return;
#endif
    // Unbound low-level callers retain the enable_generic_dfuns default;
    // backend-created runtime subnets always supply their owning pointer.
    if (!generic_fn) generic_fn = cph_generic_fn;
    if (generic_fn != nullptr &&
        generic_fn(model_id, dx, x, node, mode, n_node, n_modes,
                   c, p, n_parm, W))
      return;
    // Neither table covered the id, so dx was never written: fail loudly.
    throw std::runtime_error("unknown generic model id " +
                             std::to_string(model_id));
  }
  switch (model_id) {
  case MOD_MPR: {
#ifdef CPH_HAVE_GEN_KERNELS_HPP
    dfun_mpr_legacy<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm,
                       n_cvar, lc);
    break;
#else
    throw std::runtime_error("unknown model id " + std::to_string(model_id));
#endif
  }
  case MOD_ZER1: dfun_zerlaut1<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, lc); break;
  case MOD_ZER2: dfun_zerlaut2<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, lc); break;
  case MOD_CRBL: dfun_crbl<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm); break;
  default: throw std::runtime_error("unknown model id " + std::to_string(model_id));
  }
}

template <int W>
CPH_NOINLINE static void clamp_dispatch(int model_id, float *x, int node, int n_node,
                                  int n_modes) {
  for (int j = 0; j < n_node; j++)
    for (int m = 0; m < n_modes; m++) {
      switch (model_id) {
      case MOD_MPR: clamp_mpr<W>(x, j, m, n_node, n_modes); break;
      default: break;
      }
    }
}

}  // namespace cph

#undef CPH_PI_F
#undef CPH_INLINE
