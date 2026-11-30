#pragma once
// Hand-written SIMD model dfuns, generic dfun dispatch, state clamping, and
// subnetwork container (`cph::subnet<W>`) for tvb cpp_hybrid.
//
// Pure C++17 header (no nanobind headers). Compiled into the single _core.cpp
// LTO translation unit.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cph_abi.hpp"
#include "cph_monitors.hpp"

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

// ---- subnetwork ------------------------------------------------------------
// voispec, KMonKind, KMonState, and kmon<W> live in cph_monitors.hpp.

template <int W> struct subnet {
  int n_node = 0, n_svar = 2, n_parm = 0, n_cvar = 1, n_modes = 1;
  int model_id = MOD_MPR;
  cph_generic_fn_t generic_fn = nullptr;  // owning runtime library, if bound
  int integ_id = -1;  // -1 = inherit simw::integ_id; 0 = euler, 1 = heun
  uint32_t K = 1;     // steps per master tick: dt == K * dt0 (multi-dt)
  float dt = 0.001f;  // this subnet's own integration step (float32 of dt_j)
  std::vector<float> x, dx, xi, dxi;  // (n_svar, n_node, n_modes, W)
  std::vector<float> c;               // (n_cvar, n_node, n_modes, W)
  std::vector<float> p;               // (n_node, n_parm, W)
  std::vector<float> buf;             // (n_svar, n_node, n_modes, H, W)
  std::vector<float> sv_lo, sv_hi;    // optional (n_svar,) state bounds
  std::vector<int> clamp_idx;         // optional clamped svar indices
  std::vector<float> clamp_val;       // (n_clamps, n_node, n_modes)
  uint32_t H = 0;

  void alloc(int n_node_, int n_svar_, int n_parm_, int n_cvar_, int model_id_,
             uint32_t H_, int n_modes_) {
    n_node = n_node_; n_svar = n_svar_; n_parm = n_parm_; n_cvar = n_cvar_;
    model_id = model_id_; H = H_; n_modes = n_modes_;
    x.assign((size_t)n_svar * n_node * n_modes * W, 0.f);
    dx.assign((size_t)n_svar * n_node * n_modes * W, 0.f);
    xi.assign((size_t)n_svar * n_node * n_modes * W, 0.f);
    dxi.assign((size_t)n_svar * n_node * n_modes * W, 0.f);
    const int c_slots = (model_id == MOD_MPR && n_cvar < 2) ? 2 : n_cvar;
    c.assign((size_t)c_slots * n_node * n_modes * W, 0.f);
    p.assign((size_t)n_node * n_parm * W, 0.f);
    buf.assign((size_t)n_svar * n_node * n_modes * H * W, 0.f);
    sv_lo.clear();
    sv_hi.clear();
    clamp_idx.clear();
    clamp_val.clear();
  }

  void apply_constraints(float *target) {
    clamp_dispatch<W>(model_id, target, 0, n_node, n_modes);
    if (sv_lo.size() == (size_t)n_svar && sv_hi.size() == (size_t)n_svar) {
      const size_t stride = (size_t)n_node * n_modes * W;
      for (int sv = 0; sv < n_svar; sv++) {
        const float lo = sv_lo[sv];
        const float hi = sv_hi[sv];
        const bool has_lo = std::isfinite(lo);
        const bool has_hi = std::isfinite(hi);
        if (!has_lo && !has_hi) continue;
        float *base = target + (size_t)sv * stride;
        for (size_t idx = 0; idx < stride; idx++) {
          float v = base[idx];
          if (has_lo && v < lo) v = lo;
          if (has_hi && v > hi) v = hi;
          base[idx] = v;
        }
      }
    }
    if (!clamp_idx.empty()) {
      for (size_t cpos = 0; cpos < clamp_idx.size(); cpos++) {
        const int sv = clamp_idx[cpos];
        for (int j = 0; j < n_node; j++) {
          for (int m = 0; m < n_modes; m++) {
            const float cv = clamp_val[
                (cpos * (size_t)n_node + (size_t)j) * (size_t)n_modes +
                (size_t)m];
            float *dst = target +
                (((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)n_modes +
                 (size_t)m) * W;
            for (int i = 0; i < W; i++) dst[i] = cv;
          }
        }
      }
    }
  }

  void push_state(int t) {
    // copy per-(svar,node,mode) rows into history slot t
    const size_t rows = (size_t)n_svar * n_node * n_modes;
    for (size_t row = 0; row < rows; row++) {
      const size_t svar = row / ((size_t)n_node * n_modes);
      const size_t rem = row % ((size_t)n_node * n_modes);
      const float *srcv = x.data() + row * W;
      float *dst = buf.data() +
          ((svar * (size_t)n_node * n_modes + rem) * H +
           ((uint32_t)t & (H - 1))) * W;
#pragma omp simd
      for (int i = 0; i < W; i++) dst[i] = srcv[i];
    }
  }

  void step_euler(float dt, const float *noise) {
    for (int j = 0; j < n_node; j++)
      for (int m = 0; m < n_modes; m++)
        dfun_dispatch<W>(model_id, dx.data(), x.data(), j, m, n_node, n_modes,
                         c.data(), p.data(), n_parm, n_cvar, generic_fn);
    const size_t n = x.size();
    if (noise) {
      // noise layout (n_svar, n_node, n_modes, W) for this step
#pragma omp simd
      for (size_t k = 0; k < n; k++)
        x[k] += dt * dx[k] + noise[k];
    } else {
#pragma omp simd
      for (size_t k = 0; k < n; k++) x[k] += dt * dx[k];
    }
    apply_constraints(x.data());
  }

  void step_heun(float dt, const float *noise) {
    for (int j = 0; j < n_node; j++)
      for (int m = 0; m < n_modes; m++)
        dfun_dispatch<W>(model_id, dx.data(), x.data(), j, m, n_node, n_modes,
                         c.data(), p.data(), n_parm, n_cvar, generic_fn);
    const size_t n = x.size();
    if (noise) {
#pragma omp simd
      for (size_t k = 0; k < n; k++) xi[k] = x[k] + dt * dx[k] + noise[k];
    } else {
#pragma omp simd
      for (size_t k = 0; k < n; k++) xi[k] = x[k] + dt * dx[k];
    }
    apply_constraints(xi.data());
    // coupling stays fixed across stages (OncePerStep schedule)
    for (int j = 0; j < n_node; j++)
      for (int m = 0; m < n_modes; m++)
        dfun_dispatch<W>(model_id, dxi.data(), xi.data(), j, m, n_node, n_modes,
                         c.data(), p.data(), n_parm, n_cvar, generic_fn);
    if (noise) {
#pragma omp simd
      for (size_t k = 0; k < n; k++)
        x[k] += dt * 0.5f * (dx[k] + dxi[k]) + noise[k];
    } else {
#pragma omp simd
      for (size_t k = 0; k < n; k++) x[k] += dt * 0.5f * (dx[k] + dxi[k]);
    }
    apply_constraints(x.data());
  }
};

}  // namespace cph

#undef CPH_PI_F
#undef CPH_INLINE
