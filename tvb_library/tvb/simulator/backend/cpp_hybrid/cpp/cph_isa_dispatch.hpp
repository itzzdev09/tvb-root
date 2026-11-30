#pragma once
// Baseline-safe runtime ISA dispatch for TVB cpp_hybrid v2 dfun kernels.
//
// Included by cph_runner.hpp and cph_sweep.hpp (compiled at universal SSE2
// baseline on portable x86_64 wheels, or native/NEON/WASM128 elsewhere).
// Under CPH_MULTI_ISA_X86, routes dfun evaluation to the separately compiled
// SSE4.2 or AVX2 translation unit via plain extern "C" symbols (zero COMDAT
// overlap) and throws std::runtime_error on SSE2-only x86_64 CPUs.

#include <cstddef>
#include <stdexcept>

#include "../cph_abi.hpp"
#include "../cph_dfuns.hpp"

#ifdef CPH_MULTI_ISA_X86
extern "C" {
int cph_dfun_dispatch_w1_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
int cph_dfun_dispatch_w4_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
int cph_dfun_dispatch_w8_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
int cph_dfun_dispatch_w16_sse42(int model_id, int n_node, int n_modes,
                                int n_parm, int n_svar, int n_cvar,
                                const float *x, const float *c, const float *p,
                                const float *derived, const float *lc, int n_lc,
                                float *dx);

int cph_dfun_dispatch_w1_avx2(int model_id, int n_node, int n_modes, int n_parm,
                              int n_svar, int n_cvar, const float *x,
                              const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx);
int cph_dfun_dispatch_w4_avx2(int model_id, int n_node, int n_modes, int n_parm,
                              int n_svar, int n_cvar, const float *x,
                              const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx);
int cph_dfun_dispatch_w8_avx2(int model_id, int n_node, int n_modes, int n_parm,
                              int n_svar, int n_cvar, const float *x,
                              const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx);
int cph_dfun_dispatch_w16_avx2(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
}
#endif

namespace cph {

inline IsaKind resolve_executor_isa() {
  const IsaKind isa = detect_isa();
#ifdef CPH_MULTI_ISA_X86
  if (isa == IsaKind::Sse2) {
    throw std::runtime_error(
        "cpp_hybrid requires SSE4.2 or AVX2 on x86_64; detected baseline SSE2 "
        "only");
  }
#endif
  return isa;
}

inline void require_supported_isa() { (void)resolve_executor_isa(); }

// Hot-path ISA dispatch using a pre-resolved IsaKind cached on runner
// construction (zero getenv/_dupenv_s/std::string allocations in the inner
// simulation loop).
template <int W>
inline int dispatch_dfun_isa_with_isa(IsaKind isa, int model_id, int n_node,
                                      int n_modes, int n_parm, int n_svar,
                                      int n_cvar, const float *x,
                                      const float *c, const float *p,
                                      const float *derived, const float *lc,
                                      int n_lc, float *dx) {
  (void)isa;
  (void)n_svar;
  (void)n_lc;
#ifdef CPH_MULTI_ISA_X86
  if (isa == IsaKind::Avx2) {
    if constexpr (W == 1) {
      return ::cph_dfun_dispatch_w1_avx2(model_id, n_node, n_modes, n_parm,
                                         n_svar, n_cvar, x, c, p, derived, lc,
                                         n_lc, dx);
    } else if constexpr (W == 4) {
      return ::cph_dfun_dispatch_w4_avx2(model_id, n_node, n_modes, n_parm,
                                         n_svar, n_cvar, x, c, p, derived, lc,
                                         n_lc, dx);
    } else if constexpr (W == 8) {
      return ::cph_dfun_dispatch_w8_avx2(model_id, n_node, n_modes, n_parm,
                                         n_svar, n_cvar, x, c, p, derived, lc,
                                         n_lc, dx);
    } else if constexpr (W == 16) {
      return ::cph_dfun_dispatch_w16_avx2(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    }
  } else if (isa == IsaKind::Sse42) {
    if constexpr (W == 1) {
      return ::cph_dfun_dispatch_w1_sse42(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    } else if constexpr (W == 4) {
      return ::cph_dfun_dispatch_w4_sse42(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    } else if constexpr (W == 8) {
      return ::cph_dfun_dispatch_w8_sse42(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    } else if constexpr (W == 16) {
      return ::cph_dfun_dispatch_w16_sse42(model_id, n_node, n_modes, n_parm,
                                           n_svar, n_cvar, x, c, p, derived, lc,
                                           n_lc, dx);
    }
  } else {
    throw std::runtime_error(
        "cpp_hybrid requires SSE4.2 or AVX2 on x86_64; detected baseline SSE2 "
        "only");
  }
#endif
  // Non-multi-ISA builds (ARM64 NEON, WASM32, editable -march=native) or
  // non-standard W not in {1, 4, 8, 16}: evaluate inline.
  if (model_id >= 100) {
#ifdef CPH_HAVE_GEN_KERNELS_HPP
    for (int j = 0; j < n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        if (!cph::gen::dfun_gen_dispatch<W>(model_id, dx, x, j, m, n_node,
                                            n_modes, c, p, n_parm, derived,
                                            lc)) {
          return 0;
        }
      }
    }
    return 1;
#else
    (void)n_node;
    (void)n_modes;
    (void)n_parm;
    (void)n_cvar;
    (void)x;
    (void)c;
    (void)p;
    (void)derived;
    (void)lc;
    (void)dx;
    return 0;
#endif
  }
  switch (model_id) {
    case MOD_MPR:
#ifdef CPH_HAVE_GEN_KERNELS_HPP
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_dispatch<W>(model_id, dx, x, j, m, n_node, n_modes, c, p, n_parm,
                           n_cvar, nullptr, derived, lc);
        }
      }
      return 1;
#else
      return 0;
#endif
    case MOD_ZER1:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut1<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case MOD_ZER2:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut2<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case MOD_CRBL:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_crbl<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm);
        }
      }
      return 1;
    default:
      return 0;
  }
}

template <int W>
inline int dispatch_dfun_isa(int model_id, int n_node, int n_modes, int n_parm,
                             int n_svar, int n_cvar, const float *x,
                             const float *c, const float *p,
                             const float *derived, const float *lc, int n_lc,
                             float *dx) {
  return dispatch_dfun_isa_with_isa<W>(resolve_executor_isa(), model_id, n_node,
                                       n_modes, n_parm, n_svar, n_cvar, x, c, p,
                                       derived, lc, n_lc, dx);
}

template <int W>
inline int eval_dfun_with_isa(IsaKind isa, int model_id, int n_node,
                              int n_modes, int n_parm, int n_svar, int n_cvar,
                              const float *x, const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx) {
  return dispatch_dfun_isa_with_isa<W>(isa, model_id, n_node, n_modes, n_parm,
                                       n_svar, n_cvar, x, c, p, derived, lc,
                                       n_lc, dx);
}

template <int W>
inline int eval_dfun(int model_id, int n_node, int n_modes, int n_parm,
                     int n_svar, int n_cvar, const float *x, const float *c,
                     const float *p, const float *derived, const float *lc,
                     int n_lc, float *dx) {
  return dispatch_dfun_isa<W>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

namespace ir {
using ::cph::cpp_executor_supported;
using ::cph::dispatch_dfun_isa;
using ::cph::dispatch_dfun_isa_with_isa;
using ::cph::eval_dfun;
using ::cph::eval_dfun_with_isa;
using ::cph::IsaKind;
using ::cph::require_supported_isa;
using ::cph::resolve_executor_isa;
}  // namespace ir

}  // namespace cph
