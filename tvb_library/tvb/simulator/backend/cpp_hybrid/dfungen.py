# -*- coding: utf-8 -*-
"""Expression-driven C++ dfun generator (v2) for the CppHybrid backend.

TVB models declare their derivatives as Python expression strings
(``state_variable_dfuns``) plus optional ``dfun_intermediates``,
``dfun_helpers`` and ``dfun_constants``.  This module translates those
expressions into per-model C++17 SIMD dfun kernels (``template <int W>``
kernels in ``namespace cph::gen`` plus optional ``extern "C"`` dispatchers and
metadata tables).  Code *emission* (``emit_sources``, ``emit_kernels_header``,
``emit_meta_cpp``) is deliberately separate from *compilation*: the package
build emits the sources once and compiles them into the nanobind extension,
while ``generate_lib`` keeps the runtime g++/ctypes fallback for user-defined
models.

``python -m tvb.simulator.backend.cpp_hybrid.dfungen --emit PATH`` (plus
optional ``--emit-kernels PATH`` and ``--emit-meta-cpp PATH``) is the CLI
entry point the build invokes.

This is NOT monolithic kernel generation: only per-model derivative
functions are emitted; all control flow (integration, coupling, monitors,
sweeps) stays in the prebuilt C++ core.
"""

import ast
import hashlib
import importlib
import inspect
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# precision allowlists & local-coupling wiring
# ---------------------------------------------------------------------------

#: Verified Precision Allowlist — models compiled with inner ``double`` math
#: (load/store ``float``) for numerical stability (stiff HH + Nernst logs).
_INNER_DOUBLE_MODELS = frozenset((
    "KIonEx",
))

#: Verified Precision Allowlist — models compiled with inner
#: ``CphComplex64`` (pure-``<cmath>`` complex double) math (Cardano branch cut).
#: Note: CoombesByrne and CoombesByrne2D are purely real float32.
_COMPLEX_DOUBLE_MODELS = frozenset((
    "EpileptorCodim3",
    "EpileptorCodim3SlowMod",
))

_HOPFIELD_STATIC_DFUNS = {
    "x": "(-x + Coupling_Term) / taux",
    "theta": "(-x + Coupling_Term) / taux",
}
_HOPFIELD_DYNAMIC_DFUNS = {
    "x": "(-x + Coupling_Term) / taux",
    "theta": "(-theta + Coupling_Term_theta) / tauT",
}


def _is_builtin_hopfield(name: str, svars, params, svd: dict) -> bool:
    """True for the stock dual-mode Hopfield model (static/dynamic threshold)."""
    if name != "Hopfield":
        return False
    if [str(s) for s in svars] != ["x", "theta"] or "dynamic" not in params:
        return False
    norm = {str(k): str(v).strip() for k, v in (svd or {}).items()}
    return norm in (_HOPFIELD_STATIC_DFUNS, _HOPFIELD_DYNAMIC_DFUNS)

#: Declarative local-coupling (surface ``lc``) wiring for the 17 dfungen stock
#: models that read ``local_coupling`` in their Python ``dfun``.  Each entry
#: specifies:
#:   - ``n_channels``: number of ``lc`` channels (1 or 2)
#:   - ``add_cvar``: ``{cvar_idx: expr}`` added to coupling term ``cvar_idx``
#:   - ``add_param``: ``{param_name: expr}`` added to parameter ``param_name``
#:   - ``post_add_dx``: ``{svar_name: expr}`` added to derivative of ``svar``
#:   - ``post_add_sin_lc0_svar``: ``svar_name`` receiving ``+ sin(lc_0)`` when
#:     ``lc != nullptr`` (zero cost when ``lc == nullptr``)
#:   - ``svar_subst``: ``{svar_name: {ident: replacement}}`` identifier
#:     substitution applied only while translating that state variable's dfun
_LOCAL_COUPLING_SPEC = {
    "Linear": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "Generic2dOscillator": {
        "n_channels": 1,
        "post_add_dx": {"V": "(d * tau * lc_0)"},
    },
    "Kuramoto": {
        "n_channels": 1,
        "post_add_sin_lc0_svar": "theta",
    },
    "SupHopf": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ReducedWongWang": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ReducedWongWangExcInh": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "DecoBalancedExcInh": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "WilsonCowan": {
        "n_channels": 2,
        "add_param": {"P": "(lc_0 + lc_1)", "Q": "(lc_0 + lc_1)"},
    },
    "JansenRit": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ZetterbergJansen": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "Epileptor": {
        "n_channels": 1,
        "add_param": {"Iext": "lc_0"},
    },
    "Epileptor2D": {
        "n_channels": 1,
        "add_param": {"Iext": "lc_0"},
    },
    "EpileptorRestingState": {
        "n_channels": 2,
        "add_param": {"Iext": "lc_0"},
        "post_add_dx": {"x_rs": "(d_rs * tau_rs * lc_1)"},
    },
    "KIonEx": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "LarterBreakspear": {
        "n_channels": 1,
        "svar_subst": {"V": {"QV": "(QV + lc_0)"}},
    },
    "ReducedSetFitzHughNagumo": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ReducedSetHindmarshRose": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
}

# ---------------------------------------------------------------------------
# expression translation
# ---------------------------------------------------------------------------

_FN_MAP_DOUBLE = {
    "sin": "sin", "cos": "cos", "tan": "tan", "exp": "exp", "log": "log",
    "log10": "log10", "sqrt": "sqrt", "tanh": "tanh", "sinh": "sinh",
    "cosh": "cosh", "atan": "atan", "asin": "asin", "acos": "acos",
    "abs": "fabs", "fabs": "fabs", "floor": "floor", "ceil": "ceil",
    "sign": "cph_sign", "minimum": "fmin", "maximum": "fmax",
    "pow": "cph_pow", "arctan": "atan", "arcsin": "asin", "arccos": "acos",
    "log1p": "log1p", "expm1": "expm1", "hypot": "hypot", "cbrt": "cbrt",
    "real": "cph_real", "imag": "cph_imag",
}

_FN_MAP_FLOAT = {
    "sin": "sinf", "cos": "cosf", "tan": "tanf", "exp": "expf", "log": "logf",
    "log10": "log10f", "sqrt": "sqrtf", "tanh": "tanhf", "sinh": "sinhf",
    "cosh": "coshf", "atan": "atanf", "asin": "asinf", "acos": "acosf",
    "abs": "fabsf", "fabs": "fabsf", "floor": "floorf", "ceil": "ceilf",
    "sign": "cph_signf", "minimum": "fminf", "maximum": "fmaxf",
    "pow": "cph_powf", "arctan": "atanf", "arcsin": "asinf", "arccos": "acosf",
    "log1p": "log1pf", "expm1": "expm1f", "hypot": "hypotf", "cbrt": "cbrtf",
    "real": "cph_real", "imag": "cph_imag",
}

_FN_MAP_COMPLEX = {
    "sin": "cph_csin", "cos": "cph_ccos", "tan": "cph_ctan", "exp": "cph_cexp",
    "log": "cph_clog", "log10": "cph_clog10", "sqrt": "cph_csqrt",
    "tanh": "cph_ctanh", "sinh": "cph_csinh", "cosh": "cph_ccosh",
    "atan": "cph_catan", "asin": "cph_casin", "acos": "cph_cacos",
    "abs": "cph_cabs", "fabs": "cph_cabs", "floor": "cph_floor_c",
    "ceil": "cph_ceil_c", "sign": "cph_sign_c", "minimum": "cph_fmin_c",
    "maximum": "cph_fmax_c", "pow": "cph_pow", "arctan": "cph_catan",
    "arcsin": "cph_casin", "arccos": "cph_cacos", "log1p": "cph_log1p_c",
    "expm1": "cph_expm1_c", "hypot": "cph_hypot_c", "cbrt": "cph_cbrt_c",
    "real": "cph_real", "imag": "cph_imag",
}

# Backwards-compatible alias
_FN_MAP = _FN_MAP_DOUBLE

_GEN_NAMESPACE_HELPERS = r"""
namespace cph::gen {

static constexpr float kPiF = 3.14159265358979323846f;
static constexpr double kPiD = 3.14159265358979323846;

// Internal POD complex-double using only <cmath> (avoids C++ standard-library
// complex templates and COMDAT/weak-symbol merging across multi-ISA TUs).
struct CphComplex64 {
  double re;
  double im;

  constexpr CphComplex64() : re(0.0), im(0.0) {}
  explicit constexpr CphComplex64(double r) : re(r), im(0.0) {}
  constexpr CphComplex64(double r, double i) : re(r), im(i) {}

  constexpr double real() const { return re; }
  constexpr double imag() const { return im; }

  constexpr CphComplex64 operator+() const { return *this; }
  constexpr CphComplex64 operator-() const { return {-re, -im}; }

  CphComplex64 &operator+=(const CphComplex64 &o) { re += o.re; im += o.im; return *this; }
  CphComplex64 &operator-=(const CphComplex64 &o) { re -= o.re; im -= o.im; return *this; }
  CphComplex64 &operator+=(double o) { re += o; return *this; }
  CphComplex64 &operator-=(double o) { re -= o; return *this; }
  CphComplex64 &operator*=(double o) { re *= o; im *= o; return *this; }
  CphComplex64 &operator/=(double o) { re /= o; im /= o; return *this; }
};

[[maybe_unused]] static inline constexpr CphComplex64 operator+(const CphComplex64 &a, const CphComplex64 &b) {
  return {a.re + b.re, a.im + b.im};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator+(const CphComplex64 &a, double b) {
  return {a.re + b, a.im};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator+(double a, const CphComplex64 &b) {
  return {a + b.re, b.im};
}

[[maybe_unused]] static inline constexpr CphComplex64 operator-(const CphComplex64 &a, const CphComplex64 &b) {
  return {a.re - b.re, a.im - b.im};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator-(const CphComplex64 &a, double b) {
  return {a.re - b, a.im};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator-(double a, const CphComplex64 &b) {
  return {a - b.re, -b.im};
}

[[maybe_unused]] static inline constexpr CphComplex64 operator*(const CphComplex64 &a, const CphComplex64 &b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator*(const CphComplex64 &a, double b) {
  return {a.re * b, a.im * b};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator*(double a, const CphComplex64 &b) {
  return {a * b.re, a * b.im};
}

[[maybe_unused]] static inline CphComplex64 operator/(const CphComplex64 &a, const CphComplex64 &b) {
  if (std::fabs(b.re) >= std::fabs(b.im)) {
    const double r = b.im / b.re;
    const double d = b.re + b.im * r;
    return {(a.re + a.im * r) / d, (a.im - a.re * r) / d};
  }
  const double r = b.re / b.im;
  const double d = b.im + b.re * r;
  return {(a.re * r + a.im) / d, (a.im * r - a.re) / d};
}
[[maybe_unused]] static inline constexpr CphComplex64 operator/(const CphComplex64 &a, double b) {
  return {a.re / b, a.im / b};
}
[[maybe_unused]] static inline CphComplex64 operator/(double a, const CphComplex64 &b) {
  return CphComplex64(a, 0.0) / b;
}

[[maybe_unused]] static inline double cph_creal(const CphComplex64 &v) { return v.re; }
[[maybe_unused]] static inline double cph_creal(double v) { return v; }
[[maybe_unused]] static inline double cph_cimag(const CphComplex64 &v) { return v.im; }
[[maybe_unused]] static inline double cph_cimag(double) { return 0.0; }

[[maybe_unused]] static inline double cph_cabs(const CphComplex64 &v) {
  return std::hypot(v.re, v.im);
}
[[maybe_unused]] static inline double cph_cabs(double v) { return std::fabs(v); }

[[maybe_unused]] static inline double cph_carg(const CphComplex64 &v) {
  return std::atan2(v.im, v.re);
}
[[maybe_unused]] static inline double cph_carg(double v) {
  return std::atan2(0.0, v);
}

[[maybe_unused]] static inline CphComplex64 cph_csqrt(const CphComplex64 &z) {
  if (z.im == 0.0) {
    if (z.re >= 0.0) return {std::sqrt(z.re), 0.0};
    return {0.0, std::sqrt(-z.re)};
  }
  const double r = std::hypot(z.re, z.im);
  if (z.re >= 0.0) {
    const double u = std::sqrt(0.5 * (r + z.re));
    return {u, z.im / (2.0 * u)};
  }
  double v = std::sqrt(0.5 * (r - z.re));
  if (z.im < 0.0) v = -v;
  return {z.im / (2.0 * v), v};
}
[[maybe_unused]] static inline CphComplex64 cph_csqrt(double x) {
  return cph_csqrt(CphComplex64(x, 0.0));
}

[[maybe_unused]] static inline CphComplex64 cph_cexp(const CphComplex64 &z) {
  const double er = std::exp(z.re);
  return {er * std::cos(z.im), er * std::sin(z.im)};
}
[[maybe_unused]] static inline CphComplex64 cph_cexp(double x) {
  return {std::exp(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_clog(const CphComplex64 &z) {
  return {std::log(std::hypot(z.re, z.im)), std::atan2(z.im, z.re)};
}
[[maybe_unused]] static inline CphComplex64 cph_clog(double x) {
  return cph_clog(CphComplex64(x, 0.0));
}

[[maybe_unused]] static inline CphComplex64 cph_clog10(const CphComplex64 &z) {
  constexpr double kInvLn10 = 0.434294481903251827651128918916605082;
  const CphComplex64 l = cph_clog(z);
  return {l.re * kInvLn10, l.im * kInvLn10};
}
[[maybe_unused]] static inline CphComplex64 cph_clog10(double x) {
  return cph_clog10(CphComplex64(x, 0.0));
}

[[maybe_unused]] static inline CphComplex64 cph_cpow(CphComplex64 b, double e) {
  if (b.im == 0.0) b.im = 0.0;
  if (b.re == 0.0 && b.im == 0.0) {
    if (e == 0.0) return {1.0, 0.0};
    if (e > 0.0) return {0.0, 0.0};
  }
  const double r = std::hypot(b.re, b.im);
  const double th = std::atan2(b.im, b.re);
  const double rn = std::pow(r, e);
  const double ang = th * e;
  return {rn * std::cos(ang), rn * std::sin(ang)};
}
[[maybe_unused]] static inline CphComplex64 cph_cpow(CphComplex64 b, const CphComplex64 &e) {
  if (b.im == 0.0) b.im = 0.0;
  if (e.im == 0.0) return cph_cpow(b, e.re);
  if (b.re == 0.0 && b.im == 0.0) {
    if (e.re > 0.0) return {0.0, 0.0};
  }
  return cph_cexp(e * cph_clog(b));
}
[[maybe_unused]] static inline CphComplex64 cph_cpow(double b, const CphComplex64 &e) {
  return cph_cpow(CphComplex64(b, 0.0), e);
}

[[maybe_unused]] static inline CphComplex64 cph_csin(const CphComplex64 &z) {
  return {std::sin(z.re) * std::cosh(z.im), std::cos(z.re) * std::sinh(z.im)};
}
[[maybe_unused]] static inline CphComplex64 cph_csin(double x) {
  return {std::sin(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_ccos(const CphComplex64 &z) {
  return {std::cos(z.re) * std::cosh(z.im), -std::sin(z.re) * std::sinh(z.im)};
}
[[maybe_unused]] static inline CphComplex64 cph_ccos(double x) {
  return {std::cos(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_ctan(const CphComplex64 &z) {
  return cph_csin(z) / cph_ccos(z);
}
[[maybe_unused]] static inline CphComplex64 cph_ctan(double x) {
  return {std::tan(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_csinh(const CphComplex64 &z) {
  return {std::sinh(z.re) * std::cos(z.im), std::cosh(z.re) * std::sin(z.im)};
}
[[maybe_unused]] static inline CphComplex64 cph_csinh(double x) {
  return {std::sinh(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_ccosh(const CphComplex64 &z) {
  return {std::cosh(z.re) * std::cos(z.im), std::sinh(z.re) * std::sin(z.im)};
}
[[maybe_unused]] static inline CphComplex64 cph_ccosh(double x) {
  return {std::cosh(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_ctanh(const CphComplex64 &z) {
  return cph_csinh(z) / cph_ccosh(z);
}
[[maybe_unused]] static inline CphComplex64 cph_ctanh(double x) {
  return {std::tanh(x), 0.0};
}

[[maybe_unused]] static inline CphComplex64 cph_casin(const CphComplex64 &z) {
  const CphComplex64 iz(-z.im, z.re);
  const CphComplex64 w = cph_clog(iz + cph_csqrt(1.0 - z * z));
  return {w.im, -w.re};
}
[[maybe_unused]] static inline CphComplex64 cph_casin(double x) {
  return cph_casin(CphComplex64(x, 0.0));
}

[[maybe_unused]] static inline CphComplex64 cph_cacos(const CphComplex64 &z) {
  const CphComplex64 s = cph_casin(z);
  return {0.5 * kPiD - s.re, -s.im};
}
[[maybe_unused]] static inline CphComplex64 cph_cacos(double x) {
  return cph_cacos(CphComplex64(x, 0.0));
}

[[maybe_unused]] static inline CphComplex64 cph_catan(const CphComplex64 &z) {
  const CphComplex64 num(z.re, 1.0 + z.im);
  const CphComplex64 den(-z.re, 1.0 - z.im);
  const CphComplex64 l = cph_clog(num / den);
  return {-0.5 * l.im, 0.5 * l.re};
}
[[maybe_unused]] static inline CphComplex64 cph_catan(double x) {
  return {std::atan(x), 0.0};
}

[[maybe_unused]] static inline bool cph_bool(bool v) { return v; }
[[maybe_unused]] static inline bool cph_bool(float v) { return v != 0.0f; }
[[maybe_unused]] static inline bool cph_bool(double v) { return v != 0.0; }
[[maybe_unused]] static inline bool cph_bool(const CphComplex64 &v) {
  return v.re != 0.0 || v.im != 0.0;
}

[[maybe_unused]] static inline float cph_real(float v) { return v; }
[[maybe_unused]] static inline double cph_real(double v) { return v; }
[[maybe_unused]] static inline double cph_real(bool v) { return v ? 1.0 : 0.0; }
[[maybe_unused]] static inline double cph_real(const CphComplex64 &v) { return v.re; }

[[maybe_unused]] static inline float cph_imag(float) { return 0.0f; }
[[maybe_unused]] static inline double cph_imag(double) { return 0.0; }
[[maybe_unused]] static inline double cph_imag(const CphComplex64 &v) { return v.im; }

[[maybe_unused]] static inline CphComplex64 cplx(double v) { return {v, 0.0}; }
[[maybe_unused]] static inline CphComplex64 cplx(float v) { return {(double)v, 0.0}; }
[[maybe_unused]] static inline CphComplex64 cplx(bool v) { return {v ? 1.0 : 0.0, 0.0}; }
[[maybe_unused]] static inline CphComplex64 cplx(const CphComplex64 &v) { return v; }

[[maybe_unused]] static inline CphComplex64 cph_sel_c(
    bool cond, const CphComplex64 &a, const CphComplex64 &b) {
  return cond ? a : b;
}

[[maybe_unused]] static inline float cph_signf(float v) {
  if (std::isnan(v)) return v;
  return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
}
[[maybe_unused]] static inline double cph_sign(double v) {
  if (std::isnan(v)) return v;
  return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
}
[[maybe_unused]] static inline double cph_sign_c(const CphComplex64 &v) {
  return cph_sign(v.re);
}
[[maybe_unused]] static inline double cph_sign_c(double v) { return cph_sign(v); }

[[maybe_unused]] static inline double cph_floor_c(const CphComplex64 &v) {
  return std::floor(v.re);
}
[[maybe_unused]] static inline double cph_floor_c(double v) { return std::floor(v); }

[[maybe_unused]] static inline double cph_ceil_c(const CphComplex64 &v) {
  return std::ceil(v.re);
}
[[maybe_unused]] static inline double cph_ceil_c(double v) { return std::ceil(v); }

[[maybe_unused]] static inline double cph_fmin_c(const CphComplex64 &a,
                                                 const CphComplex64 &b) {
  return std::fmin(a.re, b.re);
}
[[maybe_unused]] static inline double cph_fmin_c(double a, double b) { return std::fmin(a, b); }

[[maybe_unused]] static inline double cph_fmax_c(const CphComplex64 &a,
                                                 const CphComplex64 &b) {
  return std::fmax(a.re, b.re);
}
[[maybe_unused]] static inline double cph_fmax_c(double a, double b) { return std::fmax(a, b); }

[[maybe_unused]] static inline double cph_log1p_c(const CphComplex64 &v) {
  return std::log1p(v.re);
}
[[maybe_unused]] static inline double cph_log1p_c(double v) { return std::log1p(v); }

[[maybe_unused]] static inline double cph_expm1_c(const CphComplex64 &v) {
  return std::expm1(v.re);
}
[[maybe_unused]] static inline double cph_expm1_c(double v) { return std::expm1(v); }

[[maybe_unused]] static inline double cph_cbrt_c(const CphComplex64 &v) {
  return std::cbrt(v.re);
}
[[maybe_unused]] static inline double cph_cbrt_c(double v) { return std::cbrt(v); }

[[maybe_unused]] static inline double cph_hypot_c(const CphComplex64 &a,
                                                  const CphComplex64 &b) {
  return std::hypot(a.re, b.re);
}
[[maybe_unused]] static inline double cph_hypot_c(double a, double b) { return std::hypot(a, b); }

template <typename T>
[[maybe_unused]] static inline T cph_sq(T x) { return x * x; }

template <typename T>
[[maybe_unused]] static inline T cph_cb(T x) { return x * x * x; }

template <typename T>
[[maybe_unused]] static inline T cph_p4(T x) { T x2 = x * x; return x2 * x2; }

template <typename T>
[[maybe_unused]] static inline T cph_p5(T x) { T x2 = x * x; return x2 * x2 * x; }

template <typename T>
[[maybe_unused]] static inline T cph_p6(T x) { T x2 = x * x; return x2 * x2 * x2; }

template <typename T>
[[maybe_unused]] static inline T cph_p7(T x) { T x2 = x * x; T x4 = x2 * x2; return x4 * x2 * x; }

template <typename T>
[[maybe_unused]] static inline T cph_p8(T x) { T x2 = x * x; T x4 = x2 * x2; return x4 * x4; }

template <typename T>
[[maybe_unused]] static inline T cph_inv(T x) { return T(1.0) / x; }

template <typename T>
[[maybe_unused]] static inline T cph_inv_sq(T x) { return T(1.0) / (x * x); }

[[maybe_unused]] static inline float cph_powf(float b, float e) {
  return powf(b, e);
}
[[maybe_unused]] static inline double cph_pow(double b, double e) {
  return std::pow(b, e);
}
[[maybe_unused]] static inline CphComplex64 cph_pow(CphComplex64 b, double e) {
  return cph_cpow(b, e);
}
[[maybe_unused]] static inline CphComplex64 cph_pow(double b, const CphComplex64 &e) {
  return cph_cpow(b, e);
}
[[maybe_unused]] static inline CphComplex64 cph_pow(CphComplex64 b,
                                                    const CphComplex64 &e) {
  return cph_cpow(b, e);
}

[[maybe_unused]] static inline float cph_py_mod(float a, float b) {
  float r = fmodf(a, b);
  if (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;
  return r;
}
[[maybe_unused]] static inline double cph_py_mod(double a, double b) {
  double r = fmod(a, b);
  if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
  return r;
}

}  // namespace cph::gen
"""

_PRELUDE = r"""
#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* The prebuilt extension is compiled with -fvisibility=hidden, which would
 * keep the entry points below out of the module's dynamic symbol table.
 * Default visibility keeps them inspectable (nm -D) and callable from the
 * core TU.  MSVC has no visibility attributes; there the symbols only need to
 * be reachable inside the module, so the macro expands to nothing. */
#if defined(_MSC_VER) || defined(__CYGWIN__)
#define CPH_GEN_EXPORT
#else
#define CPH_GEN_EXPORT __attribute__((visibility("default")))
#endif
""" + _GEN_NAMESPACE_HELPERS

_KERNELS_HEADER_PRELUDE = r"""#pragma once
// Generated by tvb.simulator.backend.cpp_hybrid.dfungen -- do not edit.
// Layer 3 header-only template <int W> SIMD dfun kernels in namespace cph::gen.
// Safe to #include into multiple ISA TUs (SSE4.2 / AVX2 / NEON / core) under
// -fno-lto with zero ODR conflicts (all helpers and kernels are static inline).

#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#ifndef CPH_ISA_ISOLATED_TU
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#endif
""" + _GEN_NAMESPACE_HELPERS

_GENERATED_BANNER = ("// Generated by tvb.simulator.backend.cpp_hybrid.dfungen "
                     "-- do not edit.")


def _fmt_scalar(value, precision: str) -> str:
    """Format a Python numeric constant as a C++ float or double literal."""
    v = float(value)
    if math.isnan(v):
        return "NAN"
    if math.isinf(v):
        return "-INFINITY" if v < 0 else "INFINITY"
    lit = repr(v)
    if precision == "float":
        return f"{lit}f"
    return lit


def _const_int_exponent(node):
    """Return integer exponent if *node* is a compile-time integer constant."""
    if (isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        v = float(node.value)
        if math.isfinite(v) and v.is_integer():
            return int(v)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_int_exponent(node.operand)
        return (-inner) if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_int_exponent(node.operand)
    if isinstance(node, ast.Call) and len(node.args) == 1:
        fname = (node.func.id if isinstance(node.func, ast.Name)
                 else (node.func.attr if isinstance(node.func, ast.Attribute)
                       else None))
        if fname in ("float32", "float64", "float"):
            return _const_int_exponent(node.args[0])
    return None


def _is_const_one(node) -> bool:
    """Return True if *node* is the scalar constant 1 / 1.0 / float32(1.0)."""
    return _const_int_exponent(node) == 1


def _extract_exp_arg(node):
    """If *node* is ``exp(u)`` / ``math.exp(u)`` / ``np.exp(u)``, return ``u``."""
    if isinstance(node, ast.Call) and len(node.args) == 1:
        if isinstance(node.func, ast.Name) and node.func.id == "exp":
            return node.args[0]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "exp":
            base = node.func.value
            if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy"):
                return node.args[0]
    return None


def _expr_uses_complex(expr: str) -> bool:
    """Fast AST pre-scan: True if *expr* contains complex literals or ops."""
    expr = str(expr).replace("_{m}", "_m").strip()
    if not expr:
        return False
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, complex):
            return True
        if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
            return True
        if isinstance(node, ast.Call):
            fname = (node.func.id if isinstance(node.func, ast.Name)
                     else (node.func.attr if isinstance(node.func, ast.Attribute)
                           else None))
            if fname in ("complex", "real", "imag"):
                return True
    return False


_POW_STRENGTH_FN = {
    2: "cph_sq",
    3: "cph_cb",
    4: "cph_p4",
    5: "cph_p5",
    6: "cph_p6",
    7: "cph_p7",
    8: "cph_p8",
    -1: "cph_inv",
    -2: "cph_inv_sq",
}


class Expr2Cpp(ast.NodeVisitor):
    def __init__(self, names, ctx, helpers=(), allow_mode=False,
                 precision="double", helper_map=None, name_subst=None):
        self.names = names          # known identifiers
        self.ctx = ctx              # 'complex', 'uses_py_mod', etc.
        self.helpers = set(helpers)
        self.helper_map = dict(helper_map) if helper_map else {}
        self.allow_mode = allow_mode
        self.precision = precision  # "float", "double", or "complex"
        self.name_subst = dict(name_subst) if name_subst else {}
        if precision == "float":
            self.fn_map = _FN_MAP_FLOAT
        elif precision == "complex":
            self.fn_map = _FN_MAP_COMPLEX
        else:
            self.fn_map = _FN_MAP_DOUBLE
        self.out = []

    def __call__(self, node):
        self.out.append(self.visit(node))
        return self.out[-1]

    def _is_complex(self) -> bool:
        return self.precision == "complex" or bool(self.ctx.get("complex"))

    def visit_Name(self, node):
        n = node.id
        if n in self.name_subst:
            return self.name_subst[n]
        if n in self.names:
            return n
        if self.allow_mode and n.endswith("_m"):
            base = n[:-2]
            if base in self.name_subst:
                return self.name_subst[base]
            if base in self.names:
                return base
        raise ValueError(f"unknown identifier {n!r}")

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, complex):
            self.ctx["complex"] = True
            return f"CphComplex64({float(v.real)!r}, {float(v.imag)!r})"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return _fmt_scalar(v, self.precision)
        raise ValueError(f"unsupported constant {v!r}")

    def visit_BinOp(self, node):
        op = type(node.op)
        if op is ast.Pow:
            l = self.visit(node.left)
            exp_int = _const_int_exponent(node.right)
            if exp_int is not None:
                if exp_int == 0:
                    return _fmt_scalar(1.0, self.precision)
                if exp_int == 1:
                    return f"({l})"
                fn = _POW_STRENGTH_FN.get(exp_int)
                if fn is not None:
                    return f"{fn}({l})"
            r = self.visit(node.right)
            self.ctx["complex_maybe"] = True
            if self.precision == "float":
                return f"cph_powf({l}, {r})"
            return f"cph_pow({l}, {r})"

        if op is ast.Sub and not self._is_complex():
            # Numerically stable 1.0 - exp(u) -> -expm1f(u) / -expm1(u)
            # avoids catastrophic cancellation in RWW / DecoBalancedExcInh
            # near a * x == b.
            if _is_const_one(node.left):
                exp_arg = _extract_exp_arg(node.right)
                if exp_arg is not None:
                    u = self.visit(exp_arg)
                    if self.precision == "float":
                        return f"(-expm1f({u}))"
                    return f"(-expm1({u}))"

        if op in (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift):
            raise ValueError(
                f"Bitwise operator {op.__name__} is unsupported in dfun "
                "expressions; use logical 'and'/'or' or where(cond, a, b) "
                "instead"
            )
        l, r = self.visit(node.left), self.visit(node.right)
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(op)
        if op is ast.Mod:
            if self._is_complex():
                raise ValueError(
                    "modulo is not supported for complex-valued models "
                    "(Python's complex type has no % operator)")
            # Python's % is floor-division remainder (sign of the divisor);
            # C's fmod truncates toward zero.
            self.ctx["uses_py_mod"] = True
            return f"cph_py_mod({l}, {r})"
        if sym is None:
            raise ValueError(f"unsupported binop {op}")
        return f"({l} {sym} {r})"

    def visit_UnaryOp(self, node):
        v = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return f"(-{v})"
        if isinstance(node.op, ast.UAdd):
            return f"(+{v})"
        if isinstance(node.op, ast.Not):
            return f"(!cph_bool({v}))"
        raise ValueError("unsupported unaryop")

    def visit_Compare(self, node):
        l = self.visit(node.left)
        out = None
        use_real = self._is_complex()
        for op, comp in zip(node.ops, node.comparators):
            r = self.visit(comp)
            sym = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=",
                   ast.Eq: "==", ast.NotEq: "!=", ast.In: "==",
                   ast.NotIn: "!="}.get(type(op))
            if sym is None:
                raise ValueError(f"unsupported cmp {op}")
            if use_real:
                expr = f"(cph_real({l}) {sym} cph_real({r}))"
            else:
                expr = f"({l} {sym} {r})"
            out = expr if out is None else f"(({out}) && ({expr}))"
            l = r
        return out

    def visit_BoolOp(self, node):
        sym = "&&" if isinstance(node.op, ast.And) else "||"
        parts = [f"cph_bool({self.visit(v)})" for v in node.values]
        return "(" + f" {sym} ".join(parts) + ")"

    def visit_Call(self, node):
        fname = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = node.func.attr
        if fname == "float32":  # nb.float32 / np.float32 casts
            inner = self.visit(node.args[0])
            if self.precision == "float":
                return f"(float)({inner})"
            if self._is_complex():
                return f"(double)cph_real({inner})"
            return f"(double)({inner})"
        if fname in ("float64", "float"):
            inner = self.visit(node.args[0])
            if self.precision == "float":
                return f"(float)({inner})"
            if self._is_complex():
                return f"(double)cph_real({inner})"
            return f"(double)({inner})"
        if fname == "complex":
            self.ctx["complex"] = True
            if len(node.args) == 1:
                return f"cplx({self.visit(node.args[0])})"
            if len(node.args) == 2:
                a, b = self.visit(node.args[0]), self.visit(node.args[1])
                return f"CphComplex64(cph_real({a}), cph_real({b}))"
        if fname in self.helpers:
            args = ", ".join(self.visit(a) for a in node.args)
            emitted = self.helper_map.get(fname, fname)
            return f"{emitted}({args})"
        if fname in self.fn_map:
            args = ", ".join(self.visit(a) for a in node.args)
            return f"{self.fn_map[fname]}({args})"
        if fname == "where":
            c, a, b = (self.visit(x) for x in node.args)
            if self._is_complex():
                return f"cph_sel_c(cph_bool({c}), cplx({a}), cplx({b}))"
            return f"(cph_bool({c}) ? ({a}) : ({b}))"
        raise ValueError(f"unsupported function {fname!r}")

    def visit_Attribute(self, node):
        # math.pi / np.pi etc.
        base = node.value
        if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy"):
            if node.attr == "pi":
                return "kPiF" if self.precision == "float" else "kPiD"
            if node.attr in self.fn_map:
                return self.fn_map[node.attr]
            raise ValueError(f"unsupported {base.id}.{node.attr}")
        v = self.visit(node.value)
        if node.attr == "real":
            self.ctx["complex"] = True
            return f"cph_real({v})"
        if node.attr == "imag":
            self.ctx["complex"] = True
            return f"cph_imag({v})"
        raise ValueError(f"unsupported attribute {node.attr!r}")

    def visit_IfExp(self, node):
        t = self.visit(node.test)
        b = self.visit(node.body)
        o = self.visit(node.orelse)
        if self._is_complex():
            return f"cph_sel_c(cph_bool({t}), cplx({b}), cplx({o}))"
        return f"(cph_bool({t}) ? ({b}) : ({o}))"

    def visit_Subscript(self, node):
        # Only constant integer index 0 (e.g. param[0]) is supported on scalars.
        slc = node.slice
        if hasattr(ast, "Index") and isinstance(slc, ast.Index):  # Python 3.8
            slc = slc.value
        if (isinstance(slc, ast.Constant)
                and isinstance(slc.value, int)
                and not isinstance(slc.value, bool)
                and slc.value == 0):
            return self.visit(node.value)
        raise ValueError(
            f"Unsupported non-zero subscript {ast.dump(node.slice)} in dfun "
            "expression; only constant integer index 0 is supported"
        )

    def visit_List(self, node):
        raise ValueError("lists unsupported in dfun expressions")


def cph_pow(l, r):
    return f"cph_pow({l}, {r})"


def translate(expr, names, ctx, helpers=(), allow_mode=False,
              precision="double", helper_map=None, name_subst=None):
    expr = expr.replace("_{m}", "_m")  # reduced-set subscripts
    tree = ast.parse(expr.strip(), mode="eval")
    return Expr2Cpp(
        names, ctx, helpers, allow_mode=allow_mode, precision=precision,
        helper_map=helper_map, name_subst=name_subst,
    )(tree.body)


# ---------------------------------------------------------------------------
# derived data packing & dfun fingerprinting
# ---------------------------------------------------------------------------

def _plain_value(value):
    """Recursively convert a value into JSON-native, deterministic form.

    Numpy scalars/arrays are the only exotic types the fingerprinted
    attributes carry; everything else is str/number/bool/None, lists, tuples
    or dicts.  Conversion is deterministic for the same content:
    ``ndarray.tolist()`` yields native floats (float32 widened to float64 in
    a fixed way), tuples become lists (JSON has no tuples), and dict keys are
    sorted at serialization time.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, tuple):
        return [_plain_value(v) for v in value]
    if isinstance(value, list):
        return [_plain_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain_value(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"cannot canonicalize {type(value).__name__} value {value!r}")


def _model_parm_list(model) -> list:
    """Canonical ordered parameter list for ``model``.

    TVB's ``Model.global_parameter_names`` and
    ``Model.spatial_parameter_names`` partition ``model.parameter_names`` by
    runtime array size (``size == 1`` vs ``size != 1``).  Using
    ``model.parameter_names`` when it matches that union keeps both the
    emitted ``parr`` slot order and ``model_dfun_signature`` invariant when a
    parameter changes between scalar and per-node spatial array.

    Also handles models whose ``parameter_names`` include plain Python
    ``bool``/``int`` scalar traits (which lack ``.size``).
    """
    raw_names = getattr(model, "parameter_names", None)
    try:
        globals_ = list(model.global_parameter_names)
        spatial = list(model.spatial_parameter_names)
        combined = globals_ + spatial
    except AttributeError:
        combined = [str(p) for p in (raw_names or [])]
    if raw_names is not None:
        parm_names = [str(p) for p in raw_names]
        if len(parm_names) == len(combined) and set(parm_names) == set(combined):
            return parm_names
    return combined


def _derived_field_spec(model):
    """Return ``(derived_fields, derived_size)`` for ``model``.

    For ``dfun_mode == "combined"`` models (``ReducedSetFitzHughNagumo``,
    ``ReducedSetHindmarshRose``), ``derived_fields`` is a deterministically
    sorted list of ``(name, shape, offset, size)`` tuples covering every
    non-None attribute in ``derived_matrix_names``, and ``derived_size`` is
    the total float32 element count.  For all other models, returns ``([], 0)``.
    """
    if getattr(model, "dfun_mode", None) != "combined":
        return [], 0
    dm_names = sorted(str(n) for n in getattr(model, "derived_matrix_names", []))
    fields = []
    offset = 0
    for dn in dm_names:
        arr = getattr(model, dn, None)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float32)
        size = int(a.size)
        shape = tuple(int(s) for s in a.shape)
        fields.append((dn, shape, offset, size))
        offset += size
    return fields, offset


def pack_derived_data(model) -> np.ndarray:
    """Pack a configured model's runtime derived arrays into a contiguous 1D
    ``float32`` array matching the exact offsets in ``derived_fields``.

    Returns an empty ``float32`` array for models without runtime derived data.
    For multi-lane ``W > 1`` sweeps, callers lay out lane ``i`` at
    ``derived[offset * W + i]`` (shape ``(derived_size, W)`` in C order).
    """
    fields, total = _derived_field_spec(model)
    if total == 0:
        return np.empty((0,), dtype=np.float32)
    out = np.empty((total,), dtype=np.float32)
    for dn, _shape, offset, size in fields:
        arr = np.asarray(getattr(model, dn), dtype=np.float32).ravel()
        out[offset:offset + size] = arr
    return out


def _cls_or_inst_attr(obj, attr, default=None):
    """Read *attr* from a Model class (unwrapping neotraits ``.default``) or
    from a configured Model instance."""
    val = getattr(obj, attr, default)
    if isinstance(obj, type) and val is not None and hasattr(val, "default"):
        val = val.default
    return default if val is None else val


def _detect_precision(name: str, svars_dfuns: dict, intermediates, helpers) -> str:
    """Select kernel arithmetic precision: ``'complex'``, ``'double'``, or ``'float'``."""
    if name in _COMPLEX_DOUBLE_MODELS:
        return "complex"
    for _iname, iexpr in (intermediates or ()):
        if _expr_uses_complex(iexpr):
            return "complex"
    for expr in (svars_dfuns or {}).values():
        if _expr_uses_complex(expr):
            return "complex"
    for _hname, _hargs, hexpr in (helpers or ()):
        if _expr_uses_complex(hexpr):
            return "complex"
    if name in _INNER_DOUBLE_MODELS:
        return "double"
    return "float"


def _local_coupling_spec(name: str) -> dict:
    """Return the local-coupling specification dict for model class *name*."""
    return _LOCAL_COUPLING_SPEC.get(name, {})


def _model_precision(model) -> str:
    """Determine arithmetic precision mode for a Model class or instance."""
    name = model.__name__ if isinstance(model, type) else type(model).__name__
    svd = dict(_cls_or_inst_attr(model, "state_variable_dfuns", None) or {})
    inter = list(_cls_or_inst_attr(model, "dfun_intermediates", None) or [])
    helpers = list(_cls_or_inst_attr(model, "dfun_helpers", None) or [])
    return _detect_precision(name, svd, inter, helpers)


def kernel_def_fingerprint(model_cls) -> str:
    """SHA-256 fingerprint of a model class's C++ kernel definition/schema.

    Accepts either a ``Model`` subclass or a configured ``Model`` instance.
    Independent of runtime instance parameter values, spatial sizing, and
    runtime derived-matrix data: two instances of the same model class with
    different parameter values share the exact same ``kernel_def_fingerprint``
    (so they reuse the same compiled C++ kernel).
    """
    is_cls = isinstance(model_cls, type)
    name = model_cls.__name__ if is_cls else type(model_cls).__name__

    def _norm_expr(expr):
        return str(expr).replace("_{m}", "_m")

    def _const(val):
        arr = np.asarray(val)
        if arr.size != 1:
            raise TypeError(f"{name}: non-scalar dfun constant {val!r}")
        return float(arr.ravel()[0])

    dfun_mode = _cls_or_inst_attr(model_cls, "dfun_mode", None)
    is_combined = dfun_mode == "combined"

    if is_cls:
        raw_params = _cls_or_inst_attr(model_cls, "parameter_names", None)
        if raw_params is not None:
            parm_names = [str(p) for p in raw_params]
        else:
            tmp = model_cls()
            tmp.configure()
            parm_names = _model_parm_list(tmp)
    else:
        parm_names = _model_parm_list(model_cls)

    svars = list(_cls_or_inst_attr(model_cls, "state_variables", ()))
    cvars = list(_cls_or_inst_attr(model_cls, "coupling_terms", ()) or ())
    svd = dict(_cls_or_inst_attr(model_cls, "state_variable_dfuns", None) or {})
    if _is_builtin_hopfield(name, svars, parm_names, svd):
        cvars = ["Coupling_Term", "Coupling_Term_theta"]
        svd = dict(_HOPFIELD_DYNAMIC_DFUNS)
    inter = list(_cls_or_inst_attr(model_cls, "dfun_intermediates", None) or [])
    helpers = list(_cls_or_inst_attr(model_cls, "dfun_helpers", None) or [])
    constants = dict(_cls_or_inst_attr(model_cls, "dfun_constants", None) or {})

    dm_names = (sorted(str(n) for n in _cls_or_inst_attr(model_cls, "derived_matrix_names", ()))
                if is_combined else [])
    dm_ops = (list(_cls_or_inst_attr(model_cls, "derived_matrix_ops", ()))
              if is_combined else [])

    precision = _detect_precision(name, svd, inter, helpers)
    lc_spec = _local_coupling_spec(name)

    payload = {
        "state_variables": svars,
        "coupling_terms": cvars,
        "state_variable_dfuns": {str(k): _norm_expr(v) for k, v in svd.items()},
        "dfun_intermediates": [[_norm_expr(x) for x in item] for item in inter],
        "dfun_helpers": [[_norm_expr(x) for x in h] for h in helpers],
        "dfun_constants": {str(k): _const(v) for k, v in constants.items()},
        "parameter_names": parm_names,
        "dfun_mode": dfun_mode,
        "derived_matrix_names": dm_names,
        "derived_matrix_ops": dm_ops,
        "precision": precision,
        "n_lc_channels": int(lc_spec.get("n_channels", 0)),
    }
    canonical = json.dumps(_plain_value(payload), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def configured_instance_fingerprint(model) -> str:
    """SHA-256 fingerprint of a configured model instance's runtime state.

    Captures ``kernel_def_fingerprint(model)`` plus all runtime parameter
    values (global and spatial), mode/structural flags, ``cvar``/``stvar``
    indices, and runtime derived arrays (``pack_derived_data(model)``).
    """
    parm_names = _model_parm_list(model)
    parm_values = {}
    for p in parm_names:
        val = getattr(model, p, None)
        if val is not None:
            parm_values[p] = np.asarray(val, dtype=np.float64).tolist()

    mode_flag_names = (
        "shift_sigmoid", "modification", "dynamic", "N",
        "number_of_modes", "nu", "nv",
        "use_legacy_goc_e_e", "add_noise_mli_pc",
    )
    mode_flags = {}
    for attr in mode_flag_names:
        if hasattr(model, attr):
            val = getattr(model, attr)
            if val is not None:
                mode_flags[attr] = _plain_value(val)

    derived_fields, derived_size = _derived_field_spec(model)
    derived_arr = pack_derived_data(model).tolist()
    cvar = getattr(model, "cvar", None)
    stvar = getattr(model, "stvar", None)

    payload = {
        "kernel_def_fingerprint": kernel_def_fingerprint(model),
        "parameters": parm_values,
        "mode_flags": mode_flags,
        "n_modes": int(getattr(model, "number_of_modes", 1)),
        "cvar": [int(v) for v in np.asarray(cvar).ravel()] if cvar is not None else [],
        "stvar": [int(v) for v in np.asarray(stvar).ravel()] if stvar is not None else [],
        "derived_fields": derived_fields,
        "derived_size": derived_size,
        "derived_data": derived_arr,
    }
    canonical = json.dumps(_plain_value(payload), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def model_dfun_signature(model) -> str:
    """sha256 fingerprint of a model's dfun definition.

    Canonical JSON over everything ``emit_sources`` turns into a C++ kernel:
    state variables, coupling terms, state-variable dfuns, dfun
    intermediates, helpers and constants, the canonical parameter list
    (invariant to scalar vs per-node spatial sizing), ``dfun_mode`` and - for
    combined-mode models - the derived-matrix names, ops and data.  Computed
    identically at emission time (stored in ``meta`` and emitted into the
    table row) and at validation time (``backend._model_key``), so a user
    class that shadows a built-in class name with different equations is
    caught: same name, different fingerprint.

    Canonicalization mirrors the emitter's view of the model: expressions are
    normalized like ``translate`` normalizes them (``_{m}`` -> ``_m``),
    parameter names keep their canonical packed order (``_model_parm_list``),
    helper/intermediate tuples keep declaration order (their order is
    semantic), dict keys are sorted at serialization time, and numpy values
    are widened deterministically - derived-matrix data exactly as the kernel
    inlines it (float32 ravel).
    """
    name = type(model).__name__
    is_combined = getattr(model, "dfun_mode", None) == "combined"

    def _norm_expr(expr):
        return str(expr).replace("_{m}", "_m")

    def _const(val):
        arr = np.asarray(val)
        if arr.size != 1:
            raise TypeError(f"{name}: non-scalar dfun constant {val!r}")
        return float(arr.ravel()[0])

    dm_names = (list(getattr(model, "derived_matrix_names", []))
                if is_combined else [])
    dm_ops = (list(getattr(model, "derived_matrix_ops", []))
              if is_combined else [])
    dm_data = {}
    if is_combined:
        for dn in dm_names:
            arr = getattr(model, dn, None)
            if arr is not None:
                dm_data[dn] = (np.asarray(arr, dtype=np.float32).ravel()
                               .tolist())

    payload = {
        "state_variables": list(model.state_variables),
        "coupling_terms": (list(model.coupling_terms)
                            if getattr(model, "coupling_terms", None) else []),
        "state_variable_dfuns": {
            str(k): _norm_expr(v)
            for k, v in dict(getattr(model, "state_variable_dfuns", None)
                             or {}).items()},
        "dfun_intermediates": [[_norm_expr(x) for x in item] for item in
                                list(getattr(model, "dfun_intermediates", None)
                                     or [])],
        "dfun_helpers": [[_norm_expr(x) for x in h] for h in
                         list(getattr(model, "dfun_helpers", None) or [])],
        "dfun_constants": {str(k): _const(v) for k, v in
                           dict(getattr(model, "dfun_constants", None)
                                or {}).items()},
        "parameter_names": _model_parm_list(model),
        "dfun_mode": getattr(model, "dfun_mode", None),
        "derived_matrix_names": dm_names,
        "derived_matrix_ops": dm_ops,
        "derived_matrix_data": dm_data,
    }
    canonical = json.dumps(_plain_value(payload), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# model collection
# ---------------------------------------------------------------------------

#: first id of the generated (expression-driven) dispatch range; the emitted
#: dispatcher maps model_id -> table index as (model_id - _FIRST_MODEL_ID), so
#: ids and the table must stay in lockstep
_FIRST_MODEL_ID = 100

#: the canonical model set supported by the C++ hybrid backend (29 classes,
#: covering all 30 ``ModelsEnum`` models including
#: ``ZerlautAdaptationSecondOrder``).  The build-time emission path
#: (``only_supported=True``, what CMakeLists invokes with ``--only-supported``)
#: scopes discovery and emission to exactly this set: the kernels the extension
#: ships are the kernels the documented support list needs, and unsupported
#: model code in the tree cannot break the build.  Out-of-set / user-defined
#: dfun models are still runnable: the runtime fallback keeps full discovery
#: and compiles them on first use.  Hand-written kernels
#: (ZerlautAdaptationFirstOrder, CerebellarMF) are in the supported set but
#: declare no ``state_variable_dfuns``, so they are never generic-dfun
#: candidates.
_SUPPORTED_MODEL_CLASSES = frozenset((
    "CerebellarMF",
    "CoombesByrne",
    "CoombesByrne2D",
    "DecoBalancedExcInh",
    "DumontGutkin",
    "Epileptor",
    "Epileptor2D",
    "EpileptorCodim3",
    "EpileptorCodim3SlowMod",
    "EpileptorRestingState",
    "GastSchmidtKnosche_SD",
    "GastSchmidtKnosche_SF",
    "GastSollaKennedy",
    "Generic2dOscillator",
    "Hopfield",
    "JansenRit",
    "KIonEx",
    "Kuramoto",
    "LarterBreakspear",
    "Linear",
    "MontbrioPazoRoxin",
    "ReducedSetFitzHughNagumo",
    "ReducedSetHindmarshRose",
    "ReducedWongWang",
    "ReducedWongWangExcInh",
    "SupHopf",
    "WilsonCowan",
    "ZerlautAdaptationFirstOrder",
    "ZetterbergJansen",
))

#: the ``tvb.simulator.models`` modules that define the supported classes
#: above (``base`` is scaffolding, not a model module; any other module in the
#: package is out of the build's dependency surface — it is neither imported
#: nor emitted, so it cannot fail a strict build).
_SUPPORTED_MODEL_MODULES = frozenset((
    "cerebellar_mf",
    "epileptor",
    "epileptor_rs",
    "epileptorcodim3",
    "gast_solla_kennedy",
    "hopfield",
    "infinite_theta",
    "jansen_rit",
    "k_ion_exchange",
    "larter_breakspear",
    "linear",
    "oscillator",
    "stefanescu_jirsa",
    "wilson_cowan",
    "wong_wang",
    "wong_wang_exc_inh",
    "zerlaut",
))


class DfunGenerationError(RuntimeError):
    """Strict-mode failure: a model that should have produced a generated dfun
    did not.  Raised only when ``strict=True`` (the build-time path), where
    silently skipping a model would shrink model coverage unnoticed."""


def _exc_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _declares_dfuns(cls) -> bool:
    """Whether a Model subclass declares ``state_variable_dfuns`` in a class
    body (as a neotraits ``Final`` trait or as a plain dict), i.e. it is meant
    to be expression-driven.  Models that do not (the numba-only Zerlaut and
    CerebellarMF kernels) are not generic-dfun candidates and must not be
    reported as strict-mode failures."""
    return any("state_variable_dfuns" in vars(c) for c in cls.__mro__)


def _failure_report(failures) -> str:
    """Aggregate strict-mode failures into one message; each offender is one
    ``module.Class: <stage> <exception text>`` line."""
    counts = {}
    for _, stage, _ in failures:
        counts[stage] = counts.get(stage, 0) + 1
    summary = ", ".join(f"{n} {stage} failure(s)"
                        for stage, n in sorted(counts.items()))
    detail = "\n".join(f"  {name}: {stage} {text}"
                       for name, stage, text in failures)
    return (f"strict dfun generation failed ({summary}); every offender is "
            f"listed below:\n{detail}")


def _is_module_available(name: str) -> bool:
    """Return True if *name* is already imported or discoverable via importlib."""
    if name in sys.modules:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _install_build_shims_if_missing() -> None:
    """Install minimal pure-NumPy/stdlib shims for optional runtime deps
    (``six``, ``numba``, ``scipy``) ONLY when they are absent from the active
    Python environment (e.g. isolated PEP 517 build environments that only
    install ``scikit-build-core``, ``nanobind``, and ``numpy``).

    Real installed packages are never shadowed.
    """
    import statistics
    import types

    if not _is_module_available("six"):
        six_mod = types.ModuleType("six")
        six_mod.PY2 = False
        six_mod.PY3 = True
        six_mod.string_types = (str,)
        six_mod.integer_types = (int,)
        six_mod.text_type = str
        six_mod.binary_type = bytes

        def add_metaclass(metaclass):
            def wrapper(cls):
                orig_vars = cls.__dict__.copy()
                slots = orig_vars.get("__slots__")
                if slots is not None:
                    if isinstance(slots, str):
                        slots = [slots]
                    for slots_var in slots:
                        orig_vars.pop(slots_var, None)
                orig_vars.pop("__dict__", None)
                orig_vars.pop("__weakref__", None)
                if hasattr(cls, "__qualname__"):
                    orig_vars["__qualname__"] = cls.__qualname__
                return metaclass(cls.__name__, cls.__bases__, orig_vars)
            return wrapper

        six_mod.add_metaclass = add_metaclass
        sys.modules["six"] = six_mod

    if not _is_module_available("numba"):
        numba_mod = types.ModuleType("numba")

        class _NumbaType:
            def __init__(self, name):
                self._name = name

            def __getitem__(self, _key):
                return self

            def __call__(self, *args, **kwargs):
                return args[0] if args else None

            def __repr__(self):
                return f"<numba-shim {self._name}>"

        def _noop_decorator(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def _wrap(fn):
                return fn

            return _wrap

        for _tname in ("float64", "float32", "int64", "int32",
                       "complex128", "complex64", "boolean"):
            setattr(numba_mod, _tname, _NumbaType(_tname))
        for _dname in ("guvectorize", "njit", "jit", "vectorize"):
            setattr(numba_mod, _dname, _noop_decorator)
        sys.modules["numba"] = numba_mod

    if not _is_module_available("scipy"):
        scipy_mod = types.ModuleType("scipy")
        scipy_mod.__path__ = []

        # scipy.sparse (used by tvb.basic.neotraits._core)
        sparse_mod = types.ModuleType("scipy.sparse")

        class spmatrix:
            pass

        class csc_matrix(spmatrix):
            pass

        class csr_matrix(spmatrix):
            pass

        sparse_mod.spmatrix = spmatrix
        sparse_mod.csc_matrix = csc_matrix
        sparse_mod.csr_matrix = csr_matrix
        sparse_mod.issparse = lambda x: isinstance(x, spmatrix)

        # scipy.special (roots_hermite via numpy hermgauss; erf/erfc via math)
        special_mod = types.ModuleType("scipy.special")

        def _vec_math(fn):
            def _wrapped(x):
                if np.ndim(x) == 0:
                    return fn(float(x))
                arr = np.asarray(x, dtype=np.float64)
                out = np.empty(arr.shape, dtype=np.float64)
                flat_in = arr.ravel()
                flat_out = out.ravel()
                for idx in range(flat_in.size):
                    flat_out[idx] = fn(float(flat_in[idx]))
                return out
            return _wrapped

        special_mod.roots_hermite = lambda n: np.polynomial.hermite.hermgauss(int(n))
        special_mod.erf = _vec_math(math.erf)
        special_mod.erfc = _vec_math(math.erfc)

        # scipy.integrate (trapezoid via numpy)
        integrate_mod = types.ModuleType("scipy.integrate")
        _np_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        integrate_mod.trapezoid = _np_trapz
        integrate_mod.trapz = _np_trapz

        # scipy.stats (norm.ppf / norm.pdf / norm.cdf via stdlib NormalDist)
        stats_mod = types.ModuleType("scipy.stats")
        _std_normal = statistics.NormalDist()
        _inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
        _inv_sqrt_2 = 1.0 / math.sqrt(2.0)

        def _norm_ppf(q, loc=0.0, scale=1.0):
            q_arr = np.asarray(q, dtype=np.float64)
            z = np.empty(q_arr.shape, dtype=np.float64)
            flat_q = q_arr.ravel()
            flat_z = z.ravel()
            for idx in range(flat_q.size):
                flat_z[idx] = _std_normal.inv_cdf(float(flat_q[idx]))
            res = np.asarray(loc, dtype=np.float64) + np.asarray(scale, dtype=np.float64) * z
            return float(res) if (q_arr.ndim == 0 and np.ndim(loc) == 0 and np.ndim(scale) == 0) else res

        def _norm_pdf(x, loc=0.0, scale=1.0):
            x_arr = np.asarray(x, dtype=np.float64)
            loc_arr = np.asarray(loc, dtype=np.float64)
            scale_arr = np.asarray(scale, dtype=np.float64)
            u = (x_arr - loc_arr) / scale_arr
            res = np.exp(-0.5 * u * u) * (_inv_sqrt_2pi / scale_arr)
            return float(res) if (x_arr.ndim == 0 and loc_arr.ndim == 0 and scale_arr.ndim == 0) else res

        def _norm_cdf(x, loc=0.0, scale=1.0):
            u = (np.asarray(x, dtype=np.float64) - np.asarray(loc, dtype=np.float64)) / np.asarray(scale, dtype=np.float64)
            return 0.5 * (1.0 + special_mod.erf(u * _inv_sqrt_2))

        class _FrozenNorm:
            def __init__(self, loc=0.0, scale=1.0):
                self._loc = loc
                self._scale = scale

            def ppf(self, q):
                return _norm_ppf(q, loc=self._loc, scale=self._scale)

            def pdf(self, x):
                return _norm_pdf(x, loc=self._loc, scale=self._scale)

            def cdf(self, x):
                return _norm_cdf(x, loc=self._loc, scale=self._scale)

        class _NormDist:
            def __call__(self, loc=0.0, scale=1.0):
                return _FrozenNorm(loc=loc, scale=scale)

            ppf = staticmethod(_norm_ppf)
            pdf = staticmethod(_norm_pdf)
            cdf = staticmethod(_norm_cdf)

        stats_mod.norm = _NormDist()

        scipy_mod.sparse = sparse_mod
        scipy_mod.special = special_mod
        scipy_mod.integrate = integrate_mod
        scipy_mod.stats = stats_mod
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.sparse"] = sparse_mod
        sys.modules["scipy.special"] = special_mod
        sys.modules["scipy.integrate"] = integrate_mod
        sys.modules["scipy.stats"] = stats_mod


def _collect_models(only_supported: bool = False):
    """Discover expression-driven models.

    Returns ``(models, failures)``: ``models`` maps model class name to a
    configured instance, ``failures`` lists ``(qualified_name, stage,
    exception_text)`` for model modules that could not be imported and concrete
    ``state_variable_dfuns`` classes that could not be instantiated/configured.
    Abstract scaffolding (``ModelNumbaDfun``, ``ReducedSetBase``) is skipped: it
    is not a model, so its absence is not a coverage loss.  Failures are always
    collected and never raised here; callers decide whether to report them
    (``collect_models``/``emit_sources`` with ``strict=True``) or ignore them.

    ``only_supported=True`` scopes discovery to the supported model set
    (``_SUPPORTED_MODEL_MODULES``/``_SUPPORTED_MODEL_CLASSES``): modules
    outside the set are never imported and classes outside it are never
    configured, so the build-time dependency surface is exactly the models
    whose kernels ship in the extension.  This is the build-time mode
    (CMake passes ``--only-supported``); the runtime path keeps the default
    full scan so user-defined models and in-tree models outside the supported
    set stay discoverable for the g++/ctypes fallback.
    """
    _install_build_shims_if_missing()
    import pkgutil
    from tvb.simulator.models.base import Model
    import tvb.simulator.models as pkg

    models = {}
    failures = []
    mods = []
    if hasattr(pkg, '__path__'):
        for mi in pkgutil.iter_modules(pkg.__path__):
            if only_supported and mi.name not in _SUPPORTED_MODEL_MODULES:
                continue  # outside the build's dependency surface: skip
            mod_name = f"tvb.simulator.models.{mi.name}"
            try:
                mods.append(importlib.import_module(mod_name))
            except Exception as exc:
                failures.append((mod_name, "import", _exc_text(exc)))
    else:
        mods = [getattr(pkg, m) for m in dir(pkg)
                if inspect.ismodule(getattr(pkg, m))]

    seen = set()
    for mod in mods:
        for cn in dir(mod):
            cls = getattr(mod, cn)
            if not (isinstance(cls, type) and issubclass(cls, Model)
                    and cls is not Model):
                continue
            if cls in seen or cn in models:
                continue
            seen.add(cls)
            if only_supported and cn not in _SUPPORTED_MODEL_CLASSES:
                # a dfun model outside the supported set; the runtime fallback
                # covers it, the build does not
                continue
            if inspect.isabstract(cls):
                continue
            generic_candidate = _declares_dfuns(cls)
            try:
                o = cls()
                o.configure()
            except Exception as exc:
                if generic_candidate:
                    failures.append((f"{cls.__module__}.{cls.__name__}",
                                     "configure", _exc_text(exc)))
                continue
            svd = getattr(o, "state_variable_dfuns", None)
            if isinstance(svd, dict) and svd:
                models[cn] = o
    return models, failures


def collect_models(strict: bool = False, only_supported: bool = False):
    """Map model class name -> configured instance for all expression-driven
    models (those declaring state_variable_dfuns).

    ``strict=False`` (the runtime default) keeps today's lenient behaviour and
    silently skips what cannot be built; ``strict=True`` raises
    ``DfunGenerationError`` listing every failure instead.

    ``only_supported=True`` restricts discovery to the supported model set
    (see :func:`_collect_models`); the runtime path leaves it ``False``.
    """
    models, failures = _collect_models(only_supported=only_supported)
    if strict and failures:
        raise DfunGenerationError(_failure_report(failures))
    return models


# ---------------------------------------------------------------------------
# C++ emission (shared Layer 3 template <int W> core)
# ---------------------------------------------------------------------------

def _safe_ident(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))


def _build_model_meta_entry(mid: int, name: str, model,
                            n_parm: int, n_cvar: int, n_svar: int,
                            parm_names: list, precision: str) -> dict:
    """Build the unified metadata dict for one emitted model."""
    derived_fields, derived_size = _derived_field_spec(model)
    lc_spec = _local_coupling_spec(name)
    n_lc_channels = int(lc_spec.get("n_channels", 0))
    cvar = getattr(model, "cvar", None)
    stvar = getattr(model, "stvar", None)
    cvar_indices = [int(v) for v in np.asarray(cvar).ravel()] if cvar is not None else []
    stvar_indices = (
        [int(v) for v in np.asarray(stvar).ravel()]
        if stvar is not None else list(cvar_indices)
    )
    eff_n_cvar = max(int(n_cvar), len(cvar_indices), 1)
    if name == "Hopfield":
        eff_n_cvar = max(eff_n_cvar, 2)
    kdf = kernel_def_fingerprint(model)
    return dict(
        mid=mid,
        n_parm=n_parm,
        n_cvar=eff_n_cvar,
        n_svar=n_svar,
        n_modes=int(getattr(model, "number_of_modes", 1)),
        parm_names=list(parm_names),
        svar_names=[str(s) for s in model.state_variables],
        cvar_indices=cvar_indices,
        stvar_indices=stvar_indices,
        derived_fields=derived_fields,
        derived_size=derived_size,
        n_lc_channels=n_lc_channels,
        precision=precision,
        signature=kdf,
        kernel_def_fingerprint=kdf,
    )


def _emit_model_kernel(name: str, model):
    """Emit a ``template <int W>`` kernel (``dfun_<name>_impl`` + public
    ``dfun_<name>_w``) in ``namespace cph::gen`` for ``model``.

    Returns ``(code, n_parm, n_cvar, n_svar, parm_names, precision)``.
    """
    safe_name = _safe_ident(name)
    svars = [str(s) for s in model.state_variables]
    cvars = ([str(c) for c in model.coupling_terms]
             if getattr(model, "coupling_terms", None) else [])
    params = _model_parm_list(model)
    constants = dict(getattr(model, "dfun_constants", None) or {})
    helpers = list(getattr(model, "dfun_helpers", None) or [])
    inter = list(getattr(model, "dfun_intermediates", None) or [])
    svd = dict(model.state_variable_dfuns)

    is_hopfield = _is_builtin_hopfield(name, svars, params, svd)
    is_combined = getattr(model, "dfun_mode", None) == "combined"
    derived_fields, _derived_size = _derived_field_spec(model)
    dm_ops = (list(getattr(model, "derived_matrix_ops", [])) if is_combined
              else [])
    dm_names = [f[0] for f in derived_fields]
    op_names = [op[0] for op in dm_ops]
    op_mats = {op[1] for op in dm_ops}
    dm_data = {}
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            arr = getattr(model, dn, None)
            if arr is not None:
                dm_data[dn] = np.asarray(arr, dtype=np.float32).ravel()

    precision = _detect_precision(name, svd, inter, helpers)
    use_complex = precision == "complex"
    use_double = precision == "double"

    if use_complex:
        T = "CphComplex64"
        R = "double"
        zero_lit = "0.0"
        pi_lit = "kPiD"
        wrap = lambda e: f"cplx({e})"
        load_cast = lambda e: f"cplx((double)({e}))"
    elif use_double:
        T = "double"
        R = "double"
        zero_lit = "0.0"
        pi_lit = "kPiD"
        wrap = lambda e: f"({e})"
        load_cast = lambda e: f"(double)({e})"
    else:
        T = "float"
        R = "float"
        zero_lit = "0.0f"
        pi_lit = "kPiF"
        wrap = lambda e: f"({e})"
        load_cast = lambda e: f"({e})"

    lc_spec = _local_coupling_spec(name)
    n_lc = int(lc_spec.get("n_channels", 0))
    lc_add_cvar = lc_spec.get("add_cvar", {})
    lc_add_param = lc_spec.get("add_param", {})
    lc_post_add_dx = lc_spec.get("post_add_dx", {})
    lc_post_sin_svar = lc_spec.get("post_add_sin_lc0_svar")
    lc_svar_subst = lc_spec.get("svar_subst", {})

    ctx = {"complex": use_complex}
    helper_names = {h[0] for h in helpers}
    helper_map = {h[0]: f"cph_h_{safe_name}_{_safe_ident(h[0])}" for h in helpers}

    known = (set(params) | set(constants) | set(svars) | set(cvars)
             | {"pi"} | helper_names | set(dm_names) | set(op_names))
    if n_lc >= 1:
        known.add("lc_0")
    if n_lc >= 2:
        known.add("lc_1")

    translated_inter = []
    translated_dx = []
    if not is_hopfield:
        for iname, iexpr in inter:
            translated_inter.append((
                iname,
                translate(iexpr, known, ctx, helper_names,
                          allow_mode=is_combined, precision=precision,
                          helper_map=helper_map),
            ))
            known.add(iname)

        for sv in svars:
            subst = None
            if sv in lc_svar_subst:
                cand = {k: v for k, v in lc_svar_subst[sv].items() if k in known}
                if cand:
                    subst = cand
            code = translate(svd[sv], known, ctx, helper_names,
                             allow_mode=is_combined, precision=precision,
                             helper_map=helper_map, name_subst=subst)
            if sv in lc_post_add_dx:
                code = f"({code} + {lc_post_add_dx[sv]})"
            translated_dx.append((sv, code))

    lines = []
    # Per-model inline helpers (scoped by model name to guarantee zero collisions)
    for hname, hargs, hexpr in helpers:
        arg_names = [a.strip() for a in hargs.split(",")]
        body = translate(hexpr, set(arg_names) | set(constants) | helper_names,
                         ctx, helper_names, allow_mode=is_combined,
                         precision=precision, helper_map=helper_map)
        decls = "".join(
            f"  [[maybe_unused]] const {R} {cname} = {_fmt_scalar(cval, precision)};\n"
            for cname, cval in constants.items())
        emitted_hname = helper_map[hname]
        sig_args = ", ".join(f"{R} {a}" for a in arg_names)
        lines.append(
            f"[[maybe_unused]] static inline {R} {emitted_hname}({sig_args}) {{\n"
            f"{decls}"
            f"  return {body};\n}}")

    impl_name = f"dfun_{safe_name}_impl"
    pub_name = f"dfun_{safe_name}_w"

    n_cvar_emit = 2 if is_hopfield else max(len(cvars), 1)
    lines.append(
        f"template <int kW>\n"
        f"static inline void {impl_name}(\n"
        f"    float *__restrict dxarr, const float *__restrict xarr,\n"
        f"    int node, int mode, int n_node, int n_modes,\n"
        f"    const float *__restrict carr, const float *__restrict parr,\n"
        f"    int n_parm, int Wn_dyn,\n"
        f"    const float *__restrict derived, const float *__restrict lc) {{")
    lines.append("  const int Wn = (kW > 0) ? kW : Wn_dyn;")
    lines.append("  (void)Wn_dyn;")
    lines.append(f"  const int n_svar = {len(svars)}, n_cvar = {n_cvar_emit};")
    lines.append("  (void)n_svar; (void)n_cvar; (void)n_parm;")
    if not cvars and not is_hopfield:
        lines.append("  (void)carr;")
    if not is_combined:
        lines.append("  (void)derived;")
    if n_lc == 0:
        lines.append("  (void)lc;")
    lines.append("  const size_t sw = (size_t)n_modes * (size_t)Wn;")
    lines.append("  const size_t nb = ((size_t)node * (size_t)n_modes + (size_t)mode) * (size_t)Wn;")

    default_n_modes = int(getattr(model, "number_of_modes", 1))
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            d = dm_data.get(dn)
            if d is not None:
                vals = ", ".join(_fmt_scalar(x, "float") for x in d)
                lines.append(f"  static const float {dn}_lit[{d.size}] = {{ {vals} }};")
        lines.append("  const size_t dm_mat_sz = (size_t)n_modes * (size_t)n_modes;")
        lines.append("  const size_t dm_vec_sz = (size_t)n_modes;")
        lines.append("  (void)dm_mat_sz; (void)dm_vec_sz;")
        prev_expr = "0"
        for dn, _shape, _off, sz in derived_fields:
            lines.append(f"  [[maybe_unused]] const size_t off_{dn} = {prev_expr};")
            if dn in op_mats:
                stride = "dm_mat_sz"
            elif sz == default_n_modes or sz > 1:
                stride = "dm_vec_sz"
            else:
                stride = "1"
            prev_expr = f"off_{dn} + {stride}"

    # Branchless SIMD-friendly local-coupling pointers (kW > 0 uses constexpr zero buffer)
    if n_lc > 0:
        for ch in range(n_lc):
            lines.append(f"  const float *lc{ch}_ptr = nullptr;")
        lines.append("  if constexpr (kW > 0) {")
        lines.append("    static constexpr float _cph_zero[kW] = {};")
        for ch in range(n_lc):
            lines.append(
                f"    lc{ch}_ptr = (lc != nullptr) "
                f"? (lc + (size_t){ch} * (size_t)n_node * sw + nb) : _cph_zero;")
        lines.append("  } else {")
        for ch in range(n_lc):
            lines.append(
                f"    lc{ch}_ptr = (lc != nullptr) "
                f"? (lc + (size_t){ch} * (size_t)n_node * sw + nb) : nullptr;")
        lines.append("  }")

    if params:
        lines.append("  const float *pk = parr + (size_t)node * n_parm * Wn;")
    else:
        lines.append("  (void)parr;")

    if not use_complex and not is_hopfield:
        lines.append("#pragma omp simd")
    lines.append("  for (int i = 0; i < Wn; ++i) {")
    lines.append(f"    [[maybe_unused]] const {R} pi = {pi_lit};")

    for ch in range(n_lc):
        load_lc = f"((kW > 0) ? lc{ch}_ptr[i] : (lc{ch}_ptr ? lc{ch}_ptr[i] : 0.0f))"
        if use_complex:
            lines.append(f"    [[maybe_unused]] const {T} lc_{ch} = cplx((double){load_lc});")
        elif use_double:
            lines.append(f"    [[maybe_unused]] const {T} lc_{ch} = (double){load_lc};")
        else:
            lines.append(f"    [[maybe_unused]] const {T} lc_{ch} = {load_lc};")

    for k, pname in enumerate(params):
        lc_delta = lc_add_param.get(pname)
        if use_complex:
            base = f"cplx((double)pk[{k} * Wn + i])"
        elif use_double:
            base = f"(double)pk[{k} * Wn + i]"
        else:
            base = f"pk[{k} * Wn + i]"
        rhs = f"({base} + {lc_delta})" if lc_delta else base
        lines.append(f"    [[maybe_unused]] const {T} {pname} = {rhs};")

    for cname, cval in constants.items():
        lines.append(f"    [[maybe_unused]] const {R} {cname} = {_fmt_scalar(cval, precision)};")

    for si, sv in enumerate(svars):
        elem = f"xarr[(size_t){si} * (size_t)n_node * sw + nb + i]"
        lines.append(f"    [[maybe_unused]] const {T} {sv} = {load_cast(elem)};")

    if is_hopfield:
        # Guard c[1] behind (dynamic > 0.5f) so dynamic == 0 never reads slot 1 (ASan-safe).
        lines.append("    const float c_0 = carr[(size_t)0 * (size_t)n_node * sw + nb + i];")
        lines.append("    const float c_1 = (dynamic > 0.5f) ? carr[(size_t)1 * (size_t)n_node * sw + nb + i] : 0.0f;")
        lines.append("    const float dx_0 = (-x + c_0) / taux;")
        lines.append("    dxarr[(size_t)0 * (size_t)n_node * sw + nb + i] = dx_0;")
        lines.append("    dxarr[(size_t)1 * (size_t)n_node * sw + nb + i] = (dynamic > 0.5f) ? ((-theta + c_1) / tauT) : dx_0;")
    elif is_combined:
        # Mode-indexed derived vector constants (runtime `derived` for arbitrary
        # n_modes; *_lit fallback guarded to n_modes == default_n_modes so
        # derived == nullptr can never overread static literals).
        for dn, _shape, _off, sz in derived_fields:
            if dn in op_mats:
                continue
            if sz == default_n_modes or sz > 1:
                lines.append(
                    f"    [[maybe_unused]] const {T} {dn} = (derived != nullptr) "
                    f"? {load_cast(f'derived[(off_{dn} + (size_t)mode) * (size_t)Wn + i]')} "
                    f": ((n_modes == {default_n_modes} && mode >= 0 && mode < {default_n_modes}) "
                    f"? {load_cast(f'{dn}_lit[(size_t)mode]')} : {wrap(zero_lit)});")
            else:
                lines.append(
                    f"    [[maybe_unused]] const {T} {dn} = (derived != nullptr) "
                    f"? {load_cast(f'derived[off_{dn} * (size_t)Wn + i]')} "
                    f": {load_cast(f'{dn}_lit[0]')};")
        # Coupling summed over source modes (combined-mode convention)
        for ci, cv in enumerate(cvars):
            lines.append(f"    [[maybe_unused]] {T} {cv} = {wrap(zero_lit)};")
            lines.append(
                f"    for (int jj = 0; jj < n_modes; ++jj) "
                f"{cv} += {load_cast(f'carr[(size_t){ci} * (size_t)n_node * sw + nb - ((size_t)mode) * Wn + (size_t)jj * Wn + i]')};")
            if ci in lc_add_cvar:
                lines.append(f"    {cv} += {lc_add_cvar[ci]};")
        # Derived matrix-op intermediates: sum over source modes using mat[jj][mode]
        for op_name, op_mat, op_svar in dm_ops:
            sv_idx = svars.index(op_svar)
            lines.append(f"    [[maybe_unused]] {T} {op_name} = {wrap(zero_lit)};")
            lines.append("    for (int jj = 0; jj < n_modes; ++jj) {")
            lines.append(
                f"      const {T} _mval = (derived != nullptr) "
                f"? {load_cast(f'derived[(off_{op_mat} + (size_t)jj * (size_t)n_modes + (size_t)mode) * (size_t)Wn + i]')} "
                f": ((n_modes == {default_n_modes} && jj >= 0 && jj < {default_n_modes} && mode >= 0 && mode < {default_n_modes}) "
                f"? {load_cast(f'{op_mat}_lit[(size_t)jj * (size_t){default_n_modes} + (size_t)mode]')} : {wrap(zero_lit)});")
            lines.append(
                f"      {op_name} += _mval * "
                f"{load_cast(f'xarr[(size_t){sv_idx} * (size_t)n_node * sw + nb - ((size_t)mode) * Wn + (size_t)jj * Wn + i]')};")
            lines.append("    }")
    else:
        for ci, cv in enumerate(cvars):
            elem = f"carr[(size_t){ci} * (size_t)n_node * sw + nb + i]"
            rhs = load_cast(elem)
            if ci in lc_add_cvar:
                rhs = f"({rhs} + {lc_add_cvar[ci]})"
            lines.append(f"    [[maybe_unused]] const {T} {cv} = {rhs};")

    if not is_hopfield:
        for iname, code in translated_inter:
            lines.append(f"    [[maybe_unused]] const {T} {iname} = {wrap(code)};")

        for si, (sv, code) in enumerate(translated_dx):
            if use_complex:
                out_expr = f"(float)(cph_real({code}))"
            elif use_double:
                out_expr = f"(float)({code})"
            else:
                out_expr = f"({code})"
            lines.append(
                f"    dxarr[(size_t){si} * (size_t)n_node * sw + nb + i] = {out_expr};")
    lines.append("  }")

    # Post-pass for nonlinear sin(lc_0) local coupling (Kuramoto):
    # zero runtime sinf cost when lc == nullptr!
    if lc_post_sin_svar is not None and lc_post_sin_svar in svars:
        si = svars.index(lc_post_sin_svar)
        sin_fn = "sinf" if precision == "float" else "sin"
        lines.append("  if (lc != nullptr) {")
        lines.append("    const float *_lc0 = lc + ((size_t)0 * (size_t)n_node * sw + nb);")
        if not use_complex:
            lines.append("#pragma omp simd")
        lines.append("    for (int i = 0; i < Wn; ++i) {")
        lines.append(
            f"      dxarr[(size_t){si} * (size_t)n_node * sw + nb + i] += "
            f"(float){sin_fn}(_lc0[i]);")
        lines.append("    }")
        lines.append("  }")

    lines.append("}")
    lines.append("")
    lines.append(
        f"template <int W>\n"
        f"static inline void {pub_name}(\n"
        f"    float *dx, const float *x,\n"
        f"    int node, int mode, int n_node, int n_modes,\n"
        f"    const float *c, const float *p, int n_parm,\n"
        f"    const float *derived = nullptr, const float *lc = nullptr) {{\n"
        f"  static_assert(W > 0, \"W must be positive\");\n"
        f"  {impl_name}<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, W, derived, lc);\n"
        f"}}")

    return "\n".join(lines), len(params), (2 if is_hopfield else len(cvars)), len(svars), list(params), precision


def _emit_model(mid, model, fns):
    """Emit one per-model dfun kernel, named ``dfun_gen_<mid>``, for ``model``.

    Backwards-compatible wrapper around :func:`_emit_model_kernel`: emits the
    ``namespace cph::gen`` templated kernel plus the ``static void
    dfun_gen_<mid>`` dispatch trampoline used by ``models_gen.cpp``.

    Returns ``(code, n_parm, n_cvar, n_svar, parm_names)``.
    """
    del fns  # helpers live inside namespace cph::gen and are per-model scoped
    name = type(model).__name__
    safe_name = _safe_ident(name)
    kernel_code, n_parm, n_cvar, n_svar, parm_names, _prec = _emit_model_kernel(
        name, model)
    fn_name = f"dfun_gen_{mid}"
    wrapper = f"""
static void {fn_name}(float *__restrict dxarr,
                      const float *__restrict xarr,
                      int node, int mode, int n_node, int n_modes,
                      const float *__restrict carr,
                      const float *__restrict parr, int n_parm, int Wn) {{
  switch (Wn) {{
    case 1:
      cph::gen::dfun_{safe_name}_w<1>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    case 4:
      cph::gen::dfun_{safe_name}_w<4>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    case 8:
      cph::gen::dfun_{safe_name}_w<8>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    case 16:
      cph::gen::dfun_{safe_name}_w<16>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    default:
      cph::gen::dfun_{safe_name}_impl<0>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, Wn, nullptr, nullptr);
      return;
  }}
}}
"""
    block = f"namespace cph::gen {{\n{kernel_code}\n}}  // namespace cph::gen\n{wrapper}"
    return block, n_parm, n_cvar, n_svar, parm_names


def _emit_all_models(models: dict = None, strict: bool = False,
                     start_id: int = _FIRST_MODEL_ID,
                     only_supported: bool = False):
    """Internal helper: discover/emit all models once, returning
    ``(emitted_records, meta)`` where each record is
    ``(mid, name, safe_name, kernel_code, meta_entry)``."""
    if start_id < _FIRST_MODEL_ID:
        raise ValueError(f"start_id {start_id} < {_FIRST_MODEL_ID} "
                         f"(the hand-written kernel range)")

    failures = []
    if models is None:
        models, failures = _collect_models(only_supported=only_supported)

    records = []
    meta = {}
    mid = start_id
    for name, model in sorted(models.items()):
        try:
            kernel_code, n_parm, n_cvar, n_svar, parm_names, precision = (
                _emit_model_kernel(name, model))
            entry = _build_model_meta_entry(
                mid, name, model, n_parm, n_cvar, n_svar, parm_names, precision)
        except Exception as exc:
            if strict:
                failures.append((f"{type(model).__module__}.{name}", "emit",
                                 _exc_text(exc)))
            continue
        records.append((mid, name, _safe_ident(name), kernel_code, entry))
        meta[name] = entry
        mid += 1

    if strict and failures:
        raise DfunGenerationError(_failure_report(failures))
    return records, meta


def emit_kernels_header(models: dict = None, start_id: int = _FIRST_MODEL_ID,
                        strict: bool = False, only_supported: bool = False):
    """Emit ``models_kernels_gen.hpp`` (Layer 3 header-only ``template <int W>``
    SIMD kernels and ``dfun_gen_dispatch<W>`` in ``namespace cph::gen``).

    Returns ``(header_text, meta)``.
    """
    records, meta = _emit_all_models(
        models=models, strict=strict, start_id=start_id,
        only_supported=only_supported)

    parts = [_KERNELS_HEADER_PRELUDE, "namespace cph::gen {\n"]
    for _mid, _name, _safe_name, kernel_code, _entry in records:
        parts.append(kernel_code)
        parts.append("")

    # Direct switch-based templated dispatcher
    cases = []
    for mid, _name, safe_name, _kernel_code, _entry in records:
        cases.append(
            f"    case {mid}: "
            f"dfun_{safe_name}_w<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, derived, lc); "
            f"return 1;")
    cases_body = "\n".join(cases)
    parts.append(f"""template <int W>
static inline int dfun_gen_dispatch(
    int model_id, float *dx, const float *x,
    int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm,
    const float *derived = nullptr, const float *lc = nullptr) {{
  switch (model_id) {{
{cases_body}
    default:
      return 0;
  }}
}}

}}  // namespace cph::gen
""")
    return "\n".join(parts), meta


def emit_meta_cpp(models: dict = None, start_id: int = _FIRST_MODEL_ID,
                  strict: bool = False, only_supported: bool = False):
    """Emit ``models_meta_gen.cpp`` (Layer 0 metadata table compiled once).

    Exposes ``cph::gen::builtin_model_metas()`` plus ``extern "C"`` accessors
    ``cph_gen_model_meta_count()`` and ``cph_gen_model_meta_at(int idx)`` over
    ``cph_gen_model_meta`` records containing ``mid``, ``name``, ``n_svar``,
    ``n_cvar``, ``n_parm``, ``n_modes``, ``parm_names``, ``svar_names``,
    ``cvar_indices``, ``stvar_indices``, ``derived_size``, ``n_lc_channels``,
    ``signature``, and ``kernel_def_fingerprint``.

    Returns ``(cpp_text, meta)``.
    """
    records, meta = _emit_all_models(
        models=models, strict=strict, start_id=start_id,
        only_supported=only_supported)

    array_defs = []
    rows = []
    for mid, name, _safe_name, _kernel_code, m in records:
        p_arr = f"_cph_meta_parm_names_{mid}"
        if m["parm_names"]:
            p_vals = ", ".join(json.dumps(str(p)) for p in m["parm_names"])
            array_defs.append(f"static const char *const {p_arr}[] = {{{p_vals}}};")
        else:
            array_defs.append(f"static const char *const {p_arr}[] = {{nullptr}};")

        s_arr = f"_cph_meta_svar_names_{mid}"
        if m["svar_names"]:
            s_vals = ", ".join(json.dumps(str(s)) for s in m["svar_names"])
            array_defs.append(f"static const char *const {s_arr}[] = {{{s_vals}}};")
        else:
            array_defs.append(f"static const char *const {s_arr}[] = {{nullptr}};")

        c_arr = f"_cph_meta_cvar_idx_{mid}"
        c_idx = m["cvar_indices"]
        if c_idx:
            c_vals = ", ".join(str(int(v)) for v in c_idx)
            array_defs.append(f"static const int {c_arr}[] = {{{c_vals}}};")
        else:
            array_defs.append(f"static const int {c_arr}[] = {{-1}};")

        st_arr = f"_cph_meta_stvar_idx_{mid}"
        st_idx = m["stvar_indices"]
        if st_idx:
            st_vals = ", ".join(str(int(v)) for v in st_idx)
            array_defs.append(f"static const int {st_arr}[] = {{{st_vals}}};")
        else:
            array_defs.append(f"static const int {st_arr}[] = {{-1}};")

        rows.append(
            "  {%d, %s, %d, %d, %d, %d, %s, %s, %s, %d, %s, %d, %d, %d, %s, %s}," % (
                mid, json.dumps(name), m["n_svar"], m["n_cvar"],
                m["n_parm"], m["n_modes"], p_arr, s_arr,
                c_arr, len(c_idx), st_arr, len(st_idx),
                m["derived_size"], m["n_lc_channels"],
                json.dumps(str(m["signature"])),
                json.dumps(str(m["kernel_def_fingerprint"])),
            )
        )

    if not rows:
        rows.append(
            "  {0, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, 0, nullptr, 0, 0, 0, nullptr, nullptr},"
        )

    arrays_block = "\n".join(array_defs)
    rows_block = "\n".join(rows)
    n_metas = len(records)

    src = f"""{_GENERATED_BANNER}
// Layer 0 generated model metadata table (compiled once).

#if defined(_MSC_VER) || defined(__CYGWIN__)
#define CPH_GEN_META_EXPORT
#else
#define CPH_GEN_META_EXPORT __attribute__((visibility("default")))
#endif

#ifndef CPH_GEN_MODEL_META_DEFINED
#define CPH_GEN_MODEL_META_DEFINED
extern "C" {{
struct cph_gen_model_meta {{
  int mid;
  const char *name;
  int n_svar;
  int n_cvar;
  int n_parm;
  int n_modes;
  const char *const *parm_names;
  const char *const *svar_names;
  const int *cvar_indices;
  int n_cvar_indices;
  const int *stvar_indices;
  int n_stvar_indices;
  int derived_size;
  int n_lc_channels;
  const char *signature;
  const char *kernel_def_fingerprint;
}};
}}
#endif

{arrays_block}

static const cph_gen_model_meta _cph_gen_model_metas[] = {{
{rows_block}
}};

static constexpr int kNumGenModelMetas = {n_metas};

namespace cph::gen {{

struct ModelMetaView {{
  const cph_gen_model_meta *data;
  int count;
}};

CPH_GEN_META_EXPORT ModelMetaView builtin_model_metas() {{
  return {{_cph_gen_model_metas, kNumGenModelMetas}};
}}

}}  // namespace cph::gen

extern "C" {{

CPH_GEN_META_EXPORT int cph_gen_model_meta_count(void) {{
  return kNumGenModelMetas;
}}

CPH_GEN_META_EXPORT const cph_gen_model_meta *cph_gen_model_meta_at(int idx) {{
  if (idx < 0 || idx >= kNumGenModelMetas) return nullptr;
  return &_cph_gen_model_metas[idx];
}}

}}  // extern "C"
"""
    return src, meta


def emit_sources(models: dict = None, strict: bool = False,
                 entry_name: str = "cph_generic_dfun",
                 start_id: int = _FIRST_MODEL_ID,
                 only_supported: bool = False):
    """Emit the expression-driven dfun C++ source plus its model metadata.

    Pure code emission: nothing is written to disk and nothing is compiled.
    Returns ``(source_text, meta)`` where ``meta`` maps model class name to
    ``dict(mid, n_parm, n_cvar, n_svar, parm_names, signature, ...)``.
    Uses the same Layer 3 ``template <int W>`` kernels in ``namespace cph::gen``
    as :func:`emit_kernels_header`, wrapped with ``extern "C"`` entry points
    and ``cph_gen_entry`` metadata rows for full ABI backwards compatibility.
    """
    if not entry_name.isidentifier():
        raise ValueError(f"invalid entry symbol name {entry_name!r}")
    if start_id < _FIRST_MODEL_ID:
        # ids below _FIRST_MODEL_ID are the hand-written kernels' range in
        # _core.cpp; a generated kernel there would never be dispatched
        raise ValueError(f"start_id {start_id} < {_FIRST_MODEL_ID} "
                         f"(the hand-written kernel range)")

    records, meta = _emit_all_models(
        models=models, strict=strict, start_id=start_id,
        only_supported=only_supported)

    # Emit namespace cph::gen kernels once, then C trampolines dfun_gen_<mid>
    kernel_blocks = []
    wrapper_blocks = []
    for mid, _name, safe_name, kernel_code, _entry in records:
        kernel_blocks.append(kernel_code)
        wrapper_blocks.append(
            f"static void dfun_gen_{mid}(float *__restrict dxarr,\n"
            f"                           const float *__restrict xarr,\n"
            f"                           int node, int mode, int n_node, int n_modes,\n"
            f"                           const float *__restrict carr,\n"
            f"                           const float *__restrict parr, int n_parm, int Wn) {{\n"
            f"  switch (Wn) {{\n"
            f"    case 1:\n"
            f"      cph::gen::dfun_{safe_name}_w<1>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    case 4:\n"
            f"      cph::gen::dfun_{safe_name}_w<4>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    case 8:\n"
            f"      cph::gen::dfun_{safe_name}_w<8>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    case 16:\n"
            f"      cph::gen::dfun_{safe_name}_w<16>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    default:\n"
            f"      cph::gen::dfun_{safe_name}_impl<0>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, Wn, nullptr, nullptr);\n"
            f"      return;\n"
            f"  }}\n"
            f"}}"
        )

    # Dispatch table slots, one per id from _FIRST_MODEL_ID.  Slots below
    # start_id are nullptr: this TU has no kernel for those ids (another table
    # owns them) and the entry's nullptr check returns 0 so the id falls
    # through to that owner rather than here.
    entries = ["  nullptr,"] * (start_id - _FIRST_MODEL_ID)
    entries.extend(f"  dfun_gen_{m['mid']}," for m in meta.values())
    n_slots = len(entries)
    if not entries:
        # nothing emitted: keep the array non-empty (C++ forbids a zero-sized
        # array); the bounds check below makes the entry unreachable
        entries = ["  nullptr,"]
        n_slots = 1
    table = "\n".join(entries)

    # Metadata table rows, built from the same ``meta`` dict returned to
    # Python callers (sorted by id, i.e. emission order) so the C++ view and
    # the Python view of the model set are the same data.
    name_arrays = []
    rows = []
    for name, m in sorted(meta.items(), key=lambda kv: kv[1]["mid"]):
        arr = f"_cph_parm_names_{m['mid']}"
        if m["parm_names"]:
            name_arrays.append("static const char *const %s[] = {%s};" % (
                arr, ", ".join(json.dumps(str(p)) for p in m["parm_names"])))
        else:
            # a parameter-less model still needs a non-empty array; the row's
            # n_parm == 0 keeps it unread
            name_arrays.append(
                f"static const char *const {arr}[] = {{nullptr}};")
        rows.append('  {"%s", %d, %d, %d, %d, %s, %s},' % (
            name, m["mid"], m["n_parm"], m["n_cvar"], m["n_svar"], arr,
            json.dumps(str(m["kernel_def_fingerprint"]))))
    if not rows:
        rows.append("  {nullptr, 0, 0, 0, 0, nullptr, nullptr},")

    src = [_GENERATED_BANNER, _PRELUDE, "namespace cph::gen {\n"]
    src.extend(kernel_blocks)
    src.append("\n}  // namespace cph::gen\n")
    src.append('extern "C" {\n')
    src.extend(wrapper_blocks)
    src.append("""
typedef void (*dfun_fn_t)(float*, const float*, int, int, int, int,
                          const float*, const float*, int, int);

static dfun_fn_t _dfuns[] = {
""")
    src.append(table)
    src.append("};\n")
    src.append("/* _dfuns slots == id - _FIRST_MODEL_ID; N_GEN_DFUNS is the slot "
               "count (gap-padded), N_GEN_MODELS the number of kernels. */\n")
    src.append(f"#define N_GEN_DFUNS {n_slots}\n")
    src.append(f"#define N_GEN_MODELS {len(meta)}\n")
    src.extend(name_arrays)
    src.append("""
/* One row per generated model: the C++ mirror of the metadata dict dfungen
 * hands to Python.  ``parm_names`` has ``n_parm`` entries in the order the
 * kernel indexes ``parr`` with; ``signature`` is the canonical sha256 of the
 * dfun definition the kernel was generated from (dfungen's
 * ``kernel_def_fingerprint``), so a host can reject a same-named class whose
 * equations differ without rejecting non-default runtime parameters/derived
 * matrices.  _core.cpp redeclares this struct; the two definitions must stay
 * identical. */
typedef struct cph_gen_entry {
  const char *name;               /* model class name */
  int mid;                        /* model id (>= 100) */
  int n_parm, n_cvar, n_svar;     /* buffer shapes the kernel expects */
  const char *const *parm_names;  /* parr packing order */
  const char *signature;          /* dfun fingerprint (kernel_def_fingerprint) */
} cph_gen_entry;

static const cph_gen_entry _cph_gen[] = {
""")
    src.append("\n".join(rows))
    src.append("};\n")
    src.append(f"""
/* Dispatch entry.  Returns 1 when ``model_id`` is in this table (and the
 * kernel ran), 0 when the id is unknown or lands on a gap-padded slot, so a
 * host dispatcher can fall back to another dfun source instead of silently
 * doing nothing or calling a null pointer. */
extern "C" CPH_GEN_EXPORT int {entry_name}(int model_id, float *dx,
                                           const float *x, int node, int mode,
                                           int n_node, int n_modes,
                                           const float *c, const float *p,
                                           int n_parm, int Wn) {{
  int idx = model_id - {_FIRST_MODEL_ID};
  if (idx < 0 || idx >= N_GEN_DFUNS) return 0;
  dfun_fn_t fn = _dfuns[idx];
  if (fn == nullptr) return 0;
  fn(dx, x, node, mode, n_node, n_modes, c, p, n_parm, Wn);
  return 1;
}}

/* Metadata accessors for _cph_gen, for idx in [0, N_GEN_MODELS).  Unlike
 * _dfuns, _cph_gen is compact: one row per emitted model, sorted by mid, so
 * its index is NOT an id offset when start_id > {_FIRST_MODEL_ID}; take
 * ``mid`` from the row itself. */
extern "C" CPH_GEN_EXPORT int cph_builtin_count(void) {{
  return N_GEN_MODELS;
}}

extern "C" CPH_GEN_EXPORT const cph_gen_entry *cph_builtin_entry(int idx) {{
  if (idx < 0 || idx >= N_GEN_MODELS) return nullptr;
  return &_cph_gen[idx];
}}

}}  // extern "C"
""")
    return "\n".join(src), meta


def _compiler_supports_flag(cxx_cmd: list, flag: str, cache_dir: Path) -> bool:
    """Return True if *cxx_cmd* accepts *flag* when compiling a trivial C++ unit."""
    pid = os.getpid()
    probe_src = cache_dir / f"_flag_probe_{pid}.cpp"
    probe_obj = cache_dir / f"_flag_probe_{pid}.o"
    try:
        probe_src.write_text("int _cph_flag_probe = 0;\n")
        res = subprocess.run(
            [*cxx_cmd, flag, "-c", str(probe_src), "-o", str(probe_obj)],
            capture_output=True,
        )
        return res.returncode == 0
    except OSError:
        return False
    finally:
        probe_src.unlink(missing_ok=True)
        probe_obj.unlink(missing_ok=True)


_RUNTIME_BUILD_DIRS = {}
_RUNTIME_BUILD_LOCK = threading.RLock()


def generate_lib(cache_dir: Path, extra_models: dict = None,
                 start_id: int = _FIRST_MODEL_ID, exclude=None,
                 only_extra: bool = False):
    """Generate + compile the generic dfun shared library (the runtime g++ /
    ctypes fallback path; stock models come from the prebuilt extension).

    ``start_id`` shifts the emitted ids so this library can occupy a range
    disjoint from the table already compiled into the extension (see
    ``emit_sources``); the dispatch table is gap-padded accordingly, so ids
    below ``start_id`` fall through to the built-in kernels instead of hitting
    a null slot.

    ``exclude`` optionally names models (class names) to leave out of the
    emission.

    ``only_extra=True`` skips ``collect_models()`` completely when compiling
    user-defined ``extra_models``, avoiding scanning ``tvb.simulator.models``
    at runtime.  Defaults to ``False`` for backwards compatibility.

    Identical emitted source and compiler command reuse a content-addressed
    library within this process. Artifacts live in a process-private directory
    below ``cache_dir``: binaries are not reused across processes/ABIs/CPUs.
    Only a successful compile atomically publishes the final library path.

    Returns (lib_path, model_ids, meta) where model_ids maps model class name
    to the integer id used in the dispatch table (ids >= 100) and meta is the
    emit_sources metadata.
    """
    if sys.platform == "emscripten":
        raise NotImplementedError(
            "Runtime C++ compilation via dfungen.generate_lib is unavailable "
            "in WebAssembly/Emscripten; use built-in generated kernels."
        )
    if sys.platform == "win32":
        raise NotImplementedError(
            "Runtime C++ compilation via dfungen.generate_lib is unavailable "
            "on Windows (POSIX g++/-fPIC/.so fallback is Unix-only); use "
            "built-in generated kernels."
        )

    cxx_env = os.environ.get("CXX")
    if cxx_env:
        cxx_cmd = shlex.split(cxx_env)
    else:
        found = shutil.which("g++") or shutil.which("clang++")
        if not found:
            raise RuntimeError(
                "No C++ compiler found (checked $CXX, g++, clang++); "
                "cannot compile runtime dfun library."
            )
        cxx_cmd = [found]

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if only_extra:
        models = dict(extra_models) if extra_models else {}
    else:
        models = collect_models()
        if extra_models:
            models.update(extra_models)
    if exclude:
        for name in exclude:
            models.pop(name, None)

    src, meta = emit_sources(models, start_id=start_id)
    native_arch = os.environ.get("TVB_CPP_NATIVE_ARCH") == "1"
    # Process-private roots avoid reusing binaries built with a different ABI,
    # compiler or CPU in a previous process. Within this process the complete
    # emitted source (including id layout and packing) identifies the library.
    key = hashlib.sha256(
        (repr(cxx_cmd) + f"\nnative={native_arch}\n" + src).encode()
    ).hexdigest()
    with _RUNTIME_BUILD_LOCK:
        root_key = (os.getpid(), str(cache_dir.resolve()))
        root = _RUNTIME_BUILD_DIRS.get(root_key)
        if root is None or not root.is_dir():
            root = Path(tempfile.mkdtemp(prefix="runtime_", dir=cache_dir))
            _RUNTIME_BUILD_DIRS[root_key] = root
        build_dir = root / key
        build_dir.mkdir(exist_ok=True)
        src_path = build_dir / "models_gen.cpp"
        so_path = build_dir / "models_gen.so"
        if not so_path.exists():
            src_path.write_text(src)
            partial = build_dir / "models_gen.partial.so"
            cmd = [
                *cxx_cmd, "-O3", "-std=c++17", "-fPIC", "-shared",
                "-ffp-contract=off", "-Wno-unknown-pragmas",
            ]
            if native_arch and _compiler_supports_flag(cxx_cmd, "-march=native", build_dir):
                cmd.append("-march=native")
            if _compiler_supports_flag(cxx_cmd, "-fopenmp-simd", build_dir):
                cmd.append("-fopenmp-simd")
            cmd.extend([f"-I{np.get_include()}", str(src_path), "-o", str(partial)])
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                partial.replace(so_path)
            finally:
                partial.unlink(missing_ok=True)
        model_ids = {name: m["mid"] for name, m in meta.items()}
        return so_path, model_ids, meta


# ---------------------------------------------------------------------------
# command line (invoked by the package build; emission only, no compilation)
# ---------------------------------------------------------------------------

def _main(argv=None) -> int:
    """Emit to trusted caller-selected paths, like a compiler's output option.

    Absolute paths and outputs outside the working/source directory are
    intentional: CMake invokes this in the source directory with outputs in
    its separate binary directory. Existing output files are overwritten.
    This local build CLI is not a sandbox for untrusted arguments; wrappers
    accepting such input must enforce their own output-directory policy.
    """
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m tvb.simulator.backend.cpp_hybrid.dfungen",
        description="Emit the expression-driven C++ dfun source used by the "
                    "cpp_hybrid backend (no compilation).",
        epilog="Output paths are trusted local build inputs, may be absolute "
               "or relative to the working directory, and overwrite existing "
               "files. Do not forward untrusted paths to this CLI.")
    parser.add_argument("--out-dir", metavar="DIR",
                        help="write models_gen.cpp, models_kernels_gen.hpp, "
                             "models_meta_gen.cpp, and models_gen.json into DIR")
    parser.add_argument("--emit", metavar="PATH",
                        help="write the generated C++ source to PATH")
    parser.add_argument("--emit-kernels", metavar="PATH",
                        help="write Layer 3 template <int W> SIMD kernels "
                             "header (models_kernels_gen.hpp) to PATH")
    parser.add_argument("--emit-meta-cpp", metavar="PATH",
                        help="write Layer 0 metadata table C++ source "
                             "(models_meta_gen.cpp) to PATH")
    parser.add_argument("--meta", metavar="PATH",
                        help="write the model metadata as JSON to PATH")
    parser.add_argument("--entry-name", default="cph_generic_dfun",
                        help='name of the emitted extern "C" entry symbol '
                             '(the prebuilt extension uses cph_builtin_dfun)')
    parser.add_argument("--strict", action="store_true",
                        help="fail if a model module cannot be imported or an "
                             "expression-driven model cannot be configured or "
                             "emitted, instead of skipping it")
    parser.add_argument("--only-supported", action="store_true",
                        help="discover and emit only the supported model set "
                             "(the 29 classes of "
                             "dfungen._SUPPORTED_MODEL_CLASSES); "
                             "unsupported model modules are neither imported "
                             "nor emitted (the build-time mode)")
    args = parser.parse_args(argv)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not args.emit:
            args.emit = str(out_dir / "models_gen.cpp")
        if not args.emit_kernels:
            args.emit_kernels = str(out_dir / "models_kernels_gen.hpp")
        if not args.emit_meta_cpp:
            args.emit_meta_cpp = str(out_dir / "models_meta_gen.cpp")
        if not args.meta:
            args.meta = str(out_dir / "models_gen.json")
    if not (args.emit or args.emit_kernels or args.emit_meta_cpp):
        parser.error("at least one of --out-dir, --emit, --emit-kernels, "
                     "--emit-meta-cpp is required")
    try:
        outputs = []
        meta = None
        if args.emit and not (args.emit_kernels or args.emit_meta_cpp):
            # Legacy CLI path: preserve exact emit_sources(...) call signature
            src, meta = emit_sources(strict=args.strict,
                                     entry_name=args.entry_name,
                                     only_supported=args.only_supported)
            emit_path = Path(args.emit)
            emit_path.parent.mkdir(parents=True, exist_ok=True)
            emit_path.write_text(src)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
            outputs.append(emit_path)
        else:
            # Multi-artifact / v2 path: discover models once
            models, failures = _collect_models(
                only_supported=args.only_supported)
            if args.strict and failures:
                raise DfunGenerationError(_failure_report(failures))
            if args.emit:
                src, meta = emit_sources(models=models, strict=args.strict,
                                         entry_name=args.entry_name,
                                         only_supported=args.only_supported)
                emit_path = Path(args.emit)
                emit_path.parent.mkdir(parents=True, exist_ok=True)
                emit_path.write_text(src)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
                outputs.append(emit_path)
            if args.emit_kernels:
                hdr, k_meta = emit_kernels_header(
                    models=models, strict=args.strict,
                    only_supported=args.only_supported)
                meta = k_meta if meta is None else meta
                kern_path = Path(args.emit_kernels)
                kern_path.parent.mkdir(parents=True, exist_ok=True)
                kern_path.write_text(hdr)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
                outputs.append(kern_path)
            if args.emit_meta_cpp:
                mcpp, m_meta = emit_meta_cpp(
                    models=models, strict=args.strict,
                    only_supported=args.only_supported)
                meta = m_meta if meta is None else meta
                mcpp_path = Path(args.emit_meta_cpp)
                mcpp_path.parent.mkdir(parents=True, exist_ok=True)
                mcpp_path.write_text(mcpp)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
                outputs.append(mcpp_path)

        if args.meta:
            meta_path = Path(args.meta)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
                json.dumps(meta, indent=2, sort_keys=True) + "\n")
    except Exception as exc:
        print(f"dfungen: {exc}", file=sys.stderr)
        return 1
    suffix = " from the supported set" if args.only_supported else ""
    out_str = ", ".join(str(p) for p in outputs)
    print(f"dfungen: emitted {len(meta)} dfun(s){suffix}, "
          f"ids {_FIRST_MODEL_ID}..{_FIRST_MODEL_ID + len(meta) - 1} "
          f"-> {out_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
