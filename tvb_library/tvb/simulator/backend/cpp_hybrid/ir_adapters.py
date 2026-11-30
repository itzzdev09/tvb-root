# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Layer 4 typed IR adapters for ``cpp_hybrid`` v2 (Milestones M1–M3b).

Translates configured classic :class:`tvb.simulator.simulator.Simulator`
(regional and surface) and hybrid :class:`tvb.simulator.hybrid.network.NetworkSet`
instances into typed Layer 1 ``_cpp_hybrid.ir`` specifications, compiles them
via Layer 2, and executes them via Layer 3 :class:`_cpp_hybrid.ir.IrRunner`
and :class:`_cpp_hybrid.ir.SweepRunner`.
"""

from __future__ import annotations

from collections.abc import Sequence as _AbcSequence
import copy
import dataclasses
import math
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.simulator.backend.cpp_hybrid import dfungen
from tvb.simulator.backend.cpp_hybrid._cpp_hybrid import ir
from tvb.simulator.backend.hybrid_common import (
    _CFUN_PARAM_ATTRS,
    _NAMED_PARAM_ALIASES,
)

__all__ = [
    "_pack_model_params",
    "_extract_voi_specs",
    "_pack_classic_coupling",
    "_lower_equation",
    "_lower_noise",
    "resolve_classic_profile",
    "resolve_classic_coupling_schedule",
    "check_classic_cpp_support",
    "lower_classic_simulator",
    "run_classic_slice",
    "stream_classic_slice",
    "stream_classic_simulator",
    "run_classic_simulator",
    "lower_hybrid_network",
    "run_hybrid_slice",
    "classify_sweep_override",
    "lower_sweep_overrides",
    "run_ir_sweep",
    "run_ir_sweep_result",
]


_F32_MAX = float(np.finfo(np.float32).max)

_IR_CFUN_PARAM_ATTRS = dict(_CFUN_PARAM_ATTRS)
_IR_CFUN_PARAM_ATTRS["PreSigmoidal"] = (
    list(_CFUN_PARAM_ATTRS["PreSigmoidal"]) + [("globalT", 5)]
)
_IR_CFUN_ATTR_TO_IDX = {
    (cls_name, attr_name): idx
    for cls_name, attrs in _IR_CFUN_PARAM_ATTRS.items()
    for attr_name, idx in attrs
}

# Derived scalar parameter slots recomputed by Model.update_derived_parameters().
_MODEL_DERIVED_PARAM_SLOTS = {
    "EpileptorCodim3": ("E0", "E1", "E2", "F0", "F1", "F2"),
    "EpileptorCodim3SlowMod": (
        "G0", "G1", "G2",
        "H0", "H1", "H2",
        "L0", "L1", "L2",
        "M0", "M1", "M2",
    ),
}

# Exact slot mapping for all 17 tvb.datatypes.equations classes matching cph_equations.hpp.
_EQUATION_PARAM_TABLE = {
    "Linear": ("Linear", ("a", "b"), (1.0, 0.0)),
    "RescaleInterval": (
        "RescaleInterval",
        ("newMin", "newMax", "oldMin", "oldMax"),
        (0.0, 1.0, 0.0, 1.0),
    ),
    "Absolute": ("Absolute", (), ()),
    "Identity": ("Identity", (), ()),
    "Logarithm": ("Logarithm", (), ()),
    "Gaussian": (
        "Gaussian",
        ("amp", "sigma", "midpoint", "offset"),
        (1.0, 1.0, 0.0, 0.0),
    ),
    "DoubleGaussian": (
        "DoubleGaussian",
        ("amp_1", "sigma_1", "midpoint_1", "amp_2", "sigma_2", "midpoint_2"),
        (0.5, 20.0, 0.0, 1.0, 10.0, 0.0),
    ),
    "Sigmoid": (
        "Sigmoid",
        ("amp", "radius", "sigma", "offset"),
        (1.0, 5.0, 1.0, 0.0),
    ),
    "GeneralizedSigmoid": (
        "GeneralizedSigmoid",
        ("low", "high", "midpoint", "sigma"),
        (0.0, 1.0, 1.0, 0.3),
    ),
    "Sinusoid": ("Sinusoid", ("amp", "frequency"), (1.0, 0.01)),
    "Cosine": ("Cosine", ("amp", "frequency"), (1.0, 0.01)),
    "Alpha": ("Alpha", ("onset", "alpha", "beta"), (0.5, 13.0, 42.0)),
    "PulseTrain": (
        "PulseTrain",
        ("T", "tau", "amp", "onset"),
        (42.0, 13.0, 1.0, 30.0),
    ),
    "Gamma": ("Gamma", ("tau", "n", "factorial", "a"), (1.08, 3.0, 2.0, 0.1)),
    "DoubleExponential": (
        "DoubleExponential",
        ("tau_1", "f_1", "amp_1", "tau_2", "f_2", "amp_2", "a", "pi"),
        (7.22, 0.03, 0.1, 7.4, 0.12, 0.1, 0.1, math.pi),
    ),
    "FirstOrderVolterra": (
        "FirstOrderVolterra",
        ("tau_s", "tau_f", "k_1", "V_0"),
        (0.8, 0.4, 5.6, 0.02),
    ),
    "MixtureOfGammas": (
        "MixtureOfGammas",
        ("a_1", "a_2", "l", "c", "gamma_a_1", "gamma_a_2"),
        (6.0, 13.0, 1.0, 0.4, 1.0, 1.0),
    ),
}

# Nominal Balloon-Windkessel parameter attributes matching cph_balloon_windkessel.hpp.
_BW_PARAM_DEFAULTS = (
    ("signal_decay_s", 0.65),
    ("flow_feedback_s2", 0.41),
    ("transit_time_s", 0.98),
    ("grubb_exponent", 0.32),
    ("resting_extraction", 0.4),
    ("intravascular_ratio", 0.5),
    ("frequency_offset_hz", 40.3),
    ("relaxation_rate_per_s", 25.0),
    ("echo_time_s", 0.04),
    ("resting_blood_volume", 0.04),
)

_CLASSIC_STOCK_MONITOR_KIND_NAMES = (
    "TemporalAverage",
    "AfferentCouplingTemporalAverage",
    "GlobalAverage",
    "SpatialAverage",
)

_BOLD_MONITOR_KIND_NAMES = (
    "Bold",
    "BoldRegionROI",
)

_PROJECTION_MONITOR_KIND_NAMES = (
    "Projection",
    "EEG",
    "MEG",
    "iEEG",
)

# Models that actually consume `local_coupling` in Python dfun (17 generated
# models in dfungen._LOCAL_COUPLING_SPEC + 2 hand-written Zerlaut models).
_LOCAL_COUPLING_MODELS = frozenset(dfungen._LOCAL_COUPLING_SPEC.keys()) | frozenset(
    {"ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder"}
)

# Stock separable analytic temporal equations evaluated on-the-fly in C++ (O(1) memory).
_ANALYTIC_STIM_EQUATION_NAMES = frozenset(
    {
        "Linear",
        "Sinusoid",
        "Cosine",
        "PulseTrain",
        "Alpha",
        "GeneralizedSigmoid",
        "Gaussian",
        "DoubleGaussian",
        "Sigmoid",
    }
)


def _coupling_kind_none():
    """Return ``ir.CouplingKind.None`` without colliding with Python's ``None`` keyword."""
    for attr in ("None", "None_", "Passthrough"):
        val = getattr(ir.CouplingKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.CouplingKind does not define a None/Passthrough value")


def _noise_kind_disabled():
    """Return ``ir.NoiseKind.Disabled`` (with fallback to ``None``)."""
    for attr in ("Disabled", "None", "None_"):
        val = getattr(ir.NoiseKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.NoiseKind does not define Disabled/None")


def _rng_kind_disabled():
    """Return ``ir.RngKind.Disabled`` (with fallback to ``None``)."""
    for attr in ("Disabled", "None", "None_"):
        val = getattr(ir.RngKind, attr, None)
        if val is not None:
            return val
    raise AttributeError("ir.RngKind does not define Disabled/None")


def _classic_stock_monitor_kinds():
    """Return the set of ``ir.MonitorKind`` values backed by ``WindowAvgMon``."""
    kinds = set()
    for name in _CLASSIC_STOCK_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


def _bold_monitor_kinds():
    """Return the set of ``ir.MonitorKind`` values backed by ``HrfBoldMon``."""
    kinds = set()
    for name in _BOLD_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


def _projection_monitor_kinds():
    """Return the set of ``ir.MonitorKind`` values backed by ``ProjectionMon``."""
    kinds = set()
    for name in _PROJECTION_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


def _model_uses_local_coupling(model_info) -> bool:
    """Return ``True`` iff the model's C++/Python ``dfun`` consumes ``local_coupling``."""
    n_lc = int(getattr(model_info, "n_lc_channels", 0) or 0)
    if n_lc > 0:
        return True
    return str(getattr(model_info, "name", "")) in _LOCAL_COUPLING_MODELS


def _model_has_nonint_vars(model) -> bool:
    """Safely check whether *model* defines non-integrated state variables."""
    try:
        if bool(getattr(model, "has_nonint_vars", False)):
            return True
    except TypeError:
        pass
    nonint = getattr(model, "non_integrated_variables", None)
    if nonint is not None and len(nonint) > 0:
        return True
    sv_mask = getattr(model, "state_variable_mask", None)
    if sv_mask is not None:
        mb = np.asarray(sv_mask, dtype=bool).ravel()
        if mb.size > 0 and not np.all(mb):
            return True
    return False


def _expected_derived_size(model_info, n_modes: int) -> int:
    """Compute expected ``derived_data`` length, supporting dynamic ``n_modes`` for ReducedSet*."""
    name = str(getattr(model_info, "name", ""))
    nm = int(n_modes)
    if name == "ReducedSetFitzHughNagumo":
        if nm < 1:
            raise ValueError(f"{name}: number_of_modes must be >= 1, got {nm}")
        return 6 * nm + 3 * nm * nm
    if name == "ReducedSetHindmarshRose":
        if nm < 1:
            raise ValueError(f"{name}: number_of_modes must be >= 1, got {nm}")
        return 12 * nm + 3 * nm * nm
    return int(getattr(model_info, "derived_size", 0) or 0)


def _is_stock_analytic_temporal_equation(eq) -> bool:
    """Return ``True`` iff *eq* is an unmodified stock separable analytic stimulus equation."""
    if eq is None:
        return False
    eq_cls = type(eq)
    if eq_cls.__name__ not in _ANALYTIC_STIM_EQUATION_NAMES:
        return False
    if not eq_cls.__module__.startswith("tvb.datatypes.equations"):
        return False
    if "evaluate" in vars(eq):
        return False
    return True


def _extract_mt_state(random_stream) -> ir.NumPyMT19937State:
    """Convert a ``numpy.random.RandomState`` into ``ir.NumPyMT19937State``."""
    algo, key, pos, has_gauss, cached_gauss = random_stream.get_state()
    if algo != "MT19937":
        raise ValueError(
            f"Unsupported RandomState algorithm {algo!r}; expected 'MT19937'."
        )
    return ir.NumPyMT19937State(
        key=np.ascontiguousarray(key, dtype=np.uint32),
        pos=int(pos),
        has_gauss=int(has_gauss),
        cached_gauss=float(cached_gauss),
    )


def _sync_noise_from_runner(
    nz, runner, si: int, compiled_sn, model, *, sync_mt: bool = True
) -> None:
    """Write ``IrRunner`` NumPyMT19937 and coloured OU ``_eta`` state back to *nz*."""
    if nz is None:
        return
    if sync_mt:
        rs = getattr(nz, "random_stream", None)
        if rs is not None and hasattr(runner, "get_mt_state"):
            mt = runner.get_mt_state(si)
            rs.set_state(
                (
                    "MT19937",
                    np.ascontiguousarray(mt.key, dtype=np.uint32),
                    int(mt.pos),
                    int(mt.has_gauss),
                    float(mt.cached_gauss),
                )
            )
    ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
    if ntau > 0.0 and hasattr(runner, "get_ou_eta"):
        eta_flat = np.asarray(runner.get_ou_eta(si), dtype=np.float64).ravel()
        if eta_flat.size > 0:
            n_int_svar = int(
                getattr(compiled_sn, "n_int_svar", getattr(model, "nintvar", model.nvar))
            )
            n_nodes = int(compiled_sn.n_nodes)
            n_modes = int(compiled_sn.n_modes)
            expected_shape = (n_int_svar, n_nodes, n_modes)
            if eta_flat.size == int(np.prod(expected_shape)):
                nz._eta = eta_flat.reshape(expected_shape).copy()
            elif (
                getattr(nz, "_eta", None) is not None
                and eta_flat.size == np.asarray(nz._eta).size
            ):
                nz._eta = eta_flat.reshape(np.asarray(nz._eta).shape).copy()
            else:
                nz._eta = eta_flat.copy()


def _lower_equation(eq) -> ir.EquationSpec:
    """Lower a ``tvb.datatypes.equations`` instance to a typed ``ir.EquationSpec``."""
    if isinstance(eq, ir.EquationSpec):
        return eq
    if eq is None:
        return ir.EquationSpec(
            kind=ir.EquationKind.Linear,
            params=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )

    eq_name = type(eq).__name__
    entry = _EQUATION_PARAM_TABLE.get(eq_name)
    if entry is None:
        raise NotImplementedError(
            f"Unsupported equation class {eq_name!r} for cpp_hybrid IR."
        )
    kind_name, param_names, defaults = entry
    eq_params = getattr(eq, "parameters", None) or {}
    packed = [0.0] * 8
    for idx, (pname, default_val) in enumerate(zip(param_names, defaults)):
        raw = eq_params.get(pname, default_val)
        arr = np.asarray(raw)
        if arr.size != 1:
            raise ValueError(
                f"Equation {eq_name}.{pname} must be scalar, got shape {arr.shape}."
            )
        fval = float(arr.ravel()[0])
        if not math.isfinite(fval):
            raise ValueError(
                f"Equation {eq_name}.{pname} must be finite, got {fval!r}."
            )
        packed[idx] = fval
    return ir.EquationSpec(
        kind=getattr(ir.EquationKind, kind_name),
        params=packed,
    )


def _broadcast_nsig_array(
    nsig_raw,
    n_svar: int,
    n_nodes: int,
    n_modes: int,
    state_variable_mask=None,
    *,
    classic_broadcast: bool = False,
) -> np.ndarray:
    """Broadcast TVB ``noise.nsig`` cleanly to ``(n_svar, n_nodes, n_modes)`` float32.

    When ``classic_broadcast=True`` (configured classic ``Simulator`` after
    ``_configure_integrator_noise``), uses exact NumPy right-aligned broadcasting
    matching Python ``noise.gfun(X) * dW`` without ambiguous axis guessing.
    """
    target_shape = (int(n_svar), int(n_nodes), int(n_modes))
    arr_f64 = np.asarray(nsig_raw, dtype=np.float64)
    if arr_f64.size == 0:
        raise ValueError("noise.nsig must be non-empty.")
    if not np.all(np.isfinite(arr_f64)):
        raise ValueError("noise.nsig entries must be finite.")
    if np.any(arr_f64 < 0.0):
        raise ValueError("noise.nsig entries must be >= 0.")
    arr = arr_f64.astype(np.float32, copy=False)

    if arr.ndim == 0 or arr.size == 1:
        val = float(arr.ravel()[0])
        return np.full(target_shape, val, dtype=np.float32)

    mask_bool = None
    if state_variable_mask is not None:
        mb = np.asarray(state_variable_mask, dtype=bool).ravel()
        if mb.size == int(n_svar) and not np.all(mb):
            mask_bool = mb

    if mask_bool is not None:
        n_int = int(mask_bool.sum())
        if (not classic_broadcast and arr.shape[0] == n_int) or (
            classic_broadcast and arr.ndim == 3 and arr.shape[0] == n_int
        ):
            sub = _broadcast_nsig_array(
                arr, n_int, n_nodes, n_modes, None, classic_broadcast=classic_broadcast
            )
            full = np.zeros(target_shape, dtype=np.float32)
            full[mask_bool, :, :] = sub
            return np.ascontiguousarray(full, dtype=np.float32)

    if not classic_broadcast:
        if arr.ndim == 1:
            if arr.shape == (n_svar,):
                arr = arr.reshape((n_svar, 1, 1))
            elif arr.shape == (n_nodes,):
                arr = arr.reshape((1, n_nodes, 1))
            elif arr.shape == (n_modes,):
                arr = arr.reshape((1, 1, n_modes))
        elif arr.ndim == 2:
            if arr.shape == (n_svar, n_nodes):
                arr = arr.reshape((n_svar, n_nodes, 1))
            elif arr.shape == (n_svar, 1):
                arr = arr.reshape((n_svar, 1, 1))
            elif arr.shape == (1, n_nodes):
                arr = arr.reshape((1, n_nodes, 1))
            elif arr.shape == (n_nodes, n_modes):
                arr = arr.reshape((1, n_nodes, n_modes))

    try:
        out = np.broadcast_to(arr, target_shape).copy()
    except ValueError as exc:
        raise ValueError(
            f"Incompatible noise.nsig shape {np.asarray(nsig_raw).shape} "
            f"for target shape {target_shape}."
        ) from exc
    return np.ascontiguousarray(out, dtype=np.float32)


def _lower_noise(
    noise,
    n_svar: int,
    n_nodes: int,
    n_modes: int,
    rng_mode: str = "numpy",
    *,
    state_variable_mask=None,
    classic_broadcast: bool = False,
) -> ir.NoiseSpec:
    """Lower a TVB ``Noise`` instance to a typed ``ir.NoiseSpec``."""
    spec = ir.NoiseSpec()
    if noise is None:
        spec.kind = _noise_kind_disabled()
        spec.rng_kind = _rng_kind_disabled()
        return spec

    if isinstance(noise, ir.NoiseSpec):
        return noise

    if rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )

    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if isinstance(noise, tvb_noise.Multiplicative):
        eq = getattr(noise, "b", None)
        if isinstance(eq, tvb_eq.HRFKernelEquation):
            raise NotImplementedError(
                f"HRFKernelEquation {type(eq).__name__!r} cannot be used as pointwise "
                "Multiplicative.b noise equation (array-wide normalization is ill-defined pointwise)."
            )
        spec.kind = ir.NoiseKind.Multiplicative
        spec.mul_equation = _lower_equation(eq)
    elif isinstance(noise, tvb_noise.Additive):
        spec.kind = ir.NoiseKind.Additive
    else:
        raise NotImplementedError(
            f"Unsupported noise class {type(noise).__name__} for cpp_hybrid IR."
        )

    nsig_full = _broadcast_nsig_array(
        noise.nsig,
        int(n_svar),
        int(n_nodes),
        int(n_modes),
        state_variable_mask=state_variable_mask,
        classic_broadcast=classic_broadcast,
    )
    spec.nsig = nsig_full.ravel()

    ntau_arr = np.asarray(getattr(noise, "ntau", 0.0), dtype=np.float64).ravel()
    if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
        raise ValueError(f"noise.ntau must be a finite scalar >= 0, got {getattr(noise, 'ntau', None)!r}.")
    ntau = float(ntau_arr[0])
    spec.ntau = ntau
    spec.seed = int(getattr(noise, "noise_seed", 42))

    if rng_mode == "numpy":
        spec.rng_kind = ir.RngKind.NumPyMT19937
        rs = getattr(noise, "random_stream", None)
        if rs is not None:
            spec.mt_state = _extract_mt_state(rs)
            spec.has_mt_state = True
        else:
            spec.has_mt_state = False
    else:
        spec.rng_kind = ir.RngKind.Philox4x32
        spec.has_mt_state = False

    if ntau > 0.0:
        eta = getattr(noise, "_eta", None)
        if eta is not None:
            spec.init_eta = np.ascontiguousarray(eta, dtype=np.float64).ravel()

    return spec


def _lower_obsnoise(
    obsnoise,
    n_voi: int,
    n_sensors: int,
    *,
    profile: ir.ScientificProfile,
    rng_mode: str = "numpy",
) -> ir.NoiseSpec:
    """Lower a ``Projection``/``EEG``/``MEG``/``iEEG`` ``obsnoise`` instance."""
    spec = ir.NoiseSpec()
    if obsnoise is None:
        spec.kind = _noise_kind_disabled()
        spec.rng_kind = _rng_kind_disabled()
        return spec

    if isinstance(obsnoise, ir.NoiseSpec):
        return obsnoise

    if rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )

    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if profile == ir.ScientificProfile.ClassicCompat:
        # Classic Projection.sample() adds obsnoise.generate(shape=sample.shape)
        # directly without multiplying by obsnoise.gfun(); leaving nsig empty
        # signals ProjectionMon to use unit gain g = 1.0.
        spec.kind = ir.NoiseKind.Additive
        spec.nsig = np.zeros(0, dtype=np.float32)
    else:
        if isinstance(obsnoise, tvb_noise.Multiplicative):
            eq = getattr(obsnoise, "b", None)
            if isinstance(eq, tvb_eq.HRFKernelEquation):
                raise NotImplementedError(
                    f"HRFKernelEquation {type(eq).__name__!r} cannot be used as pointwise "
                    "Multiplicative.b observation noise equation."
                )
            spec.kind = ir.NoiseKind.Multiplicative
            spec.mul_equation = _lower_equation(eq)
        elif isinstance(obsnoise, tvb_noise.Additive):
            spec.kind = ir.NoiseKind.Additive
        else:
            raise NotImplementedError(
                f"Unsupported obsnoise class {type(obsnoise).__name__} for cpp_hybrid IR."
            )
        nsig_raw = getattr(obsnoise, "nsig", None)
        if nsig_raw is None:
            spec.nsig = np.zeros(0, dtype=np.float32)
        else:
            arr_f64 = np.asarray(nsig_raw, dtype=np.float64)
            if arr_f64.size == 0 or not np.all(np.isfinite(arr_f64)) or np.any(arr_f64 < 0.0):
                raise ValueError("obsnoise.nsig entries must be non-empty, finite, and >= 0.")
            arr = arr_f64.astype(np.float32, copy=False)
            if arr.size == 1:
                spec.nsig = np.ascontiguousarray(arr.ravel(), dtype=np.float32)
            elif arr.ndim == 1 and (arr.size == n_sensors or arr.size == n_voi):
                spec.nsig = np.ascontiguousarray(arr, dtype=np.float32)
            elif n_voi > 0 and n_sensors > 0:
                if arr.shape == (n_sensors, n_voi):
                    spec.nsig = np.ascontiguousarray(arr.T, dtype=np.float32).ravel()
                else:
                    spec.nsig = np.ascontiguousarray(
                        np.broadcast_to(arr, (n_voi, n_sensors)).copy(),
                        dtype=np.float32,
                    ).ravel()
            else:
                spec.nsig = np.ascontiguousarray(arr.ravel(), dtype=np.float32)

    ntau_arr = np.asarray(getattr(obsnoise, "ntau", 0.0), dtype=np.float64).ravel()
    if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
        raise ValueError(f"obsnoise.ntau must be a finite scalar >= 0, got {getattr(obsnoise, 'ntau', None)!r}.")
    ntau = float(ntau_arr[0])
    spec.ntau = ntau
    spec.seed = int(getattr(obsnoise, "noise_seed", 42))

    if rng_mode == "numpy":
        spec.rng_kind = ir.RngKind.NumPyMT19937
        rs = getattr(obsnoise, "random_stream", None)
        if rs is not None:
            spec.mt_state = _extract_mt_state(rs)
            spec.has_mt_state = True
        else:
            spec.has_mt_state = False
    else:
        spec.rng_kind = ir.RngKind.Philox4x32
        spec.has_mt_state = False

    if ntau > 0.0:
        eta = getattr(obsnoise, "_eta", None)
        if eta is not None:
            eta_arr = np.asarray(eta, dtype=np.float64)
            if n_voi > 0 and n_sensors > 0:
                if eta_arr.shape == (n_sensors, n_voi):
                    spec.init_eta = np.ascontiguousarray(eta_arr, dtype=np.float64).ravel()
                elif eta_arr.shape == (n_sensors, 1) or (
                    eta_arr.ndim == 1 and eta_arr.size == n_sensors
                ):
                    spec.init_eta = np.ascontiguousarray(
                        np.broadcast_to(
                            eta_arr.reshape((n_sensors, 1)), (n_sensors, n_voi)
                        ).copy(),
                        dtype=np.float64,
                    ).ravel()
                elif eta_arr.size == n_sensors * n_voi:
                    spec.init_eta = np.ascontiguousarray(
                        eta_arr.reshape((n_sensors, n_voi)), dtype=np.float64
                    ).ravel()
            else:
                spec.init_eta = np.ascontiguousarray(eta_arr, dtype=np.float64).ravel()

    return spec


@dataclasses.dataclass(frozen=True)
class _CustomModelInfo:
    """Model metadata adapter for runtime ``dfungen``-compiled custom models."""

    name: str
    id: int
    n_svar: int
    n_cvar: int
    n_parm: int
    parm_names: Tuple[str, ...]
    derived_size: int = 0
    n_lc_channels: int = 0
    custom_kernel: object = None


_CUSTOM_DFUN_CACHE: Dict[Tuple[str, int], object] = {}


def _lookup_model_info(model, *, allow_custom: bool = False):
    """Resolve a TVB model instance against ``ir.ModelRegistry`` (or runtime ``dfungen``)."""
    model_name = type(model).__name__
    info = ir.find_model_by_name(model_name)
    if info is not None:
        return info
    if not allow_custom:
        raise NotImplementedError(
            f"Model {model_name!r} is not registered in cpp_hybrid ModelRegistry."
        )
    # Lazy import avoids circularity between backend.py and ir_adapters.py.
    from tvb.simulator.backend.cpp_hybrid.backend import CppHybridBackend

    entry = CppHybridBackend._ensure_generic_dfuns(model)
    if model_name not in entry.ids:
        raise NotImplementedError(
            f"CppHybridBackend does not support {model_name}"
        )
    model_id = int(entry.ids[model_name])
    meta = entry.metadata[model_name]
    parm_names = CppHybridBackend._packing_parm_names(model, meta)
    CppHybridBackend._check_dfun_signature(model, meta)
    n_svar = int(meta["n_svar"])
    n_cvar = int(meta["n_cvar"])
    n_parm = len(parm_names)
    signature = str(meta.get("signature") or "")
    lib_path = str(entry.lib_path)

    cache_key = (lib_path, model_id)
    custom_handle = _CUSTOM_DFUN_CACHE.get(cache_key)
    if custom_handle is None:
        custom_handle = ir.CustomDfunHandle.load(
            lib_path,
            "cph_generic_dfun",
            model_name,
            model_id,
            n_svar,
            n_cvar,
            n_parm,
            signature,
        )
        _CUSTOM_DFUN_CACHE[cache_key] = custom_handle

    return _CustomModelInfo(
        name=model_name,
        id=model_id,
        n_svar=n_svar,
        n_cvar=n_cvar,
        n_parm=n_parm,
        parm_names=tuple(str(p) for p in parm_names),
        derived_size=0,
        n_lc_channels=0,
        custom_kernel=custom_handle,
    )


def _pack_model_params(model, n_nodes: int, model_info=None) -> np.ndarray:
    """Pack model parameters in ``model_info.parm_names`` order to ``(n_nodes, n_parm)`` float32.

    Supports ``'<attr>:<idx>'`` array-element expansion (Zerlaut ``P_e:k`` / ``P_i:k``,
    CerebellarMF ``P_grc:k`` / etc.), broadcasts scalar/length-1 attributes across
    *n_nodes*, and preserves per-node spatial parameter vectors.
    """
    if model_info is None:
        model_info = _lookup_model_info(model, allow_custom=True)
    names = [str(p) for p in model_info.parm_names]
    n_nodes = int(n_nodes)
    n_parm = len(names)
    out = np.empty((n_nodes, n_parm), dtype=np.float32)
    model_name = type(model).__name__

    # Track total coefficient counts for indexed polynomial tables (e.g. Zerlaut
    # P_e/P_i with 10 entries, CerebellarMF P_* with 5 entries) so a column vector
    # reshaped by Simulator._spatialize_model_parameters() when n_nodes == n_coeff
    # is unpacked as coefficient `raw[idx, 0]` rather than misread as per-node.
    indexed_counts: Dict[str, int] = {}
    for key in names:
        if ":" in key:
            base, idx_s = key.split(":", 1)
            indexed_counts[base] = max(indexed_counts.get(base, 0), int(idx_s) + 1)

    for col_i, key in enumerate(names):
        if ":" in key:
            base, idx_s = key.split(":", 1)
            idx = int(idx_s)
            n_coeff = indexed_counts.get(base, idx + 1)
            raw = np.asarray(getattr(model, base), dtype=np.float32)
            is_zerlaut_poly = (
                model_name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder")
                and base in ("P_e", "P_i")
            )
            if is_zerlaut_poly:
                if raw.shape == (10,):
                    out[:, col_i] = float(raw[idx])
                elif raw.shape == (10, 1):
                    out[:, col_i] = float(raw[idx, 0])
                else:
                    raise ValueError(
                        f"{model_name}.{base}: expected shape (10,) or (10, 1), "
                        f"got {raw.shape}"
                    )
                continue
            if raw.ndim == 1:
                if idx >= raw.size:
                    raise ValueError(
                        f"{model_name}.{base}: index {idx} out of range "
                        f"for shape {raw.shape}"
                    )
                out[:, col_i] = float(raw[idx])
            elif (
                raw.ndim == 2
                and raw.shape[1] == 1
                and n_coeff > 1
                and raw.shape[0] >= n_coeff
                and raw.shape[0] > idx
            ):
                out[:, col_i] = float(raw[idx, 0])
            elif raw.ndim == 2 and raw.shape[0] == n_nodes and raw.shape[1] > idx:
                out[:, col_i] = raw[:, idx]
            elif raw.ndim == 2 and raw.shape[0] == 1 and raw.shape[1] > idx:
                out[:, col_i] = float(raw[0, idx])
            else:
                raise ValueError(
                    f"{model_name}.{base}: expected 1D coefficient array "
                    f"or (n_nodes={n_nodes}, n_coeff) with n_coeff > {idx}, "
                    f"got shape {raw.shape}"
                )
        else:
            val = getattr(model, key, None)
            if val is None and hasattr(model, "update_derived_parameters"):
                model.update_derived_parameters()
                val = getattr(model, key, None)
            if val is None:
                raise ValueError(
                    f"{model_name}.{key}: parameter attribute is missing or None "
                    f"(did you call model.configure()?)"
                )
            raw = np.asarray(val, dtype=np.float32)
            flat = raw.ravel()
            if flat.size == 1:
                out[:, col_i] = float(flat[0])
            elif flat.size == n_nodes and (
                raw.ndim <= 1 or raw.squeeze().ndim <= 1
            ):
                out[:, col_i] = flat
            else:
                raise ValueError(
                    f"{model_name}.{key}: expected length 1 or {n_nodes} "
                    f"(n_nodes), got shape {raw.shape} (size {flat.size})"
                )

    return np.ascontiguousarray(out, dtype=np.float32)


def _extract_voi_specs(model) -> List[ir.VoiTerm]:
    """Parse ``model.variables_of_interest`` into typed ``ir.VoiTerm`` entries."""
    svar_names = tuple(str(s) for s in model.state_variables)
    terms: List[ir.VoiTerm] = []
    for voi in model.variables_of_interest:
        if isinstance(voi, (int, np.integer)):
            terms.append(ir.VoiTerm(ir.VoiOp.Select, int(voi), 0))
            continue
        expr = str(voi).replace(" ", "")
        if expr in svar_names:
            terms.append(ir.VoiTerm(ir.VoiOp.Select, svar_names.index(expr), 0))
        elif "+" in expr[1:]:
            lhs, rhs = expr.split("+", 1)
            if lhs not in svar_names or rhs not in svar_names:
                raise ValueError(
                    f"Unsupported variables_of_interest expression {voi!r} "
                    f"for {type(model).__name__} (state_variables={svar_names})"
                )
            terms.append(
                ir.VoiTerm(ir.VoiOp.Sum, svar_names.index(lhs), svar_names.index(rhs))
            )
        elif "-" in expr[1:]:
            lhs, rhs = expr.split("-", 1)
            if lhs not in svar_names or rhs not in svar_names:
                raise ValueError(
                    f"Unsupported variables_of_interest expression {voi!r} "
                    f"for {type(model).__name__} (state_variables={svar_names})"
                )
            terms.append(
                ir.VoiTerm(ir.VoiOp.Diff, svar_names.index(lhs), svar_names.index(rhs))
            )
        else:
            raise ValueError(
                f"Unsupported variables_of_interest expression {voi!r} "
                f"for {type(model).__name__} (state_variables={svar_names})"
            )
    return terms


def _extract_cfun_params_array(
    cfun,
    n_src_cvars: int = 1,
    *,
    broadcast_shape: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Pack coupling function scalar parameters in C++ kernel slot order.

    Rejects non-uniform per-node/spatialized coupling parameter arrays instead
    of silently truncating to element ``[0]``. When *broadcast_shape* is given,
    also verifies NumPy broadcast compatibility of uniform multi-element arrays
    against ``(n_cvar, n_nodes, n_modes)``.
    """
    cfun_name = type(cfun).__name__
    if cfun_name not in _IR_CFUN_PARAM_ATTRS:
        raise NotImplementedError(
            f"Unsupported coupling class {cfun_name!r} for cpp_hybrid IR."
        )
    attrs = _IR_CFUN_PARAM_ATTRS[cfun_name]
    params = np.zeros(max(idx for _, idx in attrs) + 1, dtype=np.float32)
    for attr_name, idx in attrs:
        val = getattr(cfun, attr_name, None)
        if val is None:
            if cfun_name == "Kuramoto" and attr_name == "inv_N":
                params[idx] = (1.0 / float(n_src_cvars)) if n_src_cvars > 0 else 1.0
            else:
                params[idx] = 1.0
        else:
            arr = np.asarray(val)
            flat = arr.ravel()
            if flat.size == 0:
                raise ValueError(
                    f"Coupling {cfun_name}.{attr_name} must be non-empty."
                )
            if flat.size > 1 and not np.all(flat == flat[0]):
                raise NotImplementedError(
                    f"Coupling {cfun_name}.{attr_name} has non-uniform array values "
                    f"(shape {arr.shape}); spatialized/per-node coupling parameters "
                    "are not supported by cpp_hybrid IR."
                )
            if broadcast_shape is not None and arr.ndim > 0 and flat.size > 1:
                try:
                    np.broadcast_to(arr, broadcast_shape)
                except ValueError as exc:
                    raise ValueError(
                        f"Coupling {cfun_name}.{attr_name} shape {arr.shape} is not "
                        f"broadcast-compatible with {broadcast_shape}."
                    ) from exc
            fval = float(flat[0])
            if not math.isfinite(fval):
                raise ValueError(
                    f"Coupling {cfun_name}.{attr_name} must be finite, got {fval!r}."
                )
            params[idx] = fval
    return np.ascontiguousarray(params, dtype=np.float32)


def _pack_classic_coupling(
    cfun,
    n_src_cvars: int = 1,
    *,
    broadcast_shape: Optional[Tuple[int, int, int]] = None,
) -> Tuple[ir.CouplingKind, np.ndarray]:
    """Map a classic ``tvb.simulator.coupling`` instance to ``(CouplingKind, params)``."""
    if cfun is None:
        return _coupling_kind_none(), np.zeros(0, dtype=np.float32)

    cfun_name = type(cfun).__name__
    params = _extract_cfun_params_array(
        cfun, n_src_cvars=n_src_cvars, broadcast_shape=broadcast_shape
    )

    if cfun_name == "Linear":
        return ir.CouplingKind.Linear, params
    if cfun_name == "Scaling":
        return ir.CouplingKind.Scaling, params
    if cfun_name == "Sigmoidal":
        return ir.CouplingKind.Sigmoidal, params
    if cfun_name == "Difference":
        return ir.CouplingKind.Difference, params
    if cfun_name == "Kuramoto":
        return ir.CouplingKind.Kuramoto, params
    if cfun_name == "HyperbolicTangent":
        return ir.CouplingKind.HyperbolicTangent, params
    if cfun_name == "SigmoidalJansenRit":
        if int(n_src_cvars) != 2:
            raise ValueError(
                f"SigmoidalJansenRit requires exactly 2 coupling variables (len(model.cvar) == 2), "
                f"got {int(n_src_cvars)}."
            )
        return ir.CouplingKind.SigmoidalJansenRit, params
    if cfun_name == "PreSigmoidal":
        dyn_arr = np.asarray(getattr(cfun, "dynamic", False)).ravel()
        if dyn_arr.size == 0 or (dyn_arr.size > 1 and not np.all(dyn_arr == dyn_arr[0])):
            raise NotImplementedError(
                "PreSigmoidal.dynamic must be a uniform scalar boolean."
            )
        is_dynamic = bool(dyn_arr[0])
        if is_dynamic:
            if int(n_src_cvars) < 2:
                raise ValueError(
                    f"PreSigmoidal(dynamic=True) requires at least 2 coupling variables "
                    f"(len(model.cvar) >= 2), got {int(n_src_cvars)}."
                )
            return ir.CouplingKind.PreSigmoidalClassicDynamic, params
        params_static = params.copy()
        params_static[5] = 0.0
        return ir.CouplingKind.PreSigmoidal, params_static

    raise NotImplementedError(
        f"Unsupported classic coupling class {cfun_name!r} for cpp_hybrid IR."
    )


def _pack_hybrid_coupling(cfun, n_src_cvars: int = 1) -> Tuple[ir.CouplingKind, np.ndarray]:
    """Map a hybrid ``tvb.simulator.hybrid.coupling`` instance to ``(CouplingKind, params)``."""
    if cfun is None:
        return _coupling_kind_none(), np.zeros(0, dtype=np.float32)

    cfun_name = type(cfun).__name__
    params = _extract_cfun_params_array(cfun, n_src_cvars=n_src_cvars)

    if cfun_name == "Linear":
        return ir.CouplingKind.Linear, params
    if cfun_name == "Scaling":
        return ir.CouplingKind.Scaling, params
    if cfun_name == "Sigmoidal":
        return ir.CouplingKind.Sigmoidal, params
    if cfun_name == "Difference":
        return ir.CouplingKind.Difference, params
    if cfun_name == "Kuramoto":
        return ir.CouplingKind.Kuramoto, params
    if cfun_name == "HyperbolicTangent":
        return ir.CouplingKind.HyperbolicTangent, params
    if cfun_name == "SigmoidalJansenRit":
        use_classic = bool(np.asarray(getattr(cfun, "use_classic", 1)).ravel()[0])
        if use_classic and int(n_src_cvars) == 2:
            return ir.CouplingKind.SigmoidalJansenRit, params
        if use_classic:
            params = params.copy()
            params[0] *= params[0]
        return ir.CouplingKind.SigmoidalJansenRitLegacy, params
    if cfun_name == "PreSigmoidal":
        is_dynamic = bool(np.asarray(getattr(cfun, "dynamic", 0)).ravel()[0])
        if is_dynamic and int(n_src_cvars) >= 2:
            return ir.CouplingKind.PreSigmoidalHybridDynamic, params
        return ir.CouplingKind.PreSigmoidal, params[:5].copy()

    raise NotImplementedError(
        f"Unsupported hybrid coupling class {cfun_name!r} for cpp_hybrid IR."
    )


def _lower_integrator(integ) -> ir.IntegratorKind:
    """Map a TVB integrator instance to ``ir.IntegratorKind``."""
    from tvb.simulator import integrators as tvb_integ

    if isinstance(integ, tvb_integ.SciPyODEBase):
        raise NotImplementedError(
            f"cpp_hybrid IR does not support SciPy adaptive integrator {type(integ).__name__}."
        )
    if isinstance(integ, tvb_integ.EulerStochastic):
        return ir.IntegratorKind.EulerStochastic
    if isinstance(integ, tvb_integ.EulerDeterministic):
        return ir.IntegratorKind.Euler
    if isinstance(integ, tvb_integ.HeunStochastic):
        return ir.IntegratorKind.HeunStochastic
    if isinstance(integ, tvb_integ.HeunDeterministic):
        return ir.IntegratorKind.Heun
    if isinstance(integ, tvb_integ.RungeKutta4thOrderDeterministic):
        return ir.IntegratorKind.RK4
    if isinstance(integ, tvb_integ.IdentityStochastic):
        return ir.IntegratorKind.IdentityStochastic
    if isinstance(integ, tvb_integ.Identity):
        return ir.IntegratorKind.Identity
    raise NotImplementedError(
        f"Unsupported integrator {type(integ).__name__} for cpp_hybrid IR."
    )


def _parse_scalar_bound(raw, label: str) -> Optional[float]:
    """Validate a single scalar state-variable bound entry (``None`` / ``NaN`` => unbounded)."""
    if raw is None:
        return None
    arr = np.asarray(raw)
    if arr.ndim > 0 and arr.size != 1:
        raise NotImplementedError(
            f"{label}: non-scalar per-node/per-mode state_variable_boundaries "
            f"(shape {arr.shape}) are not supported by cpp_hybrid IR."
        )
    if arr.size == 0:
        raise ValueError(f"{label}: empty bound entry.")
    val = float(arr.ravel()[0])
    if math.isnan(val):
        return None
    return val


def _extract_sv_bounds(
    model,
    n_svar: int,
    integrator=None,
    *,
    prefer_cached: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract float32 state variable bounds (NaN = unbounded).

    When *prefer_cached* is ``True`` (configured classic ``Simulator``), reads
    Python's cached ``integrator._bounded_integration_state_variable_indices`` /
    ``integrator._integration_state_variable_boundaries`` first when present so
    post-``configure()`` mutations match classic Python's
    ``integration_bound_and_clamp()``. Otherwise reads
    ``integrator.bounded_state_variable_indices`` /
    ``integrator.state_variable_boundaries`` and falls back to
    ``model.state_variable_boundaries``.
    """
    n_svar_i = int(n_svar)
    sv_lo = np.full(n_svar_i, np.nan, dtype=np.float32)
    sv_hi = np.full(n_svar_i, np.nan, dtype=np.float32)
    any_bound = False

    if integrator is not None:
        use_cached_bounds = (
            prefer_cached
            and "_integration_state_variable_boundaries" in vars(integrator)
        )
        if use_cached_bounds:
            integ_bounds = getattr(
                integrator, "_integration_state_variable_boundaries", None
            )
            integ_idx = getattr(
                integrator, "_bounded_integration_state_variable_indices", None
            )
            if integ_bounds is None:
                return None, None
        else:
            integ_bounds = getattr(integrator, "state_variable_boundaries", None)
            integ_idx = getattr(integrator, "bounded_state_variable_indices", None)
        if integ_bounds is not None:
            bounds_arr = np.asarray(integ_bounds, dtype=object)
            if integ_idx is None:
                if bounds_arr.size > 0:
                    raise ValueError(
                        "integrator.state_variable_boundaries is set without "
                        "bounded_state_variable_indices."
                    )
            else:
                idx_arr = np.asarray(integ_idx).ravel()
                if idx_arr.size > 0:
                    if bounds_arr.ndim != 2 or bounds_arr.shape != (idx_arr.size, 2):
                        raise NotImplementedError(
                            f"integrator.state_variable_boundaries has unsupported shape "
                            f"{bounds_arr.shape} for {idx_arr.size} bounded indices; "
                            "expected 2D (n_bounded, 2) scalar bounds."
                        )
                    for pos, raw_idx in enumerate(idx_arr):
                        idx = int(raw_idx)
                        if idx < 0 or idx >= n_svar_i:
                            raise ValueError(
                                f"integrator.bounded_state_variable_indices[{pos}]={idx} "
                                f"out of range [0, {n_svar_i})."
                            )
                        lo_val = _parse_scalar_bound(
                            bounds_arr[pos, 0], f"integrator.state_variable_boundaries[{pos}, 0]"
                        )
                        hi_val = _parse_scalar_bound(
                            bounds_arr[pos, 1], f"integrator.state_variable_boundaries[{pos}, 1]"
                        )
                        if lo_val is not None:
                            if math.isinf(lo_val) and lo_val > 0.0:
                                raise ValueError("Invalid +inf lower state variable bound.")
                            if math.isfinite(lo_val) and abs(lo_val) <= _F32_MAX:
                                sv_lo[idx] = np.float32(lo_val)
                                any_bound = True
                        if hi_val is not None:
                            if math.isinf(hi_val) and hi_val < 0.0:
                                raise ValueError("Invalid -inf upper state variable bound.")
                            if math.isfinite(hi_val) and abs(hi_val) <= _F32_MAX:
                                sv_hi[idx] = np.float32(hi_val)
                                any_bound = True
                        if (
                            np.isfinite(sv_lo[idx])
                            and np.isfinite(sv_hi[idx])
                            and sv_lo[idx] > sv_hi[idx]
                        ):
                            raise ValueError(
                                f"Inverted state variable bounds for index {idx}: "
                                f"lo={sv_lo[idx]} > hi={sv_hi[idx]}."
                            )
                    if not any_bound:
                        return None, None
                    return sv_lo, sv_hi
                elif bounds_arr.size > 0:
                    raise ValueError(
                        "integrator.state_variable_boundaries is non-empty while "
                        "bounded_state_variable_indices is empty."
                    )
                elif use_cached_bounds:
                    return None, None

    svb = getattr(model, "state_variable_boundaries", None)
    if not svb:
        return None, None
    svar_names = tuple(str(s) for s in model.state_variables)
    for sv_name, bounds in svb.items():
        idx = svar_names.index(sv_name)
        lo_val = _parse_scalar_bound(bounds[0], f"model.state_variable_boundaries[{sv_name!r}][0]")
        hi_val = _parse_scalar_bound(bounds[1], f"model.state_variable_boundaries[{sv_name!r}][1]")
        if lo_val is not None:
            if math.isinf(lo_val) and lo_val > 0.0:
                raise ValueError(f"Invalid +inf lower bound for {sv_name!r}.")
            if math.isfinite(lo_val) and abs(lo_val) <= _F32_MAX:
                sv_lo[idx] = np.float32(lo_val)
                any_bound = True
        if hi_val is not None:
            if math.isinf(hi_val) and hi_val < 0.0:
                raise ValueError(f"Invalid -inf upper bound for {sv_name!r}.")
            if math.isfinite(hi_val) and abs(hi_val) <= _F32_MAX:
                sv_hi[idx] = np.float32(hi_val)
                any_bound = True
        if np.isfinite(sv_lo[idx]) and np.isfinite(sv_hi[idx]) and sv_lo[idx] > sv_hi[idx]:
            raise ValueError(
                f"Inverted state variable bounds for {sv_name!r}: "
                f"lo={sv_lo[idx]} > hi={sv_hi[idx]}."
            )
    if not any_bound:
        return None, None
    return sv_lo, sv_hi


def _extract_clamps(
    integrator,
    n_nodes: int,
    n_modes: int,
    n_svar: Optional[int] = None,
    *,
    prefer_cached: bool = False,
) -> Tuple[List[int], np.ndarray]:
    """Extract optional state variable clamps from an integrator."""
    use_cached_clamps = prefer_cached and (
        "_clamped_integration_state_variable_values" in vars(integrator)
        or "_integration_state_variable_clamp" in vars(integrator)
    )
    if use_cached_clamps:
        vals = getattr(integrator, "_clamped_integration_state_variable_values", None)
        if vals is None and "_integration_state_variable_clamp" in vars(integrator):
            vals = getattr(integrator, "_integration_state_variable_clamp", None)
        raw_idx = getattr(
            integrator, "_clamped_integration_state_variable_indices", None
        )
    else:
        vals = getattr(integrator, "clamped_state_variable_values", None)
        raw_idx = getattr(integrator, "clamped_state_variable_indices", None)
    if vals is None:
        return [], np.zeros(0, dtype=np.float32)
    if raw_idx is None:
        if np.asarray(vals).size > 0:
            raise ValueError(
                "integrator.clamped_state_variable_values is set without "
                "clamped_state_variable_indices."
            )
        return [], np.zeros(0, dtype=np.float32)
    cidx = np.asarray(raw_idx, dtype=np.int32).ravel()
    if cidx.size == 0:
        if np.asarray(vals).size > 0:
            raise ValueError(
                "integrator.clamped_state_variable_values is non-empty while "
                "clamped_state_variable_indices is empty."
            )
        return [], np.zeros(0, dtype=np.float32)
    if n_svar is not None:
        for pos, sv_i in enumerate(cidx):
            if int(sv_i) < 0 or int(sv_i) >= int(n_svar):
                raise ValueError(
                    f"integrator.clamped_state_variable_indices[{pos}]={int(sv_i)} "
                    f"out of range [0, {int(n_svar)})."
                )
    vals_arr = np.asarray(vals, dtype=np.float32)
    if not np.all(np.isfinite(vals_arr)):
        raise ValueError("integrator.clamped_state_variable_values must be finite.")
    cval = np.broadcast_to(
        vals_arr,
        (int(cidx.size), int(n_nodes), int(n_modes)),
    ).copy()
    return [int(i) for i in cidx], np.ascontiguousarray(cval, dtype=np.float32).ravel()


def _classic_history_to_csr(sim) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract CSR ``(weights, indices, indptr, idelays)`` from configured classic history."""
    from tvb.simulator import coupling as tvb_coupling

    hist = getattr(sim, "history", None)
    conn = sim.connectivity
    n_rois = int(conn.number_of_regions)

    # SparseCoupling subclasses read cached SparseHistory.nnz_weights / nnz_idelays
    # from sim.configure(); PreSigmoidal reads history.es_weights (a view of weights).
    if hist is not None and not isinstance(sim.coupling, tvb_coupling.PreSigmoidal):
        nnz_w = getattr(hist, "nnz_weights", None)
        nnz_d = getattr(hist, "nnz_idelays", None)
        nnz_r = getattr(hist, "nnz_row_el_idx", None)
        nnz_c = getattr(hist, "nnz_col_el_idx", None)
        if (
            nnz_w is not None
            and nnz_d is not None
            and nnz_r is not None
            and nnz_c is not None
        ):
            w_arr = np.asarray(nnz_w, dtype=np.float32).ravel()
            d_arr = np.asarray(nnz_d, dtype=np.int32).ravel()
            r_arr = np.asarray(nnz_r, dtype=np.int32).ravel()
            c_arr = np.asarray(nnz_c, dtype=np.int32).ravel()
            if w_arr.size == d_arr.size == r_arr.size == c_arr.size:
                nz = w_arr != 0.0
                if not np.all(nz):
                    w_arr = w_arr[nz]
                    d_arr = d_arr[nz]
                    r_arr = r_arr[nz]
                    c_arr = c_arr[nz]
                if r_arr.size > 1 and not np.all(r_arr[:-1] <= r_arr[1:]):
                    order = np.lexsort((c_arr, r_arr))
                    w_arr = w_arr[order]
                    d_arr = d_arr[order]
                    r_arr = r_arr[order]
                    c_arr = c_arr[order]
                counts = np.bincount(r_arr, minlength=n_rois).astype(np.int32)
                indptr = np.zeros(n_rois + 1, dtype=np.int32)
                np.cumsum(counts, out=indptr[1:])
                return (
                    np.ascontiguousarray(w_arr, dtype=np.float32),
                    np.ascontiguousarray(c_arr, dtype=np.int32),
                    indptr,
                    np.ascontiguousarray(d_arr, dtype=np.int32),
                )

    w_src = getattr(hist, "weights", None) if hist is not None else None
    d_src = getattr(hist, "delays", None) if hist is not None else None
    if w_src is None:
        w_src = conn.weights
    if d_src is None:
        d_src = conn.idelays
    return _dense_to_csr(w_src, d_src)


def _dense_to_csr(weights: np.ndarray, idelays: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense ``(n_tgt, n_src)`` weights and integer delays into zero-stripped CSR."""
    w = np.asarray(weights, dtype=np.float32)
    d = np.asarray(idelays, dtype=np.int32)
    if w.ndim != 2 or d.shape != w.shape:
        raise ValueError(
            f"Expected matching 2D weights and idelays matrices, got {w.shape} and {d.shape}."
        )
    n_tgt = int(w.shape[0])
    indptr = np.zeros(n_tgt + 1, dtype=np.int32)
    idx_chunks = []
    w_chunks = []
    d_chunks = []
    for row in range(n_tgt):
        cols = np.flatnonzero(w[row] != 0.0)
        if cols.size:
            idx_chunks.append(cols.astype(np.int32, copy=False))
            w_chunks.append(w[row, cols].astype(np.float32, copy=False))
            d_chunks.append(d[row, cols].astype(np.int32, copy=False))
        indptr[row + 1] = indptr[row] + int(cols.size)

    if idx_chunks:
        indices = np.ascontiguousarray(np.concatenate(idx_chunks), dtype=np.int32)
        w_data = np.ascontiguousarray(np.concatenate(w_chunks), dtype=np.float32)
        d_data = np.ascontiguousarray(np.concatenate(d_chunks), dtype=np.int32)
    else:
        indices = np.zeros(0, dtype=np.int32)
        w_data = np.zeros(0, dtype=np.float32)
        d_data = np.zeros(0, dtype=np.int32)
    return w_data, indices, indptr, d_data


def _monitor_voi_indices(mon, *, is_raw_base: bool = False) -> List[int]:
    """Resolve monitor VOI index selection (empty => all observed VOIs)."""
    if is_raw_base:
        return []
    voi = getattr(mon, "voi", None)
    if isinstance(voi, slice) or voi is None or np.asarray(voi).size == 0:
        voi = getattr(mon, "variables_of_interest", None)
    if isinstance(voi, slice) or voi is None or np.asarray(voi).size == 0:
        return []
    return [int(v) for v in np.asarray(voi).ravel()]


def _build_spatial_mean_from_mask(mask_raw) -> np.ndarray:
    """Build ``(n_areas, n_nodes)`` float32 spatial average matrix from a 1D integer mask."""
    mask = np.asarray(mask_raw, dtype=np.int64).ravel()
    n_nodes = int(mask.size)
    if n_nodes == 0:
        raise ValueError("SpatialAverage spatial_mask must be non-empty.")
    areas = np.unique(mask)
    n_areas = int(areas.size)
    if not np.all(areas == np.arange(n_areas)):
        raise ValueError(
            "SpatialAverage spatial_mask areas must be contiguous integers starting from 0."
        )
    spatial_sum = np.zeros((n_nodes, n_areas), dtype=np.float64)
    spatial_sum[np.arange(n_nodes), mask] = 1.0
    spatial_sum = spatial_sum.T
    nodes_per_area = np.sum(spatial_sum, axis=1, keepdims=True)
    return np.ascontiguousarray(spatial_sum / nodes_per_area, dtype=np.float32)


def _resolve_spatial_mean(mon, sim=None, subnet_hint=None) -> np.ndarray:
    """Resolve ``SpatialAverage`` ``(n_areas, n_nodes)`` float32 weights."""
    sm = getattr(mon, "spatial_mean", None)
    if sm is not None:
        sm_arr = np.ascontiguousarray(sm, dtype=np.float32)
        if sm_arr.ndim != 2:
            raise ValueError(
                f"SpatialAverage spatial_mean must be 2D, got shape {sm_arr.shape}."
            )
        return sm_arr

    mask = getattr(mon, "spatial_mask", None)
    if mask is None and sim is not None:
        from tvb.simulator.monitors import DefaultMasks

        if getattr(sim, "surface", None) is not None:
            mask = sim.surface.region_mapping
        else:
            conn = sim.connectivity
            default_mask = getattr(mon, "default_mask", DefaultMasks.CORTICAL)
            if default_mask == DefaultMasks.CORTICAL:
                mask = mon._support_bool_mask(conn.cortical)
            elif default_mask == DefaultMasks.HEMISPHERES:
                mask = mon._support_bool_mask(conn.hemispheres)
    if mask is None and subnet_hint is not None:
        mask = getattr(subnet_hint, "surface_region_mapping", None)
    if mask is None:
        raise ValueError(
            "SpatialAverage monitor must be configured before lowering "
            "(missing spatial_mean and spatial_mask)."
        )
    return _build_spatial_mean_from_mask(mask)


def _extract_projection_gain(mon) -> np.ndarray:
    """Extract 2D ``(n_sensors, n_src_nodes)`` float32 gain matrix from a Projection monitor.

    Always reads ``mon.gain`` explicitly without guessing ROI-vs-vertex source
    space from matrix shape.
    """
    gain_raw = getattr(mon, "_gain", None)
    if gain_raw is None:
        try:
            gain_raw = mon.gain
        except AttributeError:
            proj_obj = getattr(mon, "projection", None)
            if proj_obj is not None:
                gain_raw = getattr(proj_obj, "projection_data", None)
    if gain_raw is None:
        raise ValueError(
            f"{type(mon).__name__} monitor must be configured with a gain matrix before lowering."
        )
    gain_arr = np.ascontiguousarray(gain_raw, dtype=np.float32)
    if gain_arr.ndim != 2 or gain_arr.shape[0] <= 0 or gain_arr.shape[1] <= 0:
        raise ValueError(
            f"{type(mon).__name__} gain must be a non-empty 2D array, got shape {gain_arr.shape}."
        )
    return gain_arr


def _extract_eeg_ref_vec(
    mon,
    n_sensors: int,
    *,
    profile: ir.ScientificProfile = ir.ScientificProfile.ClassicCompat,
    gain: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Build full length-``n_sensors`` EEG reference subtraction vector (or None)."""
    from tvb.simulator import monitors as tvb_mon

    is_classic = profile == ir.ScientificProfile.ClassicCompat
    is_hybrid_legacy = profile == ir.ScientificProfile.HybridLegacy
    use_legacy_ref = is_classic or is_hybrid_legacy
    valid_usable: Optional[np.ndarray] = None
    if not use_legacy_ref:
        valid_usable = np.ones(n_sensors, dtype=bool)
        sensors_obj = getattr(mon, "sensors", None)
        if sensors_obj is not None and getattr(sensors_obj, "usable", None) is not None:
            u_arr = np.asarray(sensors_obj.usable, dtype=bool).ravel()
            if u_arr.size == n_sensors:
                valid_usable &= u_arr
        if gain is not None:
            g_arr = np.asarray(gain)
            if g_arr.ndim == 2 and g_arr.shape[0] == n_sensors:
                valid_usable &= np.all(np.isfinite(g_arr), axis=1)

    ref_name = getattr(mon, "reference", None)
    if ref_name:
        ref = np.zeros(n_sensors, dtype=np.float32)
        if str(ref_name).lower() == "average":
            if use_legacy_ref:
                ref[:] = 1.0 / float(n_sensors)
            else:
                n_valid = int(np.sum(valid_usable))
                if n_valid <= 0:
                    raise ValueError(
                        "EEG reference='average' has no usable finite sensors."
                    )
                ref[valid_usable] = np.float32(1.0 / float(n_valid))
            return ref
        sensors = getattr(mon, "sensors", None)
        if sensors is None or getattr(sensors, "labels", None) is None:
            raise ValueError(
                f"EEG reference {ref_name!r} requires sensors with ordered labels."
            )
        labels = [str(lbl) for lbl in np.asarray(sensors.labels).ravel()]
        if len(labels) != n_sensors:
            raise ValueError(
                f"EEG sensor labels length ({len(labels)}) != n_sensors ({n_sensors})."
            )
        if str(ref_name) not in labels:
            raise ValueError(
                f"EEG reference {ref_name!r} not found in sensor labels."
            )
        ref_idx = labels.index(str(ref_name))
        if not use_legacy_ref and valid_usable is not None and not bool(valid_usable[ref_idx]):
            raise ValueError(
                f"EEG reference electrode {ref_name!r} (index {ref_idx}) is unusable or non-finite."
            )
        ref[ref_idx] = 1.0
        return ref

    if is_hybrid_legacy and isinstance(mon, tvb_mon.EEG):
        return None

    raw_ref = getattr(mon, "_ref_vec", None)
    if raw_ref is None:
        return None
    rv = np.asarray(raw_ref, dtype=np.float32).ravel()
    if rv.size == 0 or not np.any(rv != 0.0):
        return None
    if rv.size == n_sensors:
        return np.ascontiguousarray(rv, dtype=np.float32)
    rmask = getattr(mon, "_ref_vec_mask", None)
    if rmask is not None:
        mb = np.asarray(rmask, dtype=bool).ravel()
        if mb.size == n_sensors and int(mb.sum()) == rv.size:
            full_rv = np.zeros(n_sensors, dtype=np.float32)
            full_rv[mb] = rv
            return full_rv
    raise ValueError(
        f"EEG _ref_vec length ({rv.size}) incompatible with n_sensors ({n_sensors})."
    )


def _extract_bold_hrf_kernel(mon, dt_fallback: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """Return ``(hrf_kernel_1d_f64, interim_istep)`` matching ``tvb.simulator.monitors.Bold``."""
    hrf = getattr(mon, "hemodynamic_response_function", None)
    interim_istep = getattr(mon, "_interim_istep", None)
    if hrf is not None:
        hrf_arr = np.ascontiguousarray(hrf, dtype=np.float64).ravel()
        ii = int(interim_istep) if interim_istep is not None else 0
        return hrf_arr, ii

    # Fallback when Bold has not had compute_hrf() run yet (e.g. hybrid lowering).
    sample_rate = float(getattr(mon, "_stock_sample_rate", 2.0 ** -2))
    hrf_length = float(mon.hrf_length)
    stock_steps = int(math.ceil(sample_rate * hrf_length))
    stock_time_max = hrf_length / 1000.0
    stock_time_step = stock_time_max / float(stock_steps)
    stock_time = np.arange(0.0, stock_time_max, stock_time_step)
    g = np.asarray(mon.hrf_kernel.evaluate(stock_time), dtype=np.float64).ravel()
    hrf_arr = np.ascontiguousarray(g[::-1], dtype=np.float64)
    if dt_fallback is not None and dt_fallback > 0.0:
        interim_period = 1.0 / sample_rate
        ii = max(1, int(round(interim_period / float(dt_fallback))))
    else:
        ii = 0
    return hrf_arr, ii


def _lower_monitor(
    mon,
    *,
    profile: ir.ScientificProfile,
    scope: ir.MonitorScope = ir.MonitorScope.Global,
    subnet_idx: int = 0,
    mode_reduction: Optional[ir.ModeReduction] = None,
    t0_offset: float = 0.0,
    sim=None,
    dt_fallback: Optional[float] = None,
    rng_mode: str = "numpy",
    subnet_hint=None,
) -> ir.MonitorSpec:
    """Lower any supported TVB monitor instance to a typed ``ir.MonitorSpec``."""
    if isinstance(mon, ir.MonitorSpec):
        return mon

    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import monitors as tvb_mon

    if mode_reduction is None:
        mode_reduction = (
            ir.ModeReduction.Preserve
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.ModeReduction.Sum
        )

    spec = ir.MonitorSpec()
    spec.scope = scope
    spec.subnet_idx = int(subnet_idx)
    spec.mode_reduction = mode_reduction
    spec.t0_offset = float(t0_offset)
    is_hybrid_legacy = profile == ir.ScientificProfile.HybridLegacy

    def _effective_periodic_period(m_obj) -> float:
        raw_p = float(m_obj.period)
        if sim is not None:
            cfg_istep = getattr(m_obj, "istep", None)
            if cfg_istep is not None and int(cfg_istep) >= 1:
                dt_eff = float(getattr(m_obj, "dt", None) or sim.integrator.dt)
                return float(int(cfg_istep)) * dt_eff
        return raw_p

    # Check AfferentCoupling subclasses BEFORE TemporalAverage / RawVoi / Raw.
    if isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage):
        spec.kind = ir.MonitorKind.AfferentCouplingTemporalAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.ClassicZeroInitWindow
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        spec.post_step = profile == ir.ScientificProfile.ClassicCompat
        return spec

    if isinstance(mon, tvb_mon.AfferentCoupling):
        spec.kind = ir.MonitorKind.AfferentCoupling
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.Point
        spec.post_step = profile == ir.ScientificProfile.ClassicCompat
        spec.hybrid_legacy_timestamps = is_hybrid_legacy
        return spec

    if isinstance(mon, tvb_mon.RawVoi):
        spec.kind = ir.MonitorKind.Raw
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = _monitor_voi_indices(mon, is_raw_base=False)
        spec.sample_mode = ir.SampleMode.Point
        spec.hybrid_legacy_timestamps = is_hybrid_legacy
        return spec

    if isinstance(mon, tvb_mon.Raw):
        spec.kind = ir.MonitorKind.Raw
        spec.period = float(getattr(mon, "period", 0.0) or 0.0)
        spec.voi_indices = []
        spec.sample_mode = ir.SampleMode.Point
        spec.hybrid_legacy_timestamps = is_hybrid_legacy
        return spec

    if isinstance(mon, tvb_mon.SubSample):
        spec.kind = ir.MonitorKind.SubSample
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.Point
        spec.hybrid_legacy_timestamps = is_hybrid_legacy
        return spec

    if isinstance(mon, tvb_mon.TemporalAverage):
        spec.kind = ir.MonitorKind.TemporalAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.ClassicZeroInitWindow
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        return spec

    if isinstance(mon, tvb_mon.GlobalAverage):
        spec.kind = ir.MonitorKind.GlobalAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.Point
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        return spec

    if isinstance(mon, tvb_mon.SpatialAverage):
        sm_arr = _resolve_spatial_mean(mon, sim=sim, subnet_hint=subnet_hint)
        spec.kind = ir.MonitorKind.SpatialAverage
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = (
            ir.SampleMode.Point
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        spec.spatial_rows = int(sm_arr.shape[0])
        spec.spatial_cols = int(sm_arr.shape[1])
        spec.spatial_mean = sm_arr.ravel()
        return spec

    # Check Projection subclasses (EEG, MEG, iEEG) BEFORE base Projection.
    if isinstance(mon, tvb_mon.Projection):
        if isinstance(mon, tvb_mon.EEG):
            spec.kind = ir.MonitorKind.EEG
        elif isinstance(mon, tvb_mon.MEG):
            spec.kind = ir.MonitorKind.MEG
        elif isinstance(mon, tvb_mon.iEEG):
            spec.kind = ir.MonitorKind.iEEG
        else:
            spec.kind = ir.MonitorKind.Projection

        gain_arr = _extract_projection_gain(mon)
        n_sensors = int(gain_arr.shape[0])
        voi_indices = _monitor_voi_indices(mon)

        raw_proj_period = float(mon.period)
        if sim is not None:
            p_steps = getattr(mon, "_period_in_steps", None)
            if p_steps is not None and int(p_steps) >= 1:
                dt_eff = float(getattr(mon, "dt", None) or sim.integrator.dt)
                p_steps_i = int(p_steps)
                if profile == ir.ScientificProfile.ClassicCompat:
                    if int(raw_proj_period / dt_eff) != p_steps_i:
                        raw_proj_period = (float(p_steps_i) + 0.25) * dt_eff
                else:
                    raw_proj_period = float(p_steps_i) * dt_eff
        spec.period = raw_proj_period
        spec.voi_indices = voi_indices
        spec.mode_reduction = ir.ModeReduction.Sum
        spec.sample_mode = (
            ir.SampleMode.ClassicZeroInitWindow
            if profile == ir.ScientificProfile.ClassicCompat
            else ir.SampleMode.WindowAverage
        )
        spec.classic_truncate_period = profile == ir.ScientificProfile.ClassicCompat
        spec.hybrid_legacy_timestamps = is_hybrid_legacy and (type(mon) is tvb_mon.Projection)
        spec.n_sensors = n_sensors
        spec.gain = gain_arr.ravel()

        sensors = getattr(mon, "sensors", None)
        if sensors is not None and getattr(sensors, "usable", None) is not None:
            usable = np.asarray(sensors.usable, dtype=np.uint8).ravel()
            if usable.size == n_sensors:
                spec.usable_sensors = np.ascontiguousarray(usable, dtype=np.uint8)
            elif usable.size > 0:
                raise ValueError(
                    f"{type(mon).__name__} sensors.usable length ({usable.size}) "
                    f"!= n_sensors ({n_sensors})."
                )

        if spec.kind == ir.MonitorKind.EEG:
            ref_vec = _extract_eeg_ref_vec(
                mon, n_sensors, profile=profile, gain=gain_arr
            )
            if ref_vec is not None:
                spec.ref_vec = ref_vec
        elif is_hybrid_legacy and type(mon) is tvb_mon.Projection:
            ref_vec = _extract_eeg_ref_vec(
                mon, n_sensors, profile=profile, gain=gain_arr
            )
            if ref_vec is not None:
                spec.kind = ir.MonitorKind.EEG
                spec.ref_vec = ref_vec

        obs = getattr(mon, "obsnoise", None)
        if obs is not None:
            n_voi_hint = len(voi_indices)
            if n_voi_hint == 0 and sim is not None:
                n_voi_hint = len(sim.model.variables_of_interest)
            elif n_voi_hint == 0 and subnet_hint is not None:
                n_voi_hint = len(subnet_hint.model.variables_of_interest)
            spec.obsnoise = _lower_obsnoise(
                obs,
                n_voi_hint,
                n_sensors,
                profile=profile,
                rng_mode=rng_mode,
            )
        return spec

    # Check BoldRegionROI BEFORE Bold.
    if isinstance(mon, tvb_mon.Bold):
        is_roi = isinstance(mon, tvb_mon.BoldRegionROI)
        spec.kind = ir.MonitorKind.BoldRegionROI if is_roi else ir.MonitorKind.Bold
        spec.period = _effective_periodic_period(mon)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.sample_mode = ir.SampleMode.Point

        hrf_arr, interim_istep = _extract_bold_hrf_kernel(
            mon,
            dt_fallback=(
                float(sim.integrator.dt)
                if sim is not None
                else dt_fallback
            ),
        )
        spec.hrf_kernel = hrf_arr
        spec.interim_istep = int(interim_istep)

        hrf_eq = getattr(mon, "hrf_kernel", None)
        if isinstance(hrf_eq, tvb_eq.FirstOrderVolterra):
            params = getattr(hrf_eq, "parameters", None) or {}
            k1 = float(params.get("k_1", 5.6))
            v0 = float(params.get("V_0", 0.02))
            spec.hrf_first_order = True
            spec.hrf_k1_v0 = k1 * v0
        else:
            spec.hrf_first_order = False
            spec.hrf_k1_v0 = 1.0

        if is_roi:
            rm = getattr(mon, "region_mapping", None)
            if rm is None and sim is not None and getattr(sim, "surface", None) is not None:
                rm = sim.surface.region_mapping
            if rm is None and subnet_hint is not None:
                rm = getattr(subnet_hint, "surface_region_mapping", None)
            if rm is None:
                raise ValueError(
                    "BoldRegionROI requires region_mapping (configure monitor on a surface Simulator or surface Subnetwork)."
                )
            rm_conn = getattr(rm, "connectivity", None)
            rm = getattr(rm, "array_data", rm)
            n_rois = getattr(mon, "no_regions", None)
            if n_rois is None and sim is not None:
                n_rois = sim.connectivity.number_of_regions
            if n_rois is None and subnet_hint is not None:
                hint_rois = int(getattr(subnet_hint, "n_rois", 0) or 0)
                if hint_rois > 0:
                    n_rois = hint_rois
            if n_rois is None and rm_conn is not None:
                n_rois = rm_conn.number_of_regions
            if n_rois is None:
                raise ValueError(
                    "BoldRegionROI requires no_regions / connectivity.number_of_regions / Subnetwork.n_rois."
                )
            spec.roi_mapping = np.ascontiguousarray(rm, dtype=np.int32).ravel()
            spec.n_rois = int(n_rois)
        return spec

    if isinstance(mon, tvb_mon.BalloonWindkessel):
        if mon.period is None:
            raise ValueError("BalloonWindkessel monitor requires an explicit period.")
        if mon.drive_baseline is None or mon.drive_scale is None:
            raise ValueError(
                "BalloonWindkessel monitor requires explicit drive_baseline and drive_scale."
            )
        spec.kind = ir.MonitorKind.BalloonWindkessel
        spec.period = float(mon.period)
        spec.voi_indices = _monitor_voi_indices(mon)
        spec.mode_reduction = ir.ModeReduction.Sum
        spec.sample_mode = ir.SampleMode.WindowAverage
        spec.bw_drive_baseline = float(mon.drive_baseline)
        spec.bw_drive_scale = float(mon.drive_scale)
        bw_params = [
            float(getattr(mon, attr_name, default_val))
            for attr_name, default_val in _BW_PARAM_DEFAULTS
        ]
        spec.bw_params = np.ascontiguousarray(bw_params, dtype=np.float64)
        return spec

    raise NotImplementedError(
        f"Monitor {type(mon).__name__} is not supported by cpp_hybrid IR."
    )


def _resolve_classic_n_steps(sim, simulation_length: Optional[float], n_steps: Optional[int]) -> int:
    """Resolve integration step count matching ``tvb.simulator.Simulator.__call__``."""
    if n_steps is not None:
        if not np.issubdtype(type(n_steps), np.integer):
            raise TypeError(f"Incorrect type for n_steps: {type(n_steps)}, expected integer")
        resolved = int(n_steps)
        if resolved < 0:
            raise ValueError(f"n_steps must be >= 0, got {resolved}")
        return resolved
    sim_len = float(simulation_length) if simulation_length is not None else float(sim.simulation_length)
    dt = float(sim.integrator.dt)
    return int(math.ceil(sim_len / dt))


def lower_classic_simulator(
    sim,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: ir.ScientificProfile = ir.ScientificProfile.ClassicCompat,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
) -> Tuple[ir.NetworkSpec, List[ir.MonitorSpec], int]:
    """Lower a configured classic :class:`tvb.simulator.simulator.Simulator` to Layer 1 IR specs.

    Returns ``(network_spec, monitor_specs, n_steps)``.
    """
    from tvb.simulator import integrators as tvb_integ

    is_surface = getattr(sim, "surface", None) is not None
    n_steps_resolved = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    model = sim.model
    if _model_has_nonint_vars(model):
        raise NotImplementedError(
            f"Model {type(model).__name__} has non-integrated state variables "
            "(has_nonint_vars=True), which are not supported by classic cpp_hybrid IR."
        )
    model_info = _lookup_model_info(model)
    n_rois = int(sim.connectivity.number_of_regions)
    if is_surface:
        region_mapping = np.ascontiguousarray(
            sim.surface.region_mapping, dtype=np.int32
        ).ravel()
        n_nodes = (
            int(sim.number_of_nodes)
            if getattr(sim, "number_of_nodes", None) is not None
            else int(region_mapping.size)
        )
    else:
        region_mapping = None
        n_nodes = n_rois
    n_modes = int(getattr(model, "number_of_modes", 1))
    dt = float(sim.integrator.dt)

    # ---- SubnetSpec ----
    sn = ir.SubnetSpec()
    sn.name = "classic"
    sn.model_name = model_info.name
    sn.model_id = int(model_info.id)
    sn.n_nodes = n_nodes
    sn.n_modes = n_modes
    sn.dt = dt
    if getattr(sim, "history", None) is not None and getattr(sim.history, "buffer", None) is not None:
        sn.min_horizon = int(sim.history.buffer.shape[0])
    sn.integrator = _lower_integrator(sim.integrator)
    sn.params = _pack_model_params(model, n_nodes, model_info).ravel()

    expected_derived = _expected_derived_size(model_info, n_modes)
    if expected_derived > 0:
        packed_derived = np.ascontiguousarray(
            dfungen.pack_derived_data(model), dtype=np.float32
        ).ravel()
        if packed_derived.size != expected_derived:
            raise ValueError(
                f"{model_info.name}: packed derived_data size ({packed_derived.size}) "
                f"!= expected ({expected_derived}) for number_of_modes={n_modes}."
            )
        if not np.all(np.isfinite(packed_derived)):
            raise ValueError(
                f"{model_info.name}: packed derived_data contains non-finite values."
            )
        sn.derived_data = packed_derived

    sv_mask = getattr(model, "state_variable_mask", None)
    if sv_mask is not None:
        mask_bool = np.asarray(sv_mask, dtype=bool).ravel()
        if mask_bool.size == int(model_info.n_svar) and not np.all(mask_bool):
            sn.state_variable_mask = np.ascontiguousarray(mask_bool, dtype=np.uint8)

    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        sn.noise = _lower_noise(
            sim.integrator.noise,
            int(model_info.n_svar),
            n_nodes,
            n_modes,
            rng_mode=rng_mode,
            state_variable_mask=sv_mask,
            classic_broadcast=True,
        )

    sv_lo, sv_hi = _extract_sv_bounds(
        model, int(model_info.n_svar), integrator=sim.integrator, prefer_cached=True
    )
    if sv_lo is not None:
        sn.sv_lo = sv_lo
        sn.sv_hi = sv_hi

    clamp_idx, clamp_val = _extract_clamps(
        sim.integrator,
        n_nodes,
        n_modes,
        n_svar=int(model_info.n_svar),
        prefer_cached=True,
    )
    if clamp_idx:
        sn.clamp_idx = clamp_idx
        sn.clamp_val = clamp_val

    sn.voi_specs = _extract_voi_specs(model)

    if is_surface:
        sn.surface_map = ir.SurfaceRegionMapSpec(
            n_rois=n_rois,
            n_vertices=int(sim.surface.number_of_vertices),
            region_mapping=region_mapping,
        )
        if _model_uses_local_coupling(model_info):
            lc_mat = sim.surface.prepare_local_coupling(n_nodes)
            if lc_mat is not None and not isinstance(lc_mat, (int, float)):
                lc_csr = lc_mat.tocsr().copy()
                lc_csr.sum_duplicates()
                lc_csr.sort_indices()
                lc_csr.eliminate_zeros()
                if lc_csr.nnz > 0:
                    sn.local_coupling = ir.LocalCouplingSpec(
                        weights=np.ascontiguousarray(lc_csr.data, dtype=np.float32),
                        indices=np.ascontiguousarray(lc_csr.indices, dtype=np.int32),
                        indptr=np.ascontiguousarray(lc_csr.indptr, dtype=np.int32),
                    )

    # Optional classic stimulus -> StimTarget.StateDerivative
    if getattr(sim, "stimulus", None) is not None:
        from tvb.datatypes import patterns as tvb_patterns

        stim = sim.stimulus
        if getattr(stim, "_spatial_pattern", None) is None and hasattr(stim, "configure_space"):
            if is_surface:
                stim.configure_space(region_mapping=sim.surface.region_mapping)
            else:
                stim.configure_space()
        spatial = np.ascontiguousarray(stim.spatial_pattern, dtype=np.float32).ravel()
        if (
            is_surface
            and isinstance(stim, tvb_patterns.StimuliSurface)
            and spatial.size == int(sim.surface.number_of_vertices)
            and spatial.size < n_nodes
        ):
            padded = np.zeros(n_nodes, dtype=np.float32)
            padded[: spatial.size] = spatial
            spatial = padded
        if spatial.size != n_nodes:
            raise ValueError(
                f"Classic stimulus spatial_pattern size {spatial.size} != n_nodes ({n_nodes})."
            )
        start_step = int(sim.current_step)
        cont_flag = bool(continuous_stimulus)
        t0 = float(stim_t0) if stim_t0 is not None else 0.0
        step_offset = start_step if cont_flag else 0
        target_indices = [int(i) for i in np.atleast_1d(model.stvar)]
        temporal_eq_obj = getattr(stim, "temporal", None)
        if _is_stock_analytic_temporal_equation(temporal_eq_obj):
            sn.stimuli = [
                ir.StimSpec(
                    target=ir.StimTarget.StateDerivative,
                    target_indices=target_indices,
                    spatial_weights=spatial,
                    discrete_temporal=np.zeros(0, dtype=np.float32),
                    continuous_time=cont_flag,
                    use_analytic_temporal=True,
                    temporal_eq=_lower_equation(temporal_eq_obj),
                    stim_dt=dt,
                    stim_t0=t0,
                )
            ]
        else:
            if n_steps_resolved > 0:
                time_grid = t0 + (
                    step_offset + np.arange(n_steps_resolved, dtype=np.float64)
                ) * dt
                stim.configure_time(time_grid.reshape((1, -1)))
                temporal = np.ascontiguousarray(stim.temporal_pattern, dtype=np.float32).ravel()
            else:
                temporal = np.zeros(0, dtype=np.float32)
            st_spec = ir.StimSpec(
                ir.StimTarget.StateDerivative,
                target_indices,
                spatial,
                temporal,
                cont_flag,
            )
            st_spec.discrete_step_offset = int(step_offset)
            sn.stimuli = [st_spec]

    # ---- ProjectionSpec (long-range connectivity) ----
    model_cvars = [int(c) for c in np.atleast_1d(model.cvar)]
    if getattr(sim, "history", None) is not None and getattr(sim.history, "cvars", None) is not None:
        hist_cvars_cfg = [int(c) for c in np.atleast_1d(sim.history.cvars).ravel()]
        if list(model_cvars) != hist_cvars_cfg:
            raise ValueError(
                f"Simulator.model.cvar ({list(model_cvars)}) does not match "
                f"configured history.cvars ({hist_cvars_cfg}); re-run sim.configure()."
            )
    coupling_kind, coupling_params = _pack_classic_coupling(
        sim.coupling,
        n_src_cvars=len(model_cvars),
        broadcast_shape=(len(model_cvars), n_rois, n_modes),
    )
    w_data, indices, indptr, idelays = _classic_history_to_csr(sim)

    channels: List[ir.ChannelSpec] = []
    if coupling_kind == ir.CouplingKind.PreSigmoidalClassicDynamic:
        channels.append(
            ir.ChannelSpec(
                [int(model_cvars[0]), int(model_cvars[1])],
                0,
                1.0,
                int(model_cvars[0]),
            )
        )
    elif coupling_kind == ir.CouplingKind.SigmoidalJansenRit:
        channels.append(
            ir.ChannelSpec(
                list(model_cvars),
                0,
                1.0,
                model_cvars[0] if model_cvars else 0,
            )
        )
    else:
        for slot_i, sv in enumerate(model_cvars):
            channels.append(ir.ChannelSpec([sv], slot_i, 1.0, sv))

    proj = ir.ProjectionSpec()
    proj.name = "connectivity"
    proj.src_subnet = 0
    proj.tgt_subnet = 0
    proj.weights = w_data
    proj.indices = indices
    proj.indptr = indptr
    proj.idelays = idelays
    proj.channels = channels
    proj.coupling_kind = coupling_kind
    proj.coupling_params = coupling_params
    proj.scale = 1.0
    if n_modes > 1:
        proj.mode_map = np.eye(n_modes, dtype=np.float32).ravel()
    if is_surface:
        proj.src_history_space = ir.SpaceKind.RoiPooled
        proj.tgt_state_space = ir.SpaceKind.RoiPooled
        proj.csr_row_space = ir.SpaceKind.RoiPooled
        proj.csr_col_space = ir.SpaceKind.RoiPooled
        proj.broadcast_space = ir.SpaceKind.Node

    net_spec = ir.NetworkSpec()
    net_spec.subnets = [sn]
    net_spec.projections = [proj]
    net_spec.coupling_schedule = coupling_schedule
    net_spec.profile = profile

    # ---- MonitorSpecs ----
    mon_mode_red = ir.ModeReduction.Preserve
    mon_specs: List[ir.MonitorSpec] = [
        _lower_monitor(
            mon,
            profile=profile,
            scope=ir.MonitorScope.Global,
            subnet_idx=0,
            mode_reduction=mon_mode_red,
            sim=sim,
            dt_fallback=dt,
            rng_mode=rng_mode,
        )
        for mon in (sim.monitors or ())
    ]

    return net_spec, mon_specs, n_steps_resolved


def _prepare_classic_runner(
    sim,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: ir.ScientificProfile = ir.ScientificProfile.ClassicCompat,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
):
    """Compile and seed an ``IrRunner`` from authoritative classic ``Simulator`` attributes."""
    from tvb.simulator import integrators as tvb_integ

    if simulation_length is not None:
        sim.simulation_length = float(simulation_length)

    net_spec, mon_specs, n_steps_resolved = lower_classic_simulator(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        profile=profile,
        coupling_schedule=coupling_schedule,
        continuous_stimulus=continuous_stimulus,
        stim_t0=stim_t0,
        rng_mode=rng_mode,
    )

    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    runner = ir.IrRunner(compiled_net, mon_plan)

    # Seed state and circular history buffer from classic Simulator attributes.
    x0 = np.ascontiguousarray(sim.current_state, dtype=np.float32)
    sim_cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    compiled_sn = compiled_net.subnets[0]
    hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))
    hist_n_nodes = int(
        getattr(compiled_sn, "hist_n_nodes", sim.connectivity.number_of_regions)
    )

    if hist_cvars:
        src_idx = [sim_cvars.index(sv) for sv in hist_cvars]
        hist_in = np.ascontiguousarray(
            sim.history.buffer[:, src_idx, :, :], dtype=np.float32
        )
    else:
        hist_in = np.zeros(
            (
                int(sim.history.n_time),
                0,
                hist_n_nodes,
                int(sim.model.number_of_modes),
            ),
            dtype=np.float32,
        )

    init_step = int(sim.current_step)
    runner.set_initial_history(
        0,
        hist_in,
        x0,
        init_step,
        stim_step_init=0,
        hist_is_cvars_only=True,
        classic_circular=True,
    )

    # Seed stateful monitors from their authoritative Python buffers:
    #  - WindowAvgMon (ClassicZeroInitWindow): mon._stock
    #  - WindowAvgMon (WindowAverage / UnifiedV2): mon._cph_window_state on continuation
    #  - HrfBoldMon (Bold / BoldRegionROI): mon._stock + mon._interim_stock (B1)
    #  - ProjectionMon (Projection / EEG / MEG / iEEG): mon._state / _cph_proj_state
    #    + obsnoise RNG/philox_step/_eta (B2 / R1-B4 / R1-B5)
    classic_stock_kinds = _classic_stock_monitor_kinds()
    bold_kinds = _bold_monitor_kinds()
    proj_kinds = _projection_monitor_kinds()
    compiled_mons = list(runner.monitor_plan.monitors)
    cur_calls = int(getattr(sim, "calls", 0))
    for mi, (mon, mspec) in enumerate(zip(sim.monitors or (), mon_specs)):
        if (
            mspec.sample_mode == ir.SampleMode.ClassicZeroInitWindow
            and mspec.kind in classic_stock_kinds
        ):
            stock_in = np.ascontiguousarray(mon._stock, dtype=np.float32)
            runner.set_monitor_classic_stock(mi, stock_in, init_step)
        elif (
            mspec.sample_mode == ir.SampleMode.WindowAverage
            and mspec.kind in classic_stock_kinds
            and hasattr(runner, "set_monitor_window_state")
        ):
            saved_ws = getattr(mon, "_cph_window_state", None)
            if (
                isinstance(saved_ws, dict)
                and saved_ws.get("sim_id") == id(sim)
                and saved_ws.get("step") == init_step
                and saved_ws.get("sample_mode") == mspec.sample_mode
                and cur_calls >= int(saved_ws.get("calls", 0))
                and saved_ws.get("state") is not None
            ):
                runner.set_monitor_window_state(mi, saved_ws["state"])
        elif mspec.kind in bold_kinds and hasattr(runner, "set_monitor_bold_state"):
            raw_hrf_stock = getattr(mon, "_stock", None)
            raw_interim_stock = getattr(mon, "_interim_stock", None)
            if raw_hrf_stock is not None and raw_interim_stock is not None:
                cm = compiled_mons[mi]
                ii = int(getattr(cm, "interim_istep", 0) or 0)
                interim_cnt = (init_step % ii) if ii > 0 else 0
                runner.set_monitor_bold_state(
                    mi,
                    np.ascontiguousarray(raw_hrf_stock, dtype=np.float64),
                    np.ascontiguousarray(raw_interim_stock, dtype=np.float64),
                    init_step,
                    interim_cnt,
                )
        elif mspec.kind in proj_kinds and hasattr(runner, "set_monitor_projection_state"):
            cm = compiled_mons[mi]
            n_voi_m = int(cm.n_voi)
            n_sens_m = int(cm.n_sensors)
            istep_m = max(1, int(cm.istep))
            accum_in = None
            if mspec.sample_mode == ir.SampleMode.WindowAverage:
                saved_ps = getattr(mon, "_cph_proj_state", None)
                if (
                    isinstance(saved_ps, dict)
                    and saved_ps.get("sim_id") == id(sim)
                    and saved_ps.get("step") == init_step
                    and saved_ps.get("sample_mode") == mspec.sample_mode
                    and cur_calls >= int(saved_ps.get("calls", 0))
                ):
                    accum_in = np.ascontiguousarray(
                        saved_ps["accum"], dtype=np.float64
                    )
                    accum_count_in = int(saved_ps["accum_count"])
                    m_step_in = int(saved_ps["m_step"])
                else:
                    # Fresh UnifiedV2 run: start complete-window accumulation at 0.
                    accum_in = None
                    accum_count_in = 0
                    m_step_in = 0
            else:
                raw_state = getattr(mon, "_state", None)
                if raw_state is not None:
                    st_arr = np.asarray(raw_state, dtype=np.float64)
                    if st_arr.shape == (n_sens_m, n_voi_m):
                        accum_in = np.ascontiguousarray(st_arr.T, dtype=np.float64)
                    elif st_arr.shape == (n_voi_m, n_sens_m):
                        accum_in = np.ascontiguousarray(st_arr, dtype=np.float64)
                accum_count_in = init_step % istep_m
                m_step_in = init_step

            mt_in = None
            eta_in = None
            obs = getattr(mon, "obsnoise", None)
            if obs is not None:
                if rng_mode == "numpy":
                    rs_obs = getattr(obs, "random_stream", None)
                    if rs_obs is not None:
                        mt_in = _extract_mt_state(rs_obs)
                ntau_obs = float(np.asarray(getattr(obs, "ntau", 0.0)).ravel()[0])
                if ntau_obs > 0.0:
                    raw_eta = getattr(obs, "_eta", None)
                    if raw_eta is not None:
                        eta_arr = np.asarray(raw_eta, dtype=np.float64)
                        if eta_arr.shape == (n_sens_m, n_voi_m):
                            eta_in = np.ascontiguousarray(eta_arr, dtype=np.float64)
                        elif eta_arr.shape == (n_sens_m, 1) or (
                            eta_arr.ndim == 1 and eta_arr.size == n_sens_m
                        ):
                            eta_in = np.ascontiguousarray(
                                np.broadcast_to(
                                    eta_arr.reshape((n_sens_m, 1)), (n_sens_m, n_voi_m)
                                ).copy(),
                                dtype=np.float64,
                            )
                        elif eta_arr.size == n_sens_m * n_voi_m:
                            eta_in = np.ascontiguousarray(
                                eta_arr.reshape((n_sens_m, n_voi_m)), dtype=np.float64
                            )
            saved_pm = getattr(mon, "_cph_philox_meta", None)
            is_philox_cont = (
                isinstance(saved_pm, dict)
                and saved_pm.get("sim_id") == id(sim)
                and saved_pm.get("step") == init_step
                and cur_calls >= int(saved_pm.get("calls", 0))
            )
            philox_step_in = (
                int(getattr(mon, "_cph_philox_step", 0)) if is_philox_cont else 0
            )
            runner.set_monitor_projection_state(
                mi,
                accum=accum_in,
                accum_count=accum_count_in,
                m_step=m_step_in,
                mt_state=mt_in,
                ou_eta=eta_in,
                philox_step=philox_step_in,
            )

    # Seed stochastic NumPyMT19937 RNG (numpy mode) and coloured OU _eta (both modes) on entry.
    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        nz = sim.integrator.noise
        if rng_mode == "numpy":
            rs = getattr(nz, "random_stream", None)
            if rs is not None and hasattr(runner, "set_mt_state"):
                runner.set_mt_state(0, _extract_mt_state(rs))
        ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
        if ntau > 0.0 and hasattr(runner, "set_ou_eta"):
            eta = getattr(nz, "_eta", None)
            if eta is not None:
                runner.set_ou_eta(0, np.ascontiguousarray(eta, dtype=np.float64).ravel())

    return runner, compiled_net, mon_specs, n_steps_resolved


def _sync_classic_simulator_from_runner(
    sim,
    runner,
    compiled_net,
    mon_specs: Sequence[ir.MonitorSpec],
    rng_mode: str,
) -> None:
    """Write authoritative state back from ``IrRunner`` into a classic ``Simulator``."""
    from tvb.simulator import integrators as tvb_integ

    compiled_sn = compiled_net.subnets[0]
    sim_cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    hist_cvars = list(getattr(compiled_sn, "hist_cvars", sorted(set(sim_cvars))))

    sim.current_step = int(runner.t_abs)
    sim.current_state = np.asarray(runner.state(0), dtype=np.float64).copy()

    n_time = int(sim.history.buffer.shape[0])
    h_cap = getattr(compiled_sn, "H_cap", None)
    if hist_cvars:
        if h_cap is None or n_time <= int(h_cap):
            exported = np.asarray(
                runner.export_classic_history(0, n_time), dtype=sim.history.buffer.dtype
            )
            for k, sv in enumerate(sim_cvars):
                hc_i = hist_cvars.index(sv)
                sim.history.buffer[:, k, :, :] = exported[:, hc_i, :, :]
        else:
            n_export = int(h_cap)
            exported = np.asarray(
                runner.export_classic_history(0, n_export), dtype=sim.history.buffer.dtype
            )
            cur_s = int(runner.t_abs)
            for d in range(n_export):
                src_slot = (cur_s - d) % n_export
                dst_slot = (cur_s - d) % n_time
                for k, sv in enumerate(sim_cvars):
                    hc_i = hist_cvars.index(sv)
                    sim.history.buffer[dst_slot, k, :, :] = exported[src_slot, hc_i, :, :]

    classic_stock_kinds = _classic_stock_monitor_kinds()
    bold_kinds = _bold_monitor_kinds()
    proj_kinds = _projection_monitor_kinds()
    cur_calls = int(getattr(sim, "calls", 0))
    cur_step = int(runner.t_abs)
    for mi, (mon, mspec) in enumerate(zip(sim.monitors or (), mon_specs)):
        if (
            mspec.sample_mode == ir.SampleMode.ClassicZeroInitWindow
            and mspec.kind in classic_stock_kinds
        ):
            exported_stock = runner.export_monitor_classic_stock(mi)
            mon._stock[:] = np.asarray(
                exported_stock, dtype=mon._stock.dtype
            ).reshape(mon._stock.shape)
        elif (
            mspec.sample_mode == ir.SampleMode.WindowAverage
            and mspec.kind in classic_stock_kinds
            and hasattr(runner, "export_monitor_window_state")
        ):
            ws = runner.export_monitor_window_state(mi)
            mon._cph_window_state = {
                "sim_id": id(sim),
                "step": cur_step,
                "calls": cur_calls,
                "sample_mode": mspec.sample_mode,
                "state": ws,
            }
        elif mspec.kind in bold_kinds and hasattr(runner, "export_monitor_bold_state"):
            bs = runner.export_monitor_bold_state(mi)
            if getattr(mon, "_stock", None) is not None:
                mon._stock[:] = np.asarray(
                    bs.hrf_stock, dtype=mon._stock.dtype
                ).reshape(mon._stock.shape)
            if getattr(mon, "_interim_stock", None) is not None:
                mon._interim_stock[:] = np.asarray(
                    bs.interim_stock, dtype=mon._interim_stock.dtype
                ).reshape(mon._interim_stock.shape)
        elif mspec.kind in proj_kinds and hasattr(runner, "export_monitor_projection_state"):
            ps = runner.export_monitor_projection_state(mi)
            acc_arr = np.asarray(ps.accum, dtype=np.float64)
            if getattr(mon, "_state", None) is not None:
                mon._state[:] = np.asarray(
                    acc_arr.T, dtype=mon._state.dtype
                ).reshape(mon._state.shape)
            if mspec.sample_mode == ir.SampleMode.WindowAverage:
                mon._cph_proj_state = {
                    "sim_id": id(sim),
                    "step": cur_step,
                    "calls": cur_calls,
                    "sample_mode": mspec.sample_mode,
                    "accum": acc_arr.copy(),
                    "accum_count": int(ps.accum_count),
                    "m_step": int(ps.m_step),
                }
            mon._cph_philox_step = int(getattr(ps, "philox_step", 0))
            mon._cph_philox_meta = {
                "sim_id": id(sim),
                "step": cur_step,
                "calls": cur_calls,
            }
            obs = getattr(mon, "obsnoise", None)
            if obs is not None:
                if rng_mode == "numpy" and bool(getattr(ps, "has_mt", False)):
                    rs_obs = getattr(obs, "random_stream", None)
                    if rs_obs is not None:
                        mt = ps.mt_state
                        rs_obs.set_state(
                            (
                                "MT19937",
                                np.ascontiguousarray(mt.key, dtype=np.uint32),
                                int(mt.pos),
                                int(mt.has_gauss),
                                float(mt.cached_gauss),
                            )
                        )
                eta_out = np.asarray(ps.ou_eta, dtype=np.float64)
                if eta_out.size > 0:
                    obs._eta = eta_out.copy()

    if isinstance(sim.integrator, tvb_integ.IntegratorStochastic):
        _sync_noise_from_runner(
            sim.integrator.noise,
            runner,
            0,
            compiled_sn,
            sim.model,
            sync_mt=(rng_mode == "numpy"),
        )


def run_classic_slice(
    sim,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: ir.ScientificProfile = ir.ScientificProfile.ClassicCompat,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
    progress_cb=None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Run a configured classic ``Simulator`` via the Layer 1-3 C++ IR engine.

    Enforces the Authoritative-Attribute Adapter Rule (ARCHITECTURE_SPEC.md §2.7):
    seeds ``IrRunner`` from ``sim.history.buffer``, ``sim.current_state``,
    ``sim.current_step``, stateful monitor buffers (``_stock``, ``_interim_stock``,
    ``_state``, ``obsnoise`` RNG/``_eta``), and stochastic ``noise.random_stream`` /
    ``noise._eta`` on entry, and always writes all of them back on exit (including
    early cancellation or callback exceptions). When ``n_steps == 0``, skips the
    ``float32`` state/history round-trip so ``float64`` initial conditions remain
    unperturbed.
    """
    runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        profile=profile,
        coupling_schedule=coupling_schedule,
        continuous_stimulus=continuous_stimulus,
        stim_t0=stim_t0,
        rng_mode=rng_mode,
    )

    if int(n_steps_resolved) == 0:
        return runner.drain()

    try:
        if progress_cb is None:
            outputs = runner.run(int(n_steps_resolved))
        else:
            runner.advance(int(n_steps_resolved), progress_cb=progress_cb)
            outputs = runner.drain()
    finally:
        if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
            _sync_classic_simulator_from_runner(
                sim, runner, compiled_net, mon_specs, rng_mode
            )

    return outputs


def stream_classic_slice(
    sim,
    n_steps: Optional[int] = None,
    chunk_steps: int = 1,
    simulation_length: Optional[float] = None,
    profile: ir.ScientificProfile = ir.ScientificProfile.ClassicCompat,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    *,
    continuous_stimulus: bool = False,
    stim_t0: Optional[float] = None,
    rng_mode: str = "numpy",
    progress_cb=None,
) -> Iterator[List[Tuple[np.ndarray, np.ndarray]]]:
    """Bounded streaming generator over a classic ``Simulator`` via ``IrRunner``.

    Advances ``IrRunner`` in bounded ``chunk_steps`` increments and yields
    ``runner.drain()`` monitor-output chunks. A ``try ... finally`` guard ensures
    authoritative ``sim`` attributes (``history.buffer``, ``current_state``,
    ``current_step``, monitor buffers, ``random_stream``, and ``_eta``) are
    always synced back at the exact committed ``t_abs`` even if the consumer
    breaks early, closes the generator, or raises inside ``progress_cb``.
    """
    chunk = int(chunk_steps)
    if chunk <= 0:
        raise ValueError(f"chunk_steps must be >= 1, got {chunk}")

    n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    if n_steps_check == 0:
        if simulation_length is not None:
            sim.simulation_length = float(simulation_length)
        return

    runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        profile=profile,
        coupling_schedule=coupling_schedule,
        continuous_stimulus=continuous_stimulus,
        stim_t0=stim_t0,
        rng_mode=rng_mode,
    )

    remaining = int(n_steps_resolved)
    try:
        while remaining > 0:
            take = min(chunk, remaining)
            before = int(runner.t_abs)
            if progress_cb is None:
                runner.advance(take)
            else:
                runner.advance(take, progress_cb=progress_cb)
            done = int(runner.t_abs) - before
            drained = runner.drain()
            yield drained
            remaining -= done
            if done < take:
                break
    finally:
        if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
            _sync_classic_simulator_from_runner(
                sim, runner, compiled_net, mon_specs, rng_mode
            )


_CLASSIC_UNSUPPORTED_MONITOR_NAMES = frozenset(
    {
        "RawVoi",
        "ProgressLogger",
        "SphericalEEG",
        "SphericalMEG",
        "SphericaliEEG",
        "BalloonWindkessel",
    }
)

_WINDOW_ACCUM_MONITOR_KIND_NAMES = (
    "TemporalAverage",
    "GlobalAverage",
    "SpatialAverage",
    "AfferentCouplingTemporalAverage",
)


def _window_accum_monitor_kinds():
    """Return ``ir.MonitorKind`` values whose ``SampleMode.WindowAverage`` counts from 0."""
    kinds = set()
    for name in _WINDOW_ACCUM_MONITOR_KIND_NAMES:
        val = getattr(ir.MonitorKind, name, None)
        if val is not None:
            kinds.add(val)
    return kinds


def resolve_classic_profile(
    profile: Union[str, ir.ScientificProfile],
) -> Tuple[ir.ScientificProfile, str]:
    """Resolve a classic ``Simulator`` scientific profile to ``(ScientificProfile, canonical_name)``.

    Accepts ``"classic_compat"`` / ``"ClassicCompat"`` / ``ir.ScientificProfile.ClassicCompat``
    and ``"unified_v2"`` / ``"UnifiedV2"`` / ``ir.ScientificProfile.UnifiedV2``.
    Raises :class:`ValueError` for any other value.
    """
    if isinstance(profile, ir.ScientificProfile):
        if profile == ir.ScientificProfile.ClassicCompat:
            return ir.ScientificProfile.ClassicCompat, "classic_compat"
        if profile == ir.ScientificProfile.UnifiedV2:
            return ir.ScientificProfile.UnifiedV2, "unified_v2"
        raise ValueError(
            f"Unsupported classic scientific_profile {profile!r}; "
            "expected 'classic_compat' or 'unified_v2'."
        )
    if isinstance(profile, str):
        if profile in ("classic_compat", "ClassicCompat"):
            return ir.ScientificProfile.ClassicCompat, "classic_compat"
        if profile in ("unified_v2", "UnifiedV2"):
            return ir.ScientificProfile.UnifiedV2, "unified_v2"
    raise ValueError(
        f"Unsupported classic scientific_profile {profile!r}; "
        "expected 'classic_compat' or 'unified_v2'."
    )


def resolve_classic_coupling_schedule(
    schedule: Union[str, ir.CouplingStageMode],
) -> Tuple[ir.CouplingStageMode, str]:
    """Resolve a classic ``Simulator`` coupling schedule to ``(CouplingStageMode, canonical_name)``.

    Accepts ``"once_per_step"`` / ``"OncePerStep"`` / ``ir.CouplingStageMode.OncePerStep``
    and ``"per_stage"`` / ``"PerStage"`` / ``ir.CouplingStageMode.PerStage``.
    Raises :class:`ValueError` for any other value.
    """
    if isinstance(schedule, ir.CouplingStageMode):
        if schedule == ir.CouplingStageMode.OncePerStep:
            return ir.CouplingStageMode.OncePerStep, "once_per_step"
        if schedule == ir.CouplingStageMode.PerStage:
            return ir.CouplingStageMode.PerStage, "per_stage"
        raise ValueError(
            f"Unsupported classic coupling_schedule {schedule!r}; "
            "expected 'once_per_step' or 'per_stage'."
        )
    if isinstance(schedule, str):
        if schedule in ("once_per_step", "OncePerStep"):
            return ir.CouplingStageMode.OncePerStep, "once_per_step"
        if schedule in ("per_stage", "PerStage"):
            return ir.CouplingStageMode.PerStage, "per_stage"
    raise ValueError(
        f"Unsupported classic coupling_schedule {schedule!r}; "
        "expected 'once_per_step' or 'per_stage'."
    )


def _check_noise_support(
    noise,
    *,
    label: str,
    reasons: List[str],
    ir_mod,
    expected_shape: Optional[Tuple[int, int, int]] = None,
    state_variable_mask=None,
    classic_broadcast: bool = True,
    is_obsnoise: bool = False,
    obs_profile: Optional[ir.ScientificProfile] = None,
    obs_shape: Optional[Tuple[int, int]] = None,
) -> None:
    """Validate a TVB ``Noise`` object for classic C++ IR execution without mutating it."""
    from tvb.datatypes import equations as tvb_eq
    from tvb.simulator import noise as tvb_noise

    if noise is None:
        reasons.append(f"{label} is not configured")
        return
    if isinstance(noise, ir_mod.NoiseSpec):
        return

    n_cls = type(noise)
    supported_noise = (tvb_noise.Additive, tvb_noise.Multiplicative)
    n_base = None
    for base in n_cls.__mro__:
        if base in supported_noise:
            n_base = base
            break
    if n_base is None:
        reasons.append(
            f"Unsupported {label} class {n_cls.__name__}; expected Additive or Multiplicative"
        )
        return

    overridden = [
        attr
        for attr in (
            "generate",
            "gfun",
            "white",
            "coloured",
            "configure_white",
            "configure_coloured",
        )
        if getattr(n_cls, attr, None) is not getattr(n_base, attr, None)
        or attr in vars(noise)
    ]
    if overridden:
        reasons.append(
            f"Custom {label} subclass {n_cls.__name__} overrides "
            f"{', '.join(overridden)} relative to {n_base.__name__}"
        )
        return

    # Validate ntau (finite, >= 0, scalar).
    ntau_raw = getattr(noise, "ntau", 0.0)
    try:
        ntau_arr = np.asarray(ntau_raw, dtype=np.float64).ravel()
        if ntau_arr.size != 1 or not math.isfinite(float(ntau_arr[0])) or float(ntau_arr[0]) < 0.0:
            reasons.append(f"{label}.ntau must be a finite scalar >= 0, got {ntau_raw!r}")
    except (ValueError, TypeError) as exc:
        reasons.append(f"Invalid {label}.ntau: {exc}")

    # Validate nsig (finite, >= 0, and broadcast-compatible).
    nsig_raw = getattr(noise, "nsig", None)
    if nsig_raw is None:
        if not (is_obsnoise and obs_profile == ir_mod.ScientificProfile.ClassicCompat):
            reasons.append(f"{label}.nsig is not configured")
    else:
        try:
            nsig_arr = np.asarray(nsig_raw, dtype=np.float64)
            if nsig_arr.size == 0:
                reasons.append(f"{label}.nsig must be non-empty")
            elif not np.all(np.isfinite(nsig_arr)):
                reasons.append(f"{label}.nsig contains non-finite values")
            elif np.any(nsig_arr < 0.0):
                reasons.append(f"{label}.nsig must be >= 0")
            elif expected_shape is not None:
                _broadcast_nsig_array(
                    nsig_raw,
                    expected_shape[0],
                    expected_shape[1],
                    expected_shape[2],
                    state_variable_mask=state_variable_mask,
                    classic_broadcast=classic_broadcast,
                )
            elif (
                is_obsnoise
                and obs_profile != ir_mod.ScientificProfile.ClassicCompat
                and obs_shape is not None
                and obs_shape[0] > 0
                and obs_shape[1] > 0
            ):
                n_voi_o, n_sens_o = obs_shape
                if (
                    nsig_arr.size != 1
                    and not (nsig_arr.ndim == 1 and nsig_arr.size in (n_sens_o, n_voi_o))
                    and nsig_arr.shape != (n_sens_o, n_voi_o)
                ):
                    np.broadcast_to(nsig_arr, (n_voi_o, n_sens_o))
        except (ValueError, TypeError) as exc:
            reasons.append(f"Invalid {label}.nsig: {exc}")

    if n_base is tvb_noise.Multiplicative:
        eq = getattr(noise, "b", None)
        if eq is not None and not isinstance(eq, ir_mod.EquationSpec):
            if isinstance(eq, tvb_eq.HRFKernelEquation):
                reasons.append(
                    f"HRFKernelEquation {type(eq).__name__} cannot be used as pointwise "
                    f"Multiplicative {label}.b equation"
                )
                return
            eq_cls = type(eq)
            if not eq_cls.__module__.startswith("tvb.datatypes.equations"):
                stock_eq = next(
                    (
                        b
                        for b in eq_cls.__mro__[1:]
                        if b.__module__.startswith("tvb.datatypes.equations")
                    ),
                    None,
                )
                if stock_eq is None or (
                    getattr(eq_cls, "evaluate", None) is not getattr(stock_eq, "evaluate", None)
                    or "evaluate" in vars(eq)
                ):
                    reasons.append(
                        f"Unsupported custom Multiplicative {label}.b equation {eq_cls.__name__}"
                    )
                    return
            try:
                _lower_equation(eq)
            except (NotImplementedError, ValueError, TypeError) as exc:
                reasons.append(f"Unsupported Multiplicative {label}.b equation: {exc}")


def check_classic_cpp_support(
    sim,
    *,
    profile: Union[str, ir.ScientificProfile] = "classic_compat",
    coupling_schedule: Union[str, ir.CouplingStageMode] = "once_per_step",
    rng_mode: str = "numpy",
) -> Tuple[bool, List[str]]:
    """Inspect a classic ``Simulator`` and report whether C++ IR execution is supported.

    Pure inspection: never mutates ``sim`` or executes any simulation steps.
    Returns ``(is_supported, reasons)`` where ``reasons`` lists a human-readable
    diagnostic for every unsupported component or option.
    """
    try:
        from tvb.simulator.backend.cpp_hybrid import _cpp_hybrid as _ext

        _ir = getattr(_ext, "ir", None)
        if _ir is None:
            return False, ["C++ hybrid extension (_cpp_hybrid) is not available"]
        exec_sup_fn = getattr(_ext, "cpp_executor_supported", None) or getattr(
            _ir, "cpp_executor_supported", None
        )
        if callable(exec_sup_fn) and not bool(exec_sup_fn()):
            return False, [
                "C++ IR executor is not supported on this CPU (requires SSE4.2 or higher)"
            ]
    except ImportError:
        return False, ["C++ hybrid extension (_cpp_hybrid) is not available"]

    from tvb.datatypes import equations as tvb_eq
    from tvb.datatypes import patterns as tvb_patterns
    from tvb.simulator import coupling as tvb_coupling
    from tvb.simulator import integrators as tvb_integ
    from tvb.simulator import models as tvb_models
    from tvb.simulator import monitors as tvb_mon
    from tvb.simulator.models import base as tvb_model_base
    from tvb.simulator.simulator import Simulator as _StockSimulator

    reasons: List[str] = []

    # 0. Simulator subclass / instance hook overrides (Sol-B2)
    sim_cls = type(sim)
    sim_hook_overrides: List[str] = []
    if getattr(sim_cls, "integrate_next_step", None) is not getattr(
        _StockSimulator, "integrate_next_step", None
    ):
        sim_hook_overrides.append("integrate_next_step")
    elif "integrate_next_step" in vars(sim):
        inst_ins = vars(sim)["integrate_next_step"]
        if inst_ins is not None:
            sim_integ = getattr(sim, "integrator", None)
            sim_model = getattr(sim, "model", None)
            expected_ins = None
            if sim_integ is not None and sim_model is not None:
                expected_ins = (
                    getattr(sim_integ, "integrate_with_update", None)
                    if _model_has_nonint_vars(sim_model)
                    else getattr(sim_integ, "integrate", None)
                )
            elif sim_integ is not None:
                expected_ins = getattr(sim_integ, "integrate", None)
            if inst_ins != expected_ins:
                sim_hook_overrides.append("integrate_next_step")
    for s_hook in (
        "_loop_update_stimulus",
        "_loop_update_history",
        "_loop_compute_node_coupling",
        "_loop_monitor_output",
        "_prepare_stimulus",
        "_prepare_local_coupling",
        "_prepare_history",
        "_prepare_monitors",
    ):
        if (
            getattr(sim_cls, s_hook, None) is not getattr(_StockSimulator, s_hook, None)
            or s_hook in vars(sim)
        ):
            sim_hook_overrides.append(s_hook)
    if sim_hook_overrides:
        reasons.append(
            f"Custom Simulator subclass {sim_cls.__name__} overrides "
            f"{', '.join(sim_hook_overrides)}"
        )

    # a. Simulator configuration state (must be configured before C++ execution)
    hist = getattr(sim, "history", None)
    if hist is None or getattr(hist, "buffer", None) is None:
        reasons.append("Simulator.history is not configured (call sim.configure() first)")
    if getattr(sim, "current_state", None) is None:
        reasons.append("Simulator.current_state is not configured (call sim.configure() first)")
    if getattr(sim, "number_of_nodes", None) is None:
        reasons.append("Simulator.number_of_nodes is not configured (call sim.configure() first)")

    # b. Profile, coupling_schedule, rng_mode
    resolved_profile: Optional[ir.ScientificProfile] = None
    try:
        resolved_profile, _ = resolve_classic_profile(profile)
    except ValueError as exc:
        reasons.append(str(exc))

    resolved_schedule: Optional[ir.CouplingStageMode] = None
    try:
        resolved_schedule, _ = resolve_classic_coupling_schedule(coupling_schedule)
    except ValueError as exc:
        reasons.append(str(exc))

    if rng_mode not in ("numpy", "philox"):
        reasons.append(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'"
        )

    # h. Connectivity & Surface (compute n_nodes_hint early for read-only param checks)
    conn = getattr(sim, "connectivity", None)
    surf = getattr(sim, "surface", None)
    n_nodes_hint: Optional[int] = None
    if conn is None or getattr(conn, "weights", None) is None:
        reasons.append("Simulator.connectivity is not configured (missing weights)")
    else:
        w_arr = np.asarray(conn.weights)
        if w_arr.ndim != 2 or w_arr.shape[0] != w_arr.shape[1] or w_arr.shape[0] <= 0:
            reasons.append(f"Simulator.connectivity.weights has invalid shape {w_arr.shape}")
        else:
            n_nodes_hint = int(w_arr.shape[0])
            if not np.all(np.isfinite(w_arr)):
                reasons.append("Simulator.connectivity.weights contains non-finite values")
        idelays_raw = getattr(conn, "idelays", None)
        if idelays_raw is None:
            reasons.append("Simulator.connectivity.idelays is not configured")
        else:
            d_arr = np.asarray(idelays_raw)
            if d_arr.shape != w_arr.shape:
                reasons.append(
                    f"Simulator.connectivity.idelays shape {d_arr.shape} != weights shape {w_arr.shape}"
                )
            elif not np.all(np.isfinite(d_arr)) or np.any(d_arr < 0):
                reasons.append("Simulator.connectivity.idelays must be finite and >= 0")

    if surf is not None:
        rm = getattr(surf, "region_mapping", None)
        if rm is None:
            reasons.append("Simulator.surface is missing region_mapping")
        else:
            n_nodes_hint = int(len(rm))
    if getattr(sim, "number_of_nodes", None) is not None:
        n_nodes_hint = int(sim.number_of_nodes)

    # c. Model
    model = getattr(sim, "model", None)
    model_info = None
    model_n_svar: Optional[int] = None
    model_n_modes: int = 1
    model_cvars: Optional[List[int]] = None
    if model is None:
        reasons.append("Simulator.model is not configured")
    else:
        cls = type(model)
        cls_name = cls.__name__
        is_stock_module = cls.__module__.startswith("tvb.simulator.models.")
        model_rejected = False
        model_n_modes = int(getattr(model, "number_of_modes", 1))

        def _has_custom_instance_dfun(m_obj, m_cls) -> bool:
            if "dfun" not in vars(m_obj):
                return False
            # Stock Hopfield.configure() binds self.dfun = self.dfunDyn when np.any(dynamic).
            if (
                m_cls is tvb_models.Hopfield
                and vars(m_obj).get("dfun") == getattr(m_obj, "dfunDyn", None)
            ):
                return False
            return True

        def _has_custom_instance_observe(m_obj) -> bool:
            if "observe" not in vars(m_obj):
                return False
            obs = vars(m_obj)["observe"]
            code = getattr(obs, "code", None)
            return not (
                isinstance(code, str) and code.startswith("def observe(state):\n")
            )

        # B6: reject non-integrated state variables and update_state_variables_* hooks.
        if _model_has_nonint_vars(model):
            reasons.append(
                f"Model {cls_name} has non-integrated state variables (has_nonint_vars=True)"
            )
            model_rejected = True

        for hook_name in (
            "update_state_variables_before_integration",
            "update_state_variables_after_integration",
        ):
            if (
                getattr(cls, hook_name, None) is not getattr(tvb_model_base.Model, hook_name, None)
                or hook_name in vars(model)
            ):
                reasons.append(
                    f"Model {cls_name} overrides {hook_name}, which is not supported by cpp_hybrid IR"
                )
                model_rejected = True

        if "update_derived_parameters" in vars(model):
            reasons.append(
                f"Model {cls_name} has instance-level override of update_derived_parameters"
            )
            model_rejected = True

        if not model_rejected:
            if is_stock_module:
                inst_overrides = []
                if _has_custom_instance_dfun(model, cls):
                    inst_overrides.append("dfun")
                if _has_custom_instance_observe(model):
                    inst_overrides.append("observe")
                if inst_overrides:
                    reasons.append(
                        f"Model {cls_name} has instance-level override of {', '.join(inst_overrides)}"
                    )
                    model_rejected = True
                else:
                    try:
                        model_info = _lookup_model_info(model)
                    except (KeyError, ValueError, RuntimeError, NotImplementedError) as exc:
                        reasons.append(str(exc))
                        model_rejected = True
            else:
                stock_base = next(
                    (
                        b
                        for b in cls.__mro__[1:]
                        if b.__module__.startswith("tvb.simulator.models.")
                    ),
                    None,
                )
                overridden = []
                if stock_base is not None:
                    if (
                        getattr(cls, "dfun", None) is not getattr(stock_base, "dfun", None)
                        or _has_custom_instance_dfun(model, cls)
                    ):
                        overridden.append("dfun")
                    if (
                        getattr(cls, "observe", None) is not getattr(stock_base, "observe", None)
                        or _has_custom_instance_observe(model)
                    ):
                        overridden.append("observe")
                    if (
                        getattr(cls, "update_derived_parameters", None)
                        is not getattr(stock_base, "update_derived_parameters", None)
                    ):
                        overridden.append("update_derived_parameters")
                else:
                    if _has_custom_instance_dfun(model, cls):
                        overridden.append("dfun")
                    if _has_custom_instance_observe(model):
                        overridden.append("observe")
                    if (
                        getattr(cls, "update_derived_parameters", None)
                        is not getattr(tvb_model_base.Model, "update_derived_parameters", None)
                    ):
                        overridden.append("update_derived_parameters")

                info_lookup = _ir.find_model_by_name(cls_name)
                stock_cls_with_name = getattr(tvb_models, cls_name, None)
                shadows_stock = (
                    isinstance(stock_cls_with_name, type)
                    and stock_cls_with_name is not cls
                    and stock_cls_with_name.__module__.startswith("tvb.simulator.models.")
                )
                if info_lookup is None:
                    if overridden:
                        reasons.append(
                            f"Custom model subclass {cls_name} overrides {', '.join(overridden)} "
                            "and is not registered in cpp_hybrid ModelRegistry"
                        )
                    else:
                        reasons.append(
                            f"Model {cls_name!r} is not registered in cpp_hybrid ModelRegistry"
                        )
                    model_rejected = True
                elif shadows_stock and (overridden or not issubclass(cls, stock_cls_with_name)):
                    if overridden:
                        reasons.append(
                            f"Custom model subclass {cls_name} overrides {', '.join(overridden)} "
                            f"relative to stock {stock_cls_with_name.__name__} and cannot be lowered as {info_lookup.name}"
                        )
                    else:
                        reasons.append(
                            f"Custom model class {cls_name} shadows stock tvb.simulator.models.{cls_name} "
                            f"and cannot be lowered as {info_lookup.name}"
                        )
                    model_rejected = True
                elif (
                    overridden
                    and stock_base is not None
                    and stock_base is not tvb_model_base.Model
                    and stock_base.__name__ == cls_name
                ):
                    reasons.append(
                        f"Custom model subclass {cls_name} overrides {', '.join(overridden)} "
                        f"relative to stock {stock_base.__name__} and cannot be lowered as {info_lookup.name}"
                    )
                    model_rejected = True
                else:
                    model_info = info_lookup

        if not model_rejected and model_info is not None:
            model_n_svar = int(model_info.n_svar)
            # R1-B13: ModelNumbaDfun subclasses do not support number_of_modes > 1.
            if isinstance(model, tvb_model_base.ModelNumbaDfun) and model_n_modes > 1:
                reasons.append(
                    f"Model {cls_name} (ModelNumbaDfun) does not support "
                    f"number_of_modes > 1 (got {model_n_modes})"
                )
            # B13: Hopfield mixed spatialized dynamic under ClassicCompat.
            if cls is tvb_models.Hopfield or issubclass(cls, tvb_models.Hopfield):
                dyn_raw = getattr(model, "dynamic", None)
                if dyn_raw is not None:
                    dyn_arr = np.asarray(dyn_raw).ravel()
                    if (
                        dyn_arr.size > 1
                        and np.any(dyn_arr != 0)
                        and np.any(dyn_arr == 0)
                        and resolved_profile == _ir.ScientificProfile.ClassicCompat
                    ):
                        reasons.append(
                            "Hopfield.dynamic mixes zero and nonzero values across nodes "
                            "(Python branches globally on np.any(dynamic) vs per-node in C++)"
                        )

            try:
                _extract_voi_specs(model)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                reasons.append(f"Unsupported variables_of_interest on {cls_name}: {exc}")

            # Validate model.cvar and model.stvar index bounds (B10) and history.cvars sync (R1-B13).
            raw_cvar = getattr(model, "cvar", None)
            if raw_cvar is None:
                reasons.append(f"Model {cls_name}.cvar is not configured")
            else:
                try:
                    cvar_arr = np.atleast_1d(np.asarray(raw_cvar)).ravel()
                    if not np.issubdtype(cvar_arr.dtype, np.integer):
                        reasons.append(f"Model {cls_name}.cvar must contain integers")
                    else:
                        model_cvars = [int(c) for c in cvar_arr]
                        bad_c = [c for c in model_cvars if c < 0 or c >= model_n_svar]
                        if bad_c:
                            reasons.append(
                                f"Model {cls_name}.cvar contains out-of-range indices {bad_c} "
                                f"for n_svar={model_n_svar}"
                            )
                        elif hist is not None and getattr(hist, "cvars", None) is not None:
                            hist_cvars_list = [
                                int(c) for c in np.atleast_1d(hist.cvars).ravel()
                            ]
                            if list(model_cvars) != hist_cvars_list:
                                reasons.append(
                                    f"Simulator.model.cvar ({list(model_cvars)}) does not match "
                                    f"configured history.cvars ({hist_cvars_list})"
                                )
                except (ValueError, TypeError) as exc:
                    reasons.append(f"Invalid {cls_name}.cvar: {exc}")

            raw_stvar = getattr(model, "stvar", None)
            if raw_stvar is not None:
                try:
                    stvar_arr = np.atleast_1d(np.asarray(raw_stvar)).ravel()
                    if not np.issubdtype(stvar_arr.dtype, np.integer):
                        reasons.append(f"Model {cls_name}.stvar must contain integers")
                    else:
                        bad_st = [int(s) for s in stvar_arr if int(s) < 0 or int(s) >= model_n_svar]
                        if bad_st:
                            reasons.append(
                                f"Model {cls_name}.stvar contains out-of-range indices {bad_st} "
                                f"for n_svar={model_n_svar}"
                            )
                except (ValueError, TypeError) as exc:
                    reasons.append(f"Invalid {cls_name}.stvar: {exc}")

            # Read-only parameter check matching _pack_model_params without mutating model.
            parm_names_list = [str(p) for p in model_info.parm_names]
            indexed_counts: Dict[str, int] = {}
            for key in parm_names_list:
                if ":" in key:
                    b_attr, idx_s = key.split(":", 1)
                    indexed_counts[b_attr] = max(indexed_counts.get(b_attr, 0), int(idx_s) + 1)

            derived_slots = _MODEL_DERIVED_PARAM_SLOTS.get(cls_name, ())
            for key in parm_names_list:
                if ":" in key:
                    base_attr, idx_s = key.split(":", 1)
                    idx = int(idx_s)
                    n_coeff = indexed_counts.get(base_attr, idx + 1)
                    raw_attr = getattr(model, base_attr, None)
                    if raw_attr is None:
                        reasons.append(
                            f"Model parameter {cls_name}.{base_attr} is missing or None"
                        )
                        break
                    raw = np.asarray(raw_attr, dtype=np.float32)
                    if not np.all(np.isfinite(raw)):
                        reasons.append(
                            f"Model parameter {cls_name}.{base_attr} contains non-finite values"
                        )
                        break
                    is_zerlaut_poly = (
                        str(model_info.name)
                        in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder")
                        and base_attr in ("P_e", "P_i")
                    )
                    if is_zerlaut_poly:
                        if raw.shape not in ((10,), (10, 1)):
                            reasons.append(
                                f"Model parameter {cls_name}.{base_attr} has unsupported "
                                f"shape {raw.shape}; expected (10,) or (10, 1)"
                            )
                            break
                    elif raw.ndim == 1:
                        if idx >= raw.size:
                            reasons.append(
                                f"Model parameter {cls_name}.{base_attr} index {idx} "
                                f"out of range for shape {raw.shape}"
                            )
                            break
                    elif (
                        raw.ndim == 2
                        and raw.shape[1] == 1
                        and n_coeff > 1
                        and raw.shape[0] >= n_coeff
                        and raw.shape[0] > idx
                    ):
                        # Column vector reshaped by _spatialize_model_parameters when n_nodes == n_coeff (B14).
                        pass
                    elif raw.ndim == 2:
                        if raw.shape[1] <= idx or (
                            n_nodes_hint is not None and raw.shape[0] not in (1, n_nodes_hint)
                        ):
                            reasons.append(
                                f"Model parameter {cls_name}.{base_attr} has incompatible "
                                f"shape {raw.shape} for n_nodes={n_nodes_hint}"
                            )
                            break
                    else:
                        reasons.append(
                            f"Model parameter {cls_name}.{base_attr} has unsupported shape {raw.shape}"
                        )
                        break
                else:
                    val = getattr(model, key, None)
                    if val is None:
                        if key in derived_slots and hasattr(model, "update_derived_parameters"):
                            continue
                        reasons.append(
                            f"Model parameter {cls_name}.{key} is missing or None"
                        )
                        break
                    raw = np.asarray(val, dtype=np.float32)
                    if not np.all(np.isfinite(raw)):
                        reasons.append(
                            f"Model parameter {cls_name}.{key} contains non-finite values"
                        )
                        break
                    flat = raw.ravel()
                    if flat.size != 1 and n_nodes_hint is not None:
                        if not (
                            flat.size == n_nodes_hint
                            and (raw.ndim <= 1 or raw.squeeze().ndim <= 1)
                        ):
                            reasons.append(
                                f"Model parameter {cls_name}.{key} has incompatible "
                                f"shape {raw.shape} for n_nodes={n_nodes_hint}"
                            )
                            break

            # B9: Dynamic derived_data size validation (handles ReducedSet* for any n_modes >= 1).
            if model_n_modes < 1:
                reasons.append(
                    f"Model {cls_name} has invalid number_of_modes={model_n_modes}"
                )
            else:
                try:
                    expected_derived = _expected_derived_size(model_info, model_n_modes)
                except ValueError as exc:
                    reasons.append(str(exc))
                    expected_derived = 0
                if expected_derived > 0:
                    try:
                        packed_derived = np.ascontiguousarray(
                            dfungen.pack_derived_data(model), dtype=np.float32
                        ).ravel()
                        if packed_derived.size != expected_derived:
                            reasons.append(
                                f"Model {cls_name} derived_data size ({packed_derived.size}) "
                                f"!= expected ({expected_derived}) for number_of_modes={model_n_modes}"
                            )
                        elif not np.all(np.isfinite(packed_derived)):
                            reasons.append(
                                f"Model {cls_name} derived_data contains non-finite values"
                            )
                    except (KeyError, ValueError, RuntimeError, AttributeError, NotImplementedError) as exc:
                        reasons.append(
                            f"Failed to pack derived data for {cls_name}: {exc}"
                        )

    # d. Integrator
    integ = getattr(sim, "integrator", None)
    dt_val: Optional[float] = None
    if integ is None:
        reasons.append("Simulator.integrator is not configured")
    else:
        raw_dt = getattr(integ, "dt", None)
        if raw_dt is None or not math.isfinite(float(raw_dt)) or float(raw_dt) <= 0.0:
            reasons.append(f"Simulator.integrator.dt must be finite and > 0, got {raw_dt!r}")
        else:
            dt_val = float(raw_dt)
        integ_cls = type(integ)
        supported_integrators = (
            tvb_integ.EulerDeterministic,
            tvb_integ.EulerStochastic,
            tvb_integ.HeunDeterministic,
            tvb_integ.HeunStochastic,
            tvb_integ.RungeKutta4thOrderDeterministic,
            tvb_integ.Identity,
            tvb_integ.IdentityStochastic,
        )
        if isinstance(integ, tvb_integ.SciPyODEBase):
            reasons.append(
                f"SciPy adaptive integrator {integ_cls.__name__} is not supported by cpp_hybrid IR"
            )
        else:
            integ_base = next(
                (b for b in integ_cls.__mro__ if b in supported_integrators),
                None,
            )
            if integ_base is None:
                reasons.append(
                    f"Integrator {integ_cls.__name__} is not supported by cpp_hybrid IR"
                )
            else:
                integ_ov = [
                    meth
                    for meth in (
                        "scheme",
                        "integrate",
                        "integrate_with_update",
                        "bound_state",
                        "clamp_state",
                        "bound_and_clamp",
                        "bound_integration_state",
                        "clamp_integration_state",
                        "integration_bound_and_clamp",
                        "_bound_state",
                    )
                    if getattr(integ_cls, meth, None) is not getattr(integ_base, meth, None)
                    or meth in vars(integ)
                ]
                if integ_ov:
                    reasons.append(
                        f"Custom integrator subclass {integ_cls.__name__} overrides "
                        f"{', '.join(integ_ov)} relative to {integ_base.__name__}"
                    )
                if (
                    resolved_schedule == _ir.CouplingStageMode.PerStage
                    and integ_base is tvb_integ.RungeKutta4thOrderDeterministic
                ):
                    reasons.append(
                        "CouplingStageMode.PerStage is not supported with RungeKutta4thOrderDeterministic"
                    )

                # B5 / R1-B13: Validate integrator/model state_variable_boundaries (prefer cached).
                if model is not None and model_n_svar is not None:
                    try:
                        _extract_sv_bounds(
                            model, model_n_svar, integrator=integ, prefer_cached=True
                        )
                    except (ValueError, NotImplementedError, TypeError, IndexError) as exc:
                        reasons.append(f"Unsupported state_variable_boundaries: {exc}")

                # B10 / R1-B13: Validate integrator clamped_state_variable_indices/values (prefer cached).
                if model_n_svar is not None and n_nodes_hint is not None:
                    try:
                        _extract_clamps(
                            integ,
                            n_nodes_hint,
                            model_n_modes,
                            n_svar=model_n_svar,
                            prefer_cached=True,
                        )
                    except (ValueError, TypeError, IndexError) as exc:
                        reasons.append(f"Unsupported clamped_state_variables: {exc}")

                if isinstance(integ, tvb_integ.IntegratorStochastic):
                    exp_noise_shape = (
                        (model_n_svar, n_nodes_hint, model_n_modes)
                        if (model_n_svar is not None and n_nodes_hint is not None)
                        else None
                    )
                    _check_noise_support(
                        getattr(integ, "noise", None),
                        label="integrator.noise",
                        reasons=reasons,
                        ir_mod=_ir,
                        expected_shape=exp_noise_shape,
                        state_variable_mask=getattr(model, "state_variable_mask", None)
                        if model is not None
                        else None,
                        classic_broadcast=True,
                    )

    # e. Coupling
    cfun = getattr(sim, "coupling", None)
    if cfun is None:
        reasons.append("Simulator.coupling is not configured")
    else:
        c_cls = type(cfun)
        supported_couplings = (
            tvb_coupling.Linear,
            tvb_coupling.Scaling,
            tvb_coupling.HyperbolicTangent,
            tvb_coupling.Sigmoidal,
            tvb_coupling.SigmoidalJansenRit,
            tvb_coupling.PreSigmoidal,
            tvb_coupling.Difference,
            tvb_coupling.Kuramoto,
        )
        c_base = next(
            (b for b in c_cls.__mro__ if b in supported_couplings),
            None,
        )
        if c_base is None:
            reasons.append(
                f"Coupling {c_cls.__name__} is not supported by cpp_hybrid IR"
            )
        else:
            c_ov = [
                meth
                for meth in ("__call__", "pre", "post")
                if getattr(c_cls, meth, None) is not getattr(c_base, meth, None)
                or meth in vars(cfun)
            ]
            if c_ov:
                reasons.append(
                    f"Custom coupling subclass {c_cls.__name__} overrides "
                    f"{', '.join(c_ov)} relative to {c_base.__name__}"
                )

            # B4 / R1-B13: Reject spatialized / non-uniform, non-finite, or broadcast-incompatible coupling parameters.
            cfun_bcast_shape = None
            if (
                model_cvars is not None
                and conn is not None
                and getattr(conn, "weights", None) is not None
                and np.asarray(conn.weights).ndim == 2
                and np.asarray(conn.weights).shape[0] > 0
            ):
                cfun_bcast_shape = (
                    len(model_cvars),
                    int(np.asarray(conn.weights).shape[0]),
                    model_n_modes,
                )
            cfun_attrs = _IR_CFUN_PARAM_ATTRS.get(c_base.__name__, ())
            for attr_name, _ in cfun_attrs:
                val = getattr(cfun, attr_name, None)
                if val is None:
                    continue
                arr = np.asarray(val)
                flat = arr.ravel()
                if flat.size == 0:
                    reasons.append(f"Coupling {c_cls.__name__}.{attr_name} is empty")
                elif flat.size > 1 and not np.all(flat == flat[0]):
                    reasons.append(
                        f"Coupling {c_cls.__name__}.{attr_name} has non-uniform "
                        f"spatialized/array values (shape {arr.shape})"
                    )
                else:
                    if cfun_bcast_shape is not None and arr.ndim > 0 and flat.size > 1:
                        try:
                            np.broadcast_to(arr, cfun_bcast_shape)
                        except ValueError:
                            reasons.append(
                                f"Coupling {c_cls.__name__}.{attr_name} shape {arr.shape} "
                                f"is not broadcast-compatible with {cfun_bcast_shape}"
                            )
                            continue
                    try:
                        if not math.isfinite(float(flat[0])):
                            reasons.append(
                                f"Coupling {c_cls.__name__}.{attr_name} must be finite"
                            )
                    except (ValueError, TypeError):
                        reasons.append(
                            f"Coupling {c_cls.__name__}.{attr_name} is not numeric"
                        )

            # B10: Coupling arity & mode compatibility.
            is_collapsing_cfun = False
            if c_base is tvb_coupling.PreSigmoidal:
                dyn_arr = np.asarray(getattr(cfun, "dynamic", False)).ravel()
                if dyn_arr.size == 0 or (dyn_arr.size > 1 and not np.all(dyn_arr == dyn_arr[0])):
                    reasons.append("PreSigmoidal.dynamic must be a uniform scalar boolean")
                else:
                    is_dynamic = bool(dyn_arr[0])
                    if not is_dynamic and resolved_profile == _ir.ScientificProfile.ClassicCompat:
                        reasons.append(
                            "Classic PreSigmoidal(dynamic=False) uses legacy transposed-axis "
                            "reduction; use dynamic=True or Python backend"
                        )
                    elif is_dynamic:
                        is_collapsing_cfun = True
                        if model_cvars is not None and len(model_cvars) < 2:
                            reasons.append(
                                "PreSigmoidal(dynamic=True) requires len(model.cvar) >= 2, "
                                f"got {len(model_cvars)}"
                            )
                        if (
                            resolved_profile == _ir.ScientificProfile.ClassicCompat
                            and model_n_modes > 1
                        ):
                            reasons.append(
                                "Classic PreSigmoidal(dynamic=True) does not support "
                                f"number_of_modes > 1 (got {model_n_modes})"
                            )
            elif c_base is tvb_coupling.SigmoidalJansenRit:
                is_collapsing_cfun = True
                if model_cvars is not None and len(model_cvars) != 2:
                    reasons.append(
                        "SigmoidalJansenRit requires len(model.cvar) == 2, "
                        f"got {len(model_cvars)}"
                    )

            if (
                not is_collapsing_cfun
                and model_info is not None
                and model_cvars is not None
                and len(model_cvars) > int(model_info.n_cvar)
            ):
                reasons.append(
                    f"Model {model_info.name}.cvar length ({len(model_cvars)}) exceeds "
                    f"compiled n_cvar ({int(model_info.n_cvar)})"
                )

    # f. Monitors
    raw_mons = getattr(sim, "monitors", None)
    if raw_mons is None:
        mons_seq = ()
    elif isinstance(raw_mons, _AbcSequence):
        mons_seq = raw_mons
    else:
        mons_seq = (raw_mons,)

    supported_monitors = (
        tvb_mon.Raw,
        tvb_mon.SubSample,
        tvb_mon.TemporalAverage,
        tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage,
        tvb_mon.AfferentCoupling,
        tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.Projection,
        tvb_mon.EEG,
        tvb_mon.MEG,
        tvb_mon.iEEG,
        tvb_mon.Bold,
        tvb_mon.BoldRegionROI,
    )
    proj_monitors = (tvb_mon.Projection, tvb_mon.EEG, tvb_mon.MEG, tvb_mon.iEEG)
    periodic_monitors = (
        tvb_mon.SubSample,
        tvb_mon.TemporalAverage,
        tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage,
        tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.Projection,
        tvb_mon.EEG,
        tvb_mon.MEG,
        tvb_mon.iEEG,
        tvb_mon.Bold,
        tvb_mon.BoldRegionROI,
    )

    n_model_vois = (
        len(getattr(model, "variables_of_interest", ()))
        if model is not None
        else None
    )

    for mon in mons_seq:
        m_cls = type(mon)
        m_name = m_cls.__name__
        if m_name in _CLASSIC_UNSUPPORTED_MONITOR_NAMES:
            reasons.append(
                f"Monitor {m_name} is not supported by classic cpp_hybrid execution"
            )
            continue

        # Walk MRO to find the most specific stock TVB monitor class (preserving
        # AfferentCoupling < RawVoi < Raw precedence).
        m_base = None
        rejected_base = None
        for b in m_cls.__mro__:
            if b.__name__ in _CLASSIC_UNSUPPORTED_MONITOR_NAMES:
                rejected_base = b
                break
            if b in supported_monitors:
                m_base = b
                break
            if b.__module__.startswith("tvb.simulator.monitors") and b is not tvb_mon.Monitor:
                rejected_base = b
                break

        if rejected_base is not None or m_base is None:
            reasons.append(
                f"Monitor {m_name} is not supported by classic cpp_hybrid execution"
            )
            continue

        m_ov = [
            meth
            for meth in ("record", "sample")
            if getattr(m_cls, meth, None) is not getattr(m_base, meth, None)
            or meth in vars(mon)
        ]
        if m_ov:
            reasons.append(
                f"Custom monitor subclass {m_name} overrides {', '.join(m_ov)} "
                f"relative to {m_base.__name__}"
            )
            continue

        # B10 / R1-B13: Check monitor configuration (dt, istep, period, VOIs, and per-kind buffers).
        m_dt = getattr(mon, "dt", None)
        if m_dt is None or not math.isfinite(float(m_dt)) or float(m_dt) <= 0.0:
            reasons.append(
                f"Monitor {m_name}.dt is not configured (got {m_dt!r}; call sim.configure() first)"
            )
        if m_base in periodic_monitors:
            m_period = getattr(mon, "period", None)
            if m_period is None or not math.isfinite(float(m_period)) or float(m_period) <= 0.0:
                reasons.append(f"Monitor {m_name}.period must be finite and > 0, got {m_period!r}")
            m_istep = getattr(mon, "istep", None)
            if m_istep is None or int(m_istep) < 1:
                reasons.append(f"Monitor {m_name}.istep is not configured (got {m_istep!r})")

        if m_base is not tvb_mon.Raw:
            try:
                m_vois = _monitor_voi_indices(mon)
            except (ValueError, TypeError) as exc:
                reasons.append(f"Monitor {m_name} has invalid variables_of_interest: {exc}")
                m_vois = []
            if m_vois:
                is_aff_mon = m_base in (
                    tvb_mon.AfferentCoupling,
                    tvb_mon.AfferentCouplingTemporalAverage,
                )
                voi_limit = (
                    len(model_cvars)
                    if (is_aff_mon and model_cvars is not None)
                    else n_model_vois
                )
                if voi_limit is not None:
                    bad_v = [v for v in m_vois if v < 0 or v >= voi_limit]
                    if bad_v:
                        reasons.append(
                            f"Monitor {m_name} variables_of_interest {bad_v} out of range [0, {voi_limit})"
                        )

        if m_base in (tvb_mon.TemporalAverage, tvb_mon.AfferentCouplingTemporalAverage):
            st_buf = getattr(mon, "_stock", None)
            if st_buf is None or np.asarray(st_buf).ndim != 4:
                reasons.append(f"Monitor {m_name}._stock is not configured")

        if m_base is tvb_mon.SpatialAverage:
            sm_attr = getattr(mon, "spatial_mean", None)
            if sm_attr is None:
                reasons.append("SpatialAverage.spatial_mean is not configured")
            else:
                try:
                    sm_arr = _resolve_spatial_mean(mon, sim=sim)
                    if sm_arr.shape[0] <= 0:
                        reasons.append("SpatialAverage.spatial_mean has 0 rows")
                    elif n_nodes_hint is not None and sm_arr.shape[1] != n_nodes_hint:
                        reasons.append(
                            f"SpatialAverage.spatial_mean cols ({sm_arr.shape[1]}) != n_nodes ({n_nodes_hint})"
                        )
                    elif not np.all(np.isfinite(sm_arr)):
                        reasons.append("SpatialAverage.spatial_mean contains non-finite values")
                except (ValueError, TypeError, AttributeError) as exc:
                    reasons.append(f"Invalid SpatialAverage configuration: {exc}")

        if m_base in proj_monitors:
            p_steps = getattr(mon, "_period_in_steps", None)
            if p_steps is None or int(p_steps) < 1:
                reasons.append(
                    f"Monitor {m_name}._period_in_steps is not configured (got {p_steps!r})"
                )
            if getattr(mon, "_state", None) is None:
                reasons.append(f"Monitor {m_name}._state is not configured")
            n_sens_m: Optional[int] = None
            gain_arr = None
            try:
                gain_arr = _extract_projection_gain(mon)
                n_sens_m = int(gain_arr.shape[0])
                if n_nodes_hint is not None and int(gain_arr.shape[1]) != n_nodes_hint:
                    reasons.append(
                        f"Monitor {m_name}.gain cols ({gain_arr.shape[1]}) != n_nodes ({n_nodes_hint})"
                    )
            except (ValueError, TypeError, AttributeError) as exc:
                reasons.append(f"Monitor {m_name} gain is not configured: {exc}")

            if n_sens_m is not None:
                sensors = getattr(mon, "sensors", None)
                if sensors is not None and getattr(sensors, "usable", None) is not None:
                    u_arr = np.asarray(sensors.usable).ravel()
                    if u_arr.size > 0 and u_arr.size != n_sens_m:
                        reasons.append(
                            f"Monitor {m_name}.sensors.usable length ({u_arr.size}) != n_sensors ({n_sens_m})"
                        )
                if m_base is tvb_mon.EEG:
                    try:
                        rv = _extract_eeg_ref_vec(
                            mon,
                            n_sens_m,
                            profile=resolved_profile or _ir.ScientificProfile.ClassicCompat,
                            gain=gain_arr,
                        )
                        if rv is not None and not np.all(np.isfinite(rv)):
                            reasons.append("EEG ref_vec contains non-finite values")
                    except (ValueError, TypeError) as exc:
                        reasons.append(f"Invalid EEG reference configuration: {exc}")

            obs = getattr(mon, "obsnoise", None)
            if obs is not None:
                m_voi_cnt = len(_monitor_voi_indices(mon)) or (n_model_vois or 0)
                _check_noise_support(
                    obs,
                    label=f"{m_name}.obsnoise",
                    reasons=reasons,
                    ir_mod=_ir,
                    is_obsnoise=True,
                    obs_profile=resolved_profile,
                    obs_shape=(m_voi_cnt, n_sens_m) if n_sens_m is not None else None,
                )

        if m_base in (tvb_mon.Bold, tvb_mon.BoldRegionROI):
            if dt_val is not None and dt_val > 4.0:
                reasons.append(
                    f"Monitor {m_name} requires integrator.dt <= 4.0 ms (got dt={dt_val})"
                )
            ii_val = getattr(mon, "_interim_istep", None)
            if ii_val is None or int(ii_val) < 1:
                reasons.append(
                    f"Monitor {m_name}._interim_istep is not configured or < 1 (got {ii_val!r})"
                )
            if getattr(mon, "_stock", None) is None or np.asarray(mon._stock).ndim != 4:
                reasons.append(f"Monitor {m_name}._stock is not configured")
            if getattr(mon, "_interim_stock", None) is None or np.asarray(mon._interim_stock).ndim != 4:
                reasons.append(f"Monitor {m_name}._interim_stock is not configured")
            hrf_raw = getattr(mon, "hemodynamic_response_function", None)
            if hrf_raw is None:
                reasons.append(f"Monitor {m_name}.hemodynamic_response_function is not configured")
            else:
                hrf_arr = np.asarray(hrf_raw, dtype=np.float64).ravel()
                if hrf_arr.size == 0 or not np.all(np.isfinite(hrf_arr)):
                    reasons.append(
                        f"Monitor {m_name}.hemodynamic_response_function must be non-empty and finite"
                    )
            hrf_eq = getattr(mon, "hrf_kernel", None)
            if hrf_eq is None:
                reasons.append(f"Monitor {m_name}.hrf_kernel is not configured")
            elif not isinstance(hrf_eq, _ir.EquationSpec):
                eq_cls = type(hrf_eq)
                if not eq_cls.__module__.startswith("tvb.datatypes.equations"):
                    stock_eq = next(
                        (
                            b
                            for b in eq_cls.__mro__[1:]
                            if b.__module__.startswith("tvb.datatypes.equations")
                        ),
                        None,
                    )
                    if stock_eq is None or (
                        getattr(eq_cls, "evaluate", None) is not getattr(stock_eq, "evaluate", None)
                        or "evaluate" in vars(hrf_eq)
                    ):
                        reasons.append(
                            f"Monitor {m_name} uses custom hrf_kernel {eq_cls.__name__}"
                        )
                try:
                    _lower_equation(hrf_eq)
                except (NotImplementedError, ValueError, TypeError) as exc:
                    reasons.append(f"Monitor {m_name} has unsupported hrf_kernel: {exc}")

        if m_base is tvb_mon.BoldRegionROI:
            rm_b = getattr(mon, "region_mapping", None)
            if rm_b is None and surf is not None:
                rm_b = getattr(surf, "region_mapping", None)
            if rm_b is None:
                reasons.append(
                    "BoldRegionROI requires a surface simulation or explicit region_mapping"
                )
            else:
                rm_arr = np.asarray(getattr(rm_b, "array_data", rm_b)).ravel()
                n_rois_b = getattr(mon, "no_regions", None)
                if n_rois_b is None and conn is not None:
                    n_rois_b = getattr(conn, "number_of_regions", None)
                if n_nodes_hint is not None and rm_arr.size != n_nodes_hint:
                    reasons.append(
                        f"BoldRegionROI region_mapping length ({rm_arr.size}) != n_nodes ({n_nodes_hint})"
                    )
                if n_rois_b is None or int(n_rois_b) <= 0:
                    reasons.append("BoldRegionROI requires no_regions > 0")
                elif rm_arr.size > 0 and (
                    int(np.min(rm_arr)) < 0 or int(np.max(rm_arr)) >= int(n_rois_b)
                ):
                    reasons.append(
                        f"BoldRegionROI region_mapping entries out of range [0, {int(n_rois_b)})"
                    )

    # f2. Shared RandomState identity check across stochastic integrator & monitors (Sol-B2)
    seen_rng_streams: Dict[int, str] = {}
    if integ is not None and isinstance(integ, tvb_integ.IntegratorStochastic):
        integ_nz = getattr(integ, "noise", None)
        integ_rs = getattr(integ_nz, "random_stream", None) if integ_nz is not None else None
        if integ_rs is not None:
            seen_rng_streams[id(integ_rs)] = "integrator.noise.random_stream"
    for mi, mon in enumerate(mons_seq):
        obs = getattr(mon, "obsnoise", None)
        obs_rs = getattr(obs, "random_stream", None) if obs is not None else None
        if obs_rs is not None:
            owner_lbl = f"monitors[{mi}]({type(mon).__name__}).obsnoise.random_stream"
            rs_id = id(obs_rs)
            if rs_id in seen_rng_streams:
                reasons.append(
                    f"Shared RandomState instance between {seen_rng_streams[rs_id]} and "
                    f"{owner_lbl} is not supported by cpp_hybrid IR"
                )
            else:
                seen_rng_streams[rs_id] = owner_lbl

    # g. Stimulus
    stim = getattr(sim, "stimulus", None)
    if stim is not None:
        s_cls = type(stim)
        supported_stims = (tvb_patterns.StimuliRegion, tvb_patterns.StimuliSurface)
        s_base = next(
            (b for b in s_cls.__mro__ if b in supported_stims),
            None,
        )
        if s_base is None:
            reasons.append(
                f"Stimulus {s_cls.__name__} is not supported by cpp_hybrid IR; "
                "expected StimuliRegion or StimuliSurface"
            )
        else:
            s_ov = [
                meth
                for meth in ("configure_time", "configure_space", "__call__")
                if getattr(s_cls, meth, None) is not getattr(s_base, meth, None)
                or meth in vars(stim)
            ]
            if s_ov:
                reasons.append(
                    f"Custom stimulus subclass {s_cls.__name__} overrides "
                    f"{', '.join(s_ov)} relative to {s_base.__name__}"
                )
            else:
                sp_pat = getattr(stim, "_spatial_pattern", None)
                if sp_pat is None:
                    reasons.append(
                        f"Stimulus {s_cls.__name__} spatial_pattern is not configured"
                    )
                else:
                    sp_arr = np.asarray(sp_pat, dtype=np.float64).ravel()
                    eff_size = sp_arr.size
                    if (
                        surf is not None
                        and isinstance(stim, tvb_patterns.StimuliSurface)
                        and n_nodes_hint is not None
                        and sp_arr.size == int(getattr(surf, "number_of_vertices", 0))
                        and sp_arr.size < n_nodes_hint
                    ):
                        eff_size = n_nodes_hint
                    if n_nodes_hint is not None and eff_size != n_nodes_hint:
                        reasons.append(
                            f"Stimulus spatial_pattern size ({sp_arr.size}) != n_nodes ({n_nodes_hint})"
                        )
                    if not np.all(np.isfinite(sp_arr)):
                        reasons.append("Stimulus spatial_pattern contains non-finite values")

                t_eq = getattr(stim, "temporal", None)
                t_pat = getattr(stim, "_temporal_pattern", None)
                if t_eq is None and t_pat is None:
                    reasons.append(f"Stimulus {s_cls.__name__} has no temporal equation or pattern")
                elif t_eq is not None:
                    if _is_stock_analytic_temporal_equation(t_eq):
                        try:
                            _lower_equation(t_eq)
                        except (NotImplementedError, ValueError, TypeError) as exc:
                            reasons.append(f"Invalid stimulus temporal equation: {exc}")
                    elif not callable(getattr(t_eq, "evaluate", None)):
                        reasons.append(
                            f"Stimulus temporal equation {type(t_eq).__name__} is not callable (missing evaluate)"
                        )
                if t_pat is not None and not np.all(np.isfinite(np.asarray(t_pat, dtype=np.float64))):
                    reasons.append("Stimulus temporal_pattern contains non-finite values")

    return len(reasons) == 0, reasons


def _steps_until_next_monitor_emit(
    cm,
    cur_t_abs: int,
    steps_elapsed: int,
    window_accum_kinds,
) -> int:
    """Return exact steps until compiled monitor ``cm`` next emits (>= 1)."""
    istep = max(1, int(cm.istep))
    if cm.sample_mode == ir.SampleMode.WindowAverage and cm.kind in window_accum_kinds:
        return istep - (steps_elapsed % istep)
    return istep - (cur_t_abs % istep)


def stream_classic_simulator(
    sim,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Union[str, ir.ScientificProfile] = "classic_compat",
    coupling_schedule: Union[str, ir.CouplingStageMode] = "once_per_step",
    rng_mode: str = "numpy",
) -> Iterator[List[Optional[Tuple[float, np.ndarray]]]]:
    """Stream classic ``Simulator.__call__`` monitor records from ``IrRunner``.

    Advances ``IrRunner`` to the exact next monitor emission step on each
    iteration and yields ``[None | (float(t), arr_3d), ...]`` of length
    ``len(sim.monitors)`` with ``arr_3d`` of shape ``(n_voi, n_space, n_modes)``.
    Breaking out of the loop or closing the generator always commits
    authoritative state back into ``sim`` at the exact ``runner.t_abs``.
    """
    prof_enum, _ = resolve_classic_profile(profile)
    sched_enum, _ = resolve_classic_coupling_schedule(coupling_schedule)
    if rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )

    def _generate() -> Iterator[List[Optional[Tuple[float, np.ndarray]]]]:
        n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
        if n_steps_check == 0:
            if simulation_length is not None:
                sim.simulation_length = float(simulation_length)
            return

        runner, compiled_net, mon_specs, n_steps_resolved = _prepare_classic_runner(
            sim,
            simulation_length=simulation_length,
            n_steps=n_steps,
            profile=prof_enum,
            coupling_schedule=sched_enum,
            rng_mode=rng_mode,
        )

        compiled_mons = list(runner.monitor_plan.monitors)
        n_mons = len(compiled_mons)
        window_accum_kinds = _window_accum_monitor_kinds()
        remaining = int(n_steps_resolved)
        steps_elapsed = 0
        out_dtype = (
            np.float64
            if prof_enum == ir.ScientificProfile.ClassicCompat
            else np.float32
        )

        try:
            while remaining > 0:
                if n_mons == 0:
                    take = remaining
                else:
                    if hasattr(runner, "steps_to_next_emit"):
                        next_emit = int(runner.steps_to_next_emit())
                        if next_emit <= 0:
                            next_emit = remaining
                    else:
                        cur_t = int(runner.t_abs)
                        next_emit = min(
                            _steps_until_next_monitor_emit(
                                cm, cur_t, steps_elapsed, window_accum_kinds
                            )
                            for cm in compiled_mons
                        )
                    take = min(remaining, next_emit)

                before = int(runner.t_abs)
                runner.advance(take)
                done = int(runner.t_abs) - before
                steps_elapsed += done
                remaining -= done

                drained = runner.drain()
                if n_mons > 0:
                    max_emit = max((len(ts) for ts, _ in drained), default=0)
                    if max_emit == 1:
                        out: List[Optional[Tuple[float, np.ndarray]]] = [
                            (float(ts[0]), np.asarray(arr[0], dtype=out_dtype))
                            if len(ts) > 0
                            else None
                            for ts, arr in drained
                        ]
                        yield out
                    elif max_emit > 1:
                        events: List[Tuple[float, int, np.ndarray]] = []
                        for mi, (ts, arr) in enumerate(drained):
                            for k in range(len(ts)):
                                events.append(
                                    (float(ts[k]), mi, np.asarray(arr[k], dtype=out_dtype))
                                )
                        events.sort(key=lambda item: (item[0], item[1]))
                        idx = 0
                        n_events = len(events)
                        while idx < n_events:
                            t_cur = events[idx][0]
                            out_row: List[Optional[Tuple[float, np.ndarray]]] = [
                                None
                            ] * n_mons
                            while (
                                idx < n_events
                                and abs(events[idx][0] - t_cur) <= 1e-12
                            ):
                                ev_t, ev_mi, ev_arr = events[idx]
                                if out_row[ev_mi] is not None:
                                    break
                                out_row[ev_mi] = (ev_t, ev_arr)
                                idx += 1
                            yield out_row

                if done < take:
                    break
        finally:
            if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
                _sync_classic_simulator_from_runner(
                    sim, runner, compiled_net, mon_specs, rng_mode
                )

    return _generate()


def run_classic_simulator(
    sim,
    *,
    simulation_length: Optional[float] = None,
    n_steps: Optional[int] = None,
    profile: Union[str, ir.ScientificProfile] = "classic_compat",
    coupling_schedule: Union[str, ir.CouplingStageMode] = "once_per_step",
    rng_mode: str = "numpy",
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Bulk fast-path execution for classic ``Simulator.run()`` via C++ IR."""
    prof_enum, _ = resolve_classic_profile(profile)
    sched_enum, _ = resolve_classic_coupling_schedule(coupling_schedule)
    if rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
        )
    out_dtype = (
        np.float64
        if prof_enum == ir.ScientificProfile.ClassicCompat
        else np.float32
    )

    n_steps_check = _resolve_classic_n_steps(sim, simulation_length, n_steps)
    if n_steps_check == 0:
        if simulation_length is not None:
            sim.simulation_length = float(simulation_length)
        return [
            (np.array([], dtype=np.float64), np.array([], dtype=out_dtype))
            for _ in (sim.monitors or ())
        ]

    raw_outputs = run_classic_slice(
        sim,
        simulation_length=simulation_length,
        n_steps=n_steps,
        profile=prof_enum,
        coupling_schedule=sched_enum,
        rng_mode=rng_mode,
    )
    formatted: List[Tuple[np.ndarray, np.ndarray]] = []
    for ts, xs in raw_outputs:
        if len(ts) == 0:
            formatted.append(
                (np.array([], dtype=np.float64), np.array([], dtype=out_dtype))
            )
        else:
            formatted.append(
                (np.asarray(ts, dtype=np.float64), np.asarray(xs, dtype=out_dtype))
            )
    return formatted


def _target_scales_raw(proj) -> Optional[np.ndarray]:
    ts = getattr(proj, "target_scales", None)
    if ts is None:
        return None
    arr = np.atleast_1d(np.asarray(ts, dtype=np.float32))
    return arr if arr.size else None


def _resolve_hybrid_profile(
    profile: Optional[Union[str, ir.ScientificProfile]],
) -> ir.ScientificProfile:
    """Resolve hybrid scientific profile (defaults to ``UnifiedV2`` when ``None``)."""
    if profile is None:
        return ir.ScientificProfile.UnifiedV2
    if isinstance(profile, ir.ScientificProfile):
        return profile
    if isinstance(profile, str):
        key = profile.strip()
        if key in ("unified_v2", "UnifiedV2"):
            return ir.ScientificProfile.UnifiedV2
        if key in ("hybrid_legacy", "HybridLegacy"):
            return ir.ScientificProfile.HybridLegacy
        if key in ("classic_compat", "ClassicCompat"):
            return ir.ScientificProfile.ClassicCompat
    raise ValueError(
        f"Unsupported hybrid scientific profile {profile!r}; "
        "expected 'unified_v2', 'hybrid_legacy', or 'classic_compat'."
    )


def _compute_init_voi_obs(
    x0: np.ndarray,
    voi_specs: Sequence[ir.VoiTerm],
    mode_reduction: ir.ModeReduction,
    voi_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Evaluate observed VOIs on an initial state ``(..., n_svar, n_nodes, n_modes)``."""
    arr = np.asarray(x0, dtype=np.float32)
    is_batched = arr.ndim == 4
    svar_axis = 1 if is_batched else 0
    obs_terms = []
    for term in voi_specs:
        if term.op == ir.VoiOp.Select:
            v = np.take(arr, int(term.a), axis=svar_axis)
        elif term.op == ir.VoiOp.Sum:
            v = np.take(arr, int(term.a), axis=svar_axis) + np.take(
                arr, int(term.b), axis=svar_axis
            )
        else:
            v = np.take(arr, int(term.a), axis=svar_axis) - np.take(
                arr, int(term.b), axis=svar_axis
            )
        obs_terms.append(v)
    if not obs_terms:
        n_nodes = arr.shape[2] if is_batched else arr.shape[1]
        n_modes = 1 if mode_reduction == ir.ModeReduction.Sum else arr.shape[-1]
        shape = ((arr.shape[0], 0, n_nodes, n_modes) if is_batched else (0, n_nodes, n_modes))
        return np.zeros(shape, dtype=np.float32)
    obs = np.stack(obs_terms, axis=svar_axis)
    if voi_indices:
        obs = np.take(obs, [int(i) for i in voi_indices], axis=svar_axis)
    if mode_reduction == ir.ModeReduction.Sum:
        obs = obs.sum(axis=-1, keepdims=True)
    return np.ascontiguousarray(obs, dtype=np.float32)


def _zoh_expand_trace(
    t_arr: np.ndarray,
    d_arr: np.ndarray,
    *,
    K: int,
    nstep: int,
    dt0: float,
    profile: ir.ScientificProfile,
    time_axis: int,
    init_obs: Optional[np.ndarray] = None,
    is_point_raw: bool = True,
    step_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-order-hold expand a slow-subnet trace (``K > 1``) onto the master grid."""
    if K <= 1 or nstep <= 0:
        return t_arr, d_arr
    n_emit = int(d_arr.shape[time_axis])
    so = int(step_offset)
    base_k = so // K
    expected_emit = (so + int(nstep)) // K - base_k
    dt0_eff = (
        float(np.float32(dt0))
        if profile == ir.ScientificProfile.HybridLegacy
        else float(dt0)
    )
    if is_point_raw and n_emit == expected_emit:
        out_shape = list(d_arr.shape)
        out_shape[time_axis] = int(nstep)
        expanded = np.empty(out_shape, dtype=d_arr.dtype)
        # 1-based master ticks m = step_offset + 1 .. step_offset + nstep:
        #   (m // K) == base_k hold initial/snapshot state (if provided) or first sample
        #   (m // K) > base_k hold sample index (m // K) - base_k - 1
        ticks = np.arange(so + 1, so + int(nstep) + 1, dtype=np.int64)
        if init_obs is not None:
            pre_mask = (ticks // K) == base_k
            n_pre = int(np.sum(pre_mask))
            if n_pre > 0:
                init_b = np.asarray(init_obs, dtype=d_arr.dtype)
                if time_axis == 0:
                    expanded[:n_pre] = init_b[np.newaxis, ...]
                else:
                    if init_b.ndim == 3:
                        init_b = np.broadcast_to(
                            init_b[np.newaxis, ...],
                            (d_arr.shape[0],) + init_b.shape,
                        )
                    expanded[:, :n_pre] = init_b[:, np.newaxis, ...]
            if n_pre < nstep and n_emit > 0:
                src_idx = np.minimum((ticks[n_pre:] // K) - base_k - 1, n_emit - 1)
                if time_axis == 0:
                    expanded[n_pre:] = d_arr[src_idx]
                else:
                    expanded[:, n_pre:] = d_arr[:, src_idx]
            elif n_pre < nstep:
                if time_axis == 0:
                    expanded[n_pre:] = 0.0
                else:
                    expanded[:, n_pre:] = 0.0
        else:
            if n_emit > 0:
                src_idx = np.clip((ticks // K) - base_k - 1, 0, n_emit - 1)
                if time_axis == 0:
                    expanded[:] = d_arr[src_idx]
                else:
                    expanded[:] = d_arr[:, src_idx]
            else:
                expanded.fill(0.0)
        t_out = ticks.astype(np.float64) * dt0_eff
        return t_out, expanded

    # Periodic monitors (TemporalAverage / SubSample / AfferentCouplingTemporalAverage):
    # repeat each slow-clock sample K times along time_axis, clamped to nstep.
    if n_emit == 0:
        return t_arr, d_arr
    expanded = np.repeat(d_arr, K, axis=time_axis)
    if expanded.shape[time_axis] > nstep:
        sl = [slice(None)] * expanded.ndim
        sl[time_axis] = slice(0, nstep)
        expanded = expanded[tuple(sl)]
    n_out = int(expanded.shape[time_axis])
    if n_out == nstep:
        t_out = np.arange(so + 1, so + int(nstep) + 1, dtype=np.float64) * dt0_eff
    elif t_arr.size == n_emit:
        t_out = np.repeat(np.asarray(t_arr, dtype=np.float64), K)[:n_out]
    else:
        t_out = np.arange(so + 1, so + n_out + 1, dtype=np.float64) * dt0_eff
    return t_out, np.ascontiguousarray(expanded, dtype=d_arr.dtype)


def _normalize_sweep_feature_dict(
    fdict: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Normalize v2 ``SweepFeatureOutput`` arrays to ``hybrid_common.SweepResult`` shapes.

    Squeezes the singleton ``n_modes == 1`` axis so:
      - ``psd_raw``: ``(n_sweep, n_voi, n_space, 1, n_freq)`` -> ``(n_sweep, n_voi, n_space, n_freq)``
      - 5D multi-component (``moments``, ``spectrum_stats``, ``spectrum_moments``):
        ``(n_sweep, n_comp, n_voi, n_space, 1)`` -> ``(n_sweep, n_comp, n_voi, n_space)``
      - 4D scalar features (``mean``, ``std``, ``median``, ...):
        ``(n_sweep, n_voi, n_space, 1)`` -> ``(n_sweep, n_voi, n_space)``
    Preserves the ``n_modes`` axis when ``n_modes > 1``.
    """
    out: Dict[str, np.ndarray] = {}
    for fname, raw in fdict.items():
        arr = np.asarray(raw, dtype=np.float64)
        if fname == "psd_raw":
            if arr.ndim == 5 and arr.shape[3] == 1:
                arr = arr[:, :, :, 0, :]
        elif arr.ndim in (4, 5) and arr.shape[-1] == 1:
            arr = arr[..., 0]
        out[str(fname)] = arr
    return out


_FS_DEPENDENT_FEATURES = frozenset(
    {"auc_trapz", "psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments"}
)
_WELCH_FEATURES = frozenset(
    {"psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments"}
)


def lower_hybrid_network(
    network_set,
    monitors: Optional[Sequence] = None,
    profile: Optional[Union[str, ir.ScientificProfile]] = ir.ScientificProfile.UnifiedV2,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    *,
    nstep: Optional[int] = None,
    rng_mode: str = "numpy",
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    split_per_subnet: bool = False,
) -> Tuple[ir.NetworkSpec, List[ir.MonitorSpec]]:
    """Lower a hybrid :class:`tvb.simulator.hybrid.network.NetworkSet` to Layer 1 IR specs.

    Returns ``(network_spec, monitor_specs)``.
    """
    from tvb.simulator import integrators as tvb_integ

    profile = _resolve_hybrid_profile(profile)
    subnets_in = list(network_set.subnets)
    if not subnets_in:
        raise ValueError("NetworkSet must contain at least one subnetwork.")

    subnet_index = {sn.name: i for i, sn in enumerate(subnets_in)}
    dt0 = min(float(sn.scheme.dt) for sn in subnets_in)

    subnet_specs: List[ir.SubnetSpec] = []
    for sn in subnets_in:
        model = sn.model
        model_info = _lookup_model_info(model, allow_custom=True)
        n_nodes = int(sn.nnodes)
        n_modes = int(getattr(model, "number_of_modes", 1))

        sn_spec = ir.SubnetSpec()
        sn_spec.name = str(sn.name)
        sn_spec.model_name = model_info.name
        sn_spec.model_id = int(model_info.id)
        if getattr(model_info, "custom_kernel", None) is not None:
            sn_spec.custom_kernel = model_info.custom_kernel
        sn_spec.n_nodes = n_nodes
        sn_spec.n_modes = n_modes
        sn_spec.dt = float(sn.scheme.dt)
        sn_spec.integrator = _lower_integrator(sn.scheme)
        sn_spec.params = _pack_model_params(model, n_nodes, model_info).ravel()

        expected_derived = _expected_derived_size(model_info, n_modes)
        if expected_derived > 0:
            packed_derived = np.ascontiguousarray(
                dfungen.pack_derived_data(model), dtype=np.float32
            ).ravel()
            if packed_derived.size == 0 and hasattr(model, "configure"):
                model.configure()
                packed_derived = np.ascontiguousarray(
                    dfungen.pack_derived_data(model), dtype=np.float32
                ).ravel()
            if packed_derived.size != expected_derived:
                raise ValueError(
                    f"{model_info.name}: packed derived_data size ({packed_derived.size}) "
                    f"!= expected ({expected_derived}) for number_of_modes={n_modes}."
                )
            if not np.all(np.isfinite(packed_derived)):
                raise ValueError(
                    f"{model_info.name}: packed derived_data contains non-finite values."
                )
            sn_spec.derived_data = packed_derived

        sv_mask = getattr(model, "state_variable_mask", None)
        if sv_mask is not None:
            mask_bool = np.asarray(sv_mask, dtype=bool).ravel()
            if mask_bool.size == int(model_info.n_svar) and not np.all(mask_bool):
                sn_spec.state_variable_mask = np.ascontiguousarray(
                    mask_bool, dtype=np.uint8
                )

        if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
            sn_spec.noise = _lower_noise(
                sn.scheme.noise,
                int(model_info.n_svar),
                n_nodes,
                n_modes,
                rng_mode=rng_mode,
                state_variable_mask=sv_mask,
            )

        sv_lo, sv_hi = _extract_sv_bounds(
            model, int(model_info.n_svar), integrator=sn.scheme
        )
        if sv_lo is not None:
            sn_spec.sv_lo = sv_lo
            sn_spec.sv_hi = sv_hi

        clamp_idx, clamp_val = _extract_clamps(
            sn.scheme, n_nodes, n_modes, n_svar=int(model_info.n_svar)
        )
        if clamp_idx:
            sn_spec.clamp_idx = clamp_idx
            sn_spec.clamp_val = clamp_val

        sn_spec.voi_specs = _extract_voi_specs(model)

        node_idx = getattr(sn, "node_indices", None)
        if node_idx is not None:
            node_idx_raw = np.asarray(node_idx)
            if (
                node_idx_raw.dtype.kind in "iu"
                and node_idx_raw.size == n_nodes
                and (
                    node_idx_raw.size == 0
                    or (
                        int(np.min(node_idx_raw)) >= np.iinfo(np.int32).min
                        and int(np.max(node_idx_raw)) <= np.iinfo(np.int32).max
                    )
                )
            ):
                sn_spec.node_indices = np.ascontiguousarray(
                    node_idx_raw, dtype=np.int32
                ).ravel()

        # Optional hybrid surface region map & local connectivity
        sn_rm = getattr(sn, "surface_region_mapping", None)
        sn_n_rois = int(getattr(sn, "n_rois", 0) or 0)
        sn_n_vertices = int(getattr(sn, "n_vertices", 0) or 0)
        if sn_rm is not None and sn_n_rois > 0:
            sn_spec.surface_map = ir.SurfaceRegionMapSpec(
                n_rois=sn_n_rois,
                n_vertices=sn_n_vertices if sn_n_vertices > 0 else n_nodes,
                region_mapping=np.ascontiguousarray(sn_rm, dtype=np.int32).ravel(),
            )

        lc_obj = getattr(sn, "local_connectivity", None)
        if lc_obj is not None and _model_uses_local_coupling(model_info):
            lc_mat = getattr(lc_obj, "effective_matrix", lc_obj)
            if lc_mat is not None and not isinstance(lc_mat, (int, float)):
                lc_csr = lc_mat.tocsr().copy()
                lc_csr.sum_duplicates()
                lc_csr.sort_indices()
                lc_csr.eliminate_zeros()
                if lc_csr.nnz > 0:
                    sn_spec.local_coupling = ir.LocalCouplingSpec(
                        weights=np.ascontiguousarray(lc_csr.data, dtype=np.float32),
                        indices=np.ascontiguousarray(lc_csr.indices, dtype=np.int32),
                        indptr=np.ascontiguousarray(lc_csr.indptr, dtype=np.int32),
                    )

        # Optional hybrid stimuli -> StimTarget.CouplingSlot (1-based master grid)
        stims_in = list(getattr(sn, "stimuli", None) or ())
        if stims_in:
            from tvb.datatypes import patterns as tvb_patterns

            stim_specs: List[ir.StimSpec] = []
            for st in stims_in:
                pat = getattr(st, "stimulus", None)
                if pat is None or getattr(pat, "temporal", None) is None:
                    raise NotImplementedError(
                        f"Unsupported hybrid stimulus {st!r} for subnetwork {sn.name!r}."
                    )
                if getattr(pat, "_spatial_pattern", None) is None and hasattr(
                    pat, "configure_space"
                ):
                    if sn_rm is not None and isinstance(
                        pat, (tvb_patterns.StimuliRegion, tvb_patterns.StimuliSurface)
                    ):
                        pat.configure_space(region_mapping=sn_rm)
                    else:
                        pat.configure_space()
                sp_arr = np.asarray(pat.spatial_pattern, dtype=np.float64)
                if sp_arr.ndim == 1:
                    sp_arr = sp_arr[:, np.newaxis]
                if isinstance(pat, tvb_patterns.StimuliSurface) and sp_arr.shape[0] < n_nodes:
                    pat_surf = getattr(pat, "surface", None)
                    pat_n_verts = (
                        int(pat_surf.number_of_vertices)
                        if pat_surf is not None
                        else 0
                    )
                    if (sn_n_vertices > 0 and sp_arr.shape[0] == sn_n_vertices) or (
                        pat_n_verts > 0 and sp_arr.shape[0] == pat_n_verts
                    ):
                        padded_sp = np.zeros((n_nodes, sp_arr.shape[1]), dtype=np.float64)
                        padded_sp[: sp_arr.shape[0], :] = sp_arr
                        sp_arr = padded_sp
                node_idx_arr = (
                    np.asarray(node_idx, dtype=np.int32).ravel()
                    if node_idx is not None
                    else None
                )
                if sp_arr.shape[0] == n_nodes:
                    pass
                elif (
                    node_idx_arr is not None
                    and sp_arr.shape[0] > n_nodes
                    and node_idx_arr.size == n_nodes
                    and int(np.min(node_idx_arr)) >= 0
                    and int(np.max(node_idx_arr)) < sp_arr.shape[0]
                ):
                    sp_arr = sp_arr[node_idx_arr]
                else:
                    raise ValueError(
                        f"Stimulus spatial size {sp_arr.shape[0]} != n_nodes ({n_nodes}) "
                        f"for subnetwork {sn.name!r}; set matching node_indices to "
                        "slice a full-connectome stimulus."
                    )
                if getattr(st, "weights", None) is not None:
                    sp_arr = st.weights @ sp_arr
                spatial = np.ascontiguousarray(
                    sp_arr * float(getattr(st, "projection_scale", 1.0)),
                    dtype=np.float32,
                ).ravel()
                if spatial.size != n_nodes:
                    raise ValueError(
                        f"Stimulus spatial size {spatial.size} != n_nodes ({n_nodes}) "
                        f"for subnetwork {sn.name!r}."
                    )
                target_slots = np.asarray(st.target_cvar)
                if target_slots.ndim != 1 or target_slots.size == 0:
                    raise ValueError(
                        f"Stimulus for subnetwork {sn.name!r} must have a "
                        f"non-empty 1D target_cvar array; got shape {target_slots.shape}."
                    )
                if target_slots.dtype.kind not in "iu":
                    raise ValueError(
                        f"Stimulus for subnetwork {sn.name!r} has "
                        f"non-integer target_cvar {target_slots.tolist()}."
                    )
                target_indices = [int(i) for i in target_slots]
                if any(i < 0 or i >= int(model_info.n_cvar) for i in target_indices):
                    raise ValueError(
                        f"Stimulus for subnetwork {sn.name!r} has target "
                        f"slots {target_indices} outside [0, {int(model_info.n_cvar) - 1}]."
                    )
                temporal_eq_obj = getattr(pat, "temporal", None)
                if _is_stock_analytic_temporal_equation(temporal_eq_obj):
                    stim_specs.append(
                        ir.StimSpec(
                            target=ir.StimTarget.CouplingSlot,
                            target_indices=target_indices,
                            spatial_weights=spatial,
                            discrete_temporal=np.zeros(0, dtype=np.float32),
                            continuous_time=False,
                            use_analytic_temporal=True,
                            temporal_eq=_lower_equation(temporal_eq_obj),
                            stim_dt=dt0,
                            stim_t0=0.0,
                        )
                    )
                else:
                    if nstep is not None:
                        total_steps = int(nstep)
                    elif getattr(st, "time", None) is not None and len(st.time) > 0:
                        total_steps = max(0, len(st.time) - 1)
                    else:
                        raise ValueError(
                            "nstep must be provided to lower hybrid stimuli without preconfigured time."
                        )
                    t_grid = np.arange(0, total_steps + 1, dtype=np.float64) * dt0
                    temporal = np.ascontiguousarray(
                        pat.temporal.evaluate(t_grid), dtype=np.float32
                    ).ravel()
                    stim_specs.append(
                        ir.StimSpec(
                            ir.StimTarget.CouplingSlot,
                            target_indices,
                            spatial,
                            temporal,
                            False,
                        )
                    )
            sn_spec.stimuli = stim_specs

        subnet_specs.append(sn_spec)

    # ---- Projections (intra then inter) ----
    proj_entries = []
    for sn in subnets_in:
        for p in (sn.projections or ()):
            proj_entries.append((p, sn.name, sn.name, False))
    for p in (network_set.projections or ()):
        proj_entries.append((p, p.source.name, p.target.name, True))

    tgt_models = {sn.name: sn.model for sn in subnets_in}
    src_models = tgt_models

    proj_specs: List[ir.ProjectionSpec] = []
    for p, src_name, tgt_name, is_inter in proj_entries:
        weights_csr = p.weights.tocsr().copy().astype(np.float32)
        nz_mask = weights_csr.data != 0.0
        weights_csr.eliminate_zeros()
        idelays_raw = np.atleast_1d(p.idelays).astype(np.int32)
        if weights_csr.nnz == 0:
            idelays = np.zeros(0, dtype=np.int32)
        elif idelays_raw.size == nz_mask.size:
            idelays = np.ascontiguousarray(idelays_raw[nz_mask], dtype=np.int32)
        elif idelays_raw.size == weights_csr.nnz:
            idelays = np.ascontiguousarray(idelays_raw, dtype=np.int32)
        elif idelays_raw.size == 1:
            idelays = np.full(weights_csr.nnz, int(idelays_raw[0]), dtype=np.int32)
        else:
            raise ValueError(
                f"Projection idelays size {idelays_raw.size} does not match nnz {weights_csr.nnz}."
            )

        src_cvars_list = [int(v) for v in np.atleast_1d(p.source_cvar)]
        tgt_cvars_list = [int(v) for v in np.atleast_1d(p.target_cvar)]
        coupling_kind, coupling_params = _pack_hybrid_coupling(
            p.cfun, n_src_cvars=len(src_cvars_list)
        )

        is_collapsing = coupling_kind in (
            ir.CouplingKind.SigmoidalJansenRit,
            ir.CouplingKind.PreSigmoidalHybridDynamic,
            ir.CouplingKind.PreSigmoidalClassicDynamic,
        )
        tgt_model = tgt_models[tgt_name]
        tgt_model_cvar = np.asarray(tgt_model.cvar, dtype=np.int32).ravel()
        tsc = _target_scales_raw(p)

        channels: List[ir.ChannelSpec] = []
        if len(tgt_cvars_list) == 1:
            tgt = tgt_cvars_list[0]
            tgt_state_cvar = int(tgt_model_cvar[tgt]) if tgt < tgt_model_cvar.size else 0
            ts = float(tsc[0]) if (tsc is not None and tsc.size > 0) else 1.0
            if is_collapsing or len(src_cvars_list) == 1:
                channels.append(
                    ir.ChannelSpec(list(src_cvars_list), tgt, ts, tgt_state_cvar)
                )
            else:
                for sc in src_cvars_list:
                    channels.append(ir.ChannelSpec([sc], tgt, ts, tgt_state_cvar))
        else:
            for ch_i, tgt in enumerate(tgt_cvars_list):
                if is_collapsing or len(src_cvars_list) == 1:
                    srcs = list(src_cvars_list)
                else:
                    srcs = [src_cvars_list[ch_i]]
                if tsc is not None and ch_i < tsc.size:
                    ts = float(tsc[ch_i])
                elif tsc is not None and tsc.size == 1:
                    ts = float(tsc[0])
                else:
                    ts = 1.0
                tgt_state_cvar = (
                    int(tgt_model_cvar[tgt]) if tgt < tgt_model_cvar.size else 0
                )
                channels.append(ir.ChannelSpec(srcs, tgt, ts, tgt_state_cvar))

        pspec = ir.ProjectionSpec()
        if is_inter:
            pspec.name = str(getattr(p, "name", None) or f"{src_name}_to_{tgt_name}")
        else:
            pspec.name = str(getattr(p, "name", None) or f"{src_name}.intra")
        pspec.src_subnet = subnet_index[src_name]
        pspec.tgt_subnet = subnet_index[tgt_name]
        pspec.weights = np.ascontiguousarray(weights_csr.data, dtype=np.float32)
        pspec.indices = np.ascontiguousarray(weights_csr.indices, dtype=np.int32)
        pspec.indptr = np.ascontiguousarray(weights_csr.indptr, dtype=np.int32)
        pspec.idelays = idelays
        pspec.channels = channels
        pspec.coupling_kind = coupling_kind
        pspec.coupling_params = coupling_params
        pspec.scale = float(p.scale)

        if is_inter:
            mm = getattr(p, "mode_map", None)
            if mm is not None:
                pspec.mode_map = np.ascontiguousarray(mm, dtype=np.float32).ravel()
            else:
                nms = int(getattr(src_models[src_name], "number_of_modes", 1))
                nmt = int(getattr(tgt_model, "number_of_modes", 1))
                pspec.mode_map = np.ones(nms * nmt, dtype=np.float32)

        src_sn = subnets_in[subnet_index[src_name]]
        tgt_sn = subnets_in[subnet_index[tgt_name]]
        src_rm = getattr(src_sn, "surface_region_mapping", None)
        src_n_rois = int(getattr(src_sn, "n_rois", 0) or 0)
        tgt_rm = getattr(tgt_sn, "surface_region_mapping", None)
        tgt_n_rois = int(getattr(tgt_sn, "n_rois", 0) or 0)

        if not is_inter:
            if (
                src_rm is not None
                and src_n_rois > 0
                and weights_csr.shape == (src_n_rois, src_n_rois)
            ):
                pspec.src_history_space = ir.SpaceKind.RoiPooled
                pspec.tgt_state_space = ir.SpaceKind.RoiPooled
                pspec.csr_row_space = ir.SpaceKind.RoiPooled
                pspec.csr_col_space = ir.SpaceKind.RoiPooled
                pspec.broadcast_space = ir.SpaceKind.Node
        else:
            if (
                src_rm is not None
                and src_n_rois > 0
                and weights_csr.shape[1] == src_n_rois
                and src_n_rois != int(src_sn.nnodes)
            ):
                pspec.src_history_space = ir.SpaceKind.RoiPooled
                pspec.csr_col_space = ir.SpaceKind.RoiPooled
            if (
                tgt_rm is not None
                and tgt_n_rois > 0
                and weights_csr.shape[0] == tgt_n_rois
                and tgt_n_rois != int(tgt_sn.nnodes)
            ):
                pspec.tgt_state_space = ir.SpaceKind.RoiPooled
                pspec.csr_row_space = ir.SpaceKind.RoiPooled
                pspec.broadcast_space = ir.SpaceKind.Node

        proj_specs.append(pspec)

    net_spec = ir.NetworkSpec()
    net_spec.subnets = subnet_specs
    net_spec.projections = proj_specs
    net_spec.coupling_schedule = coupling_schedule
    net_spec.profile = profile

    # ---- MonitorSpecs ----
    from tvb.simulator import monitors as tvb_mon

    mode_red = (
        ir.ModeReduction.Preserve
        if profile == ir.ScientificProfile.ClassicCompat
        else ir.ModeReduction.Sum
    )
    is_hybrid_legacy = profile == ir.ScientificProfile.HybridLegacy
    mon_specs: List[ir.MonitorSpec] = []
    if monitors is None and subnet_monitors is None:
        for si in range(len(subnet_specs)):
            ms = ir.MonitorSpec()
            ms.kind = ir.MonitorKind.Raw
            ms.scope = ir.MonitorScope.Local
            ms.subnet_idx = si
            ms.sample_mode = ir.SampleMode.Point
            ms.mode_reduction = mode_red
            ms.hybrid_legacy_timestamps = is_hybrid_legacy
            mon_specs.append(ms)
    else:
        default_sn = subnets_in[0] if len(subnets_in) == 1 else None
        per_sn_types = (
            tvb_mon.Raw,
            tvb_mon.SubSample,
            tvb_mon.TemporalAverage,
            tvb_mon.Bold,
            tvb_mon.AfferentCoupling,
            tvb_mon.AfferentCouplingTemporalAverage,
        )
        for mon in (monitors or ()):
            if (
                split_per_subnet
                and len(subnets_in) > 1
                and not isinstance(mon, ir.MonitorSpec)
                and isinstance(mon, per_sn_types)
                and not isinstance(mon, tvb_mon.BoldRegionROI)
            ):
                for si, sn_obj in enumerate(subnets_in):
                    mon_specs.append(
                        _lower_monitor(
                            mon,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=mode_red,
                            dt_fallback=float(sn_obj.scheme.dt),
                            rng_mode=rng_mode,
                            subnet_hint=sn_obj,
                        )
                    )
            else:
                mon_specs.append(
                    _lower_monitor(
                        mon,
                        profile=profile,
                        scope=ir.MonitorScope.Global,
                        subnet_idx=0,
                        mode_reduction=mode_red,
                        dt_fallback=dt0,
                        rng_mode=rng_mode,
                        subnet_hint=default_sn,
                    )
                )
        if subnet_monitors is not None:
            for sname, mon_list in subnet_monitors.items():
                if sname not in subnet_index:
                    raise ValueError(
                        f"Unknown subnetwork {sname!r} in subnet_monitors; "
                        f"expected one of {list(subnet_index.keys())}."
                    )
                si = subnet_index[sname]
                sn_obj = subnets_in[si]
                sn_dt = float(sn_obj.scheme.dt)
                for mon in (mon_list or ()):
                    mon_specs.append(
                        _lower_monitor(
                            mon,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=mode_red,
                            dt_fallback=sn_dt,
                            rng_mode=rng_mode,
                            subnet_hint=sn_obj,
                        )
                    )

    return net_spec, mon_specs


def run_hybrid_slice(
    network_set,
    nstep: int,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    monitors: Optional[Sequence] = None,
    profile: Optional[Union[str, ir.ScientificProfile]] = ir.ScientificProfile.UnifiedV2,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    *,
    rng_mode: str = "numpy",
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    master_grid_zoh: bool = False,
    split_per_subnet: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Lower a hybrid ``NetworkSet`` to Layer 1-3 IR and execute for *nstep* master ticks."""
    from tvb.simulator import integrators as tvb_integ

    prof_enum = _resolve_hybrid_profile(profile)
    nstep_int = int(nstep)
    net_spec, mon_specs = lower_hybrid_network(
        network_set,
        monitors=monitors,
        profile=prof_enum,
        coupling_schedule=coupling_schedule,
        nstep=nstep_int,
        rng_mode=rng_mode,
        subnet_monitors=subnet_monitors,
        split_per_subnet=split_per_subnet,
    )
    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    runner = ir.IrRunner(compiled_net, mon_plan)

    x0_list: List[np.ndarray] = []
    for si, sn_spec in enumerate(net_spec.subnets):
        n_svar = int(compiled_net.subnets[si].n_svar)
        shape = (n_svar, int(sn_spec.n_nodes), int(sn_spec.n_modes))
        if initial_states is not None and si < len(initial_states) and initial_states[si] is not None:
            x0 = np.ascontiguousarray(initial_states[si], dtype=np.float32).reshape(shape)
        else:
            x0 = np.zeros(shape, dtype=np.float32)
        x0_list.append(x0)
        runner.set_initial_state(si, x0)

    try:
        outputs = runner.run(nstep_int)
    finally:
        if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
            for si, sn in enumerate(network_set.subnets):
                if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                    _sync_noise_from_runner(
                        getattr(sn.scheme, "noise", None),
                        runner,
                        si,
                        compiled_net.subnets[si],
                        sn.model,
                        sync_mt=(rng_mode == "numpy"),
                    )

    if master_grid_zoh and nstep_int > 0:
        dt0 = min(float(sn.scheme.dt) for sn in network_set.subnets)
        zoh_kinds = {
            ir.MonitorKind.Raw,
            ir.MonitorKind.TemporalAverage,
            ir.MonitorKind.SubSample,
            ir.MonitorKind.AfferentCoupling,
            ir.MonitorKind.AfferentCouplingTemporalAverage,
        }
        expanded_outs: List[Tuple[np.ndarray, np.ndarray]] = []
        for mspec, (t_arr, d_arr) in zip(mon_specs, outputs):
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            if mspec.scope == ir.MonitorScope.Local and mspec.kind in zoh_kinds:
                si = int(mspec.subnet_idx)
                K_j = max(1, int(round(float(net_spec.subnets[si].dt) / dt0)))
                if K_j > 1:
                    is_state_raw = mspec.kind == ir.MonitorKind.Raw
                    init_obs = (
                        _compute_init_voi_obs(
                            x0_list[si],
                            net_spec.subnets[si].voi_specs,
                            mspec.mode_reduction,
                            mspec.voi_indices,
                        )
                        if is_state_raw
                        else None
                    )
                    t_np, d_np = _zoh_expand_trace(
                        t_np,
                        d_np,
                        K=K_j,
                        nstep=nstep_int,
                        dt0=dt0,
                        profile=prof_enum,
                        time_axis=0,
                        init_obs=init_obs,
                        is_point_raw=(mspec.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling)),
                    )
            expanded_outs.append((t_np, d_np))
        return expanded_outs

    return outputs


# ---------------------------------------------------------------------------
# Layer 4 Sweep Adapter (Milestone M3b)
# ---------------------------------------------------------------------------


def classify_sweep_override(model, param_name: str) -> ir.SweepParamClass:
    """Classify a model parameter sweep override via Layer 0 ``ir.classify_sweep_param``.

    Accepts a TVB :class:`~tvb.simulator.models.base.Model` instance, a model
    subclass, or a model class name string.
    """
    if isinstance(model, str):
        model_name = model
    elif isinstance(model, type):
        model_name = model.__name__
    else:
        model_name = type(model).__name__
    if not isinstance(model, (str, type)) and ir.find_model_by_name(model_name) is None:
        svd = getattr(model, "state_variable_dfuns", None)
        if isinstance(svd, dict) and svd:
            custom_info = _lookup_model_info(model, allow_custom=True)
            return (
                ir.SweepParamClass.LanePatchable
                if str(param_name) in custom_info.parm_names
                else ir.SweepParamClass.Structural
            )
    return ir.classify_sweep_param(model_name, str(param_name))


def _clone_model(model):
    """Create an independent TVB ``Model`` clone safe for ``configure()``."""
    cls = type(model)
    kwargs = {}
    for attr in getattr(cls, "declarative_attrs", ()):
        if attr in ("gid", "title"):
            continue
        desc = getattr(cls, attr, None)
        if getattr(desc, "final", False):
            continue
        val = getattr(model, attr, None)
        if val is None:
            continue
        if isinstance(val, np.ndarray):
            kwargs[attr] = val.copy()
        elif isinstance(val, list):
            kwargs[attr] = list(val)
        elif isinstance(val, dict):
            kwargs[attr] = copy.deepcopy(val)
        else:
            kwargs[attr] = val
    clone = cls(**kwargs)
    for extra in ("number_of_modes", "nu", "nv"):
        if extra in vars(model):
            setattr(clone, extra, getattr(model, extra))
    return clone


def _set_model_param_scalar(model_clone, param_name: str, value: float) -> None:
    """Assign a scalar sweep value to *param_name* on a cloned TVB Model."""
    if ":" in param_name:
        base, idx_s = param_name.split(":", 1)
        idx = int(idx_s)
        cur = np.array(getattr(model_clone, base), dtype=np.float64, copy=True)
        if cur.ndim == 1:
            cur[idx] = float(value)
        else:
            cur[..., idx] = float(value)
        setattr(model_clone, base, cur)
        return

    cur = getattr(model_clone, param_name, None)
    if isinstance(cur, np.ndarray):
        if np.issubdtype(cur.dtype, np.bool_):
            arr = np.full(cur.shape, bool(value), dtype=cur.dtype)
        elif np.issubdtype(cur.dtype, np.integer):
            arr = np.full(cur.shape, int(round(float(value))), dtype=cur.dtype)
        else:
            arr = np.full(cur.shape, float(value), dtype=cur.dtype)
        setattr(model_clone, param_name, arr)
    else:
        setattr(model_clone, param_name, np.array([float(value)], dtype=np.float64))


def _parse_subnet_param_key(raw_param: str) -> Tuple[str, int]:
    """Parse optional ``param[node_idx]`` syntax, returning ``(param_name, node_idx)``."""
    if raw_param.endswith("]") and "[" in raw_param:
        base, idx_part = raw_param[:-1].rsplit("[", 1)
        if base and idx_part:
            try:
                return base, int(idx_part)
            except ValueError:
                pass
    return raw_param, -1


def _lower_feature_params(
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]],
) -> ir.FeatureParams:
    """Normalize ``feature_params`` (``ir.FeatureParams``, ``dict``, or ``None``)."""
    if feature_params is None:
        return ir.FeatureParams()
    if isinstance(feature_params, ir.FeatureParams):
        return feature_params
    if isinstance(feature_params, Mapping):
        lo_raw = feature_params.get("lo", None)
        hi_raw = feature_params.get("hi", None)
        has_band = bool(
            feature_params.get(
                "has_band",
                lo_raw is not None and hi_raw is not None,
            )
        )
        return ir.FeatureParams(
            fs=float(feature_params.get("fs", 1.0)),
            bins=int(feature_params.get("bins", 20)),
            order=int(feature_params.get("order", 4)),
            has_band=has_band,
            lo=0.0 if lo_raw is None else float(lo_raw),
            hi=0.0 if hi_raw is None else float(hi_raw),
        )
    raise TypeError(
        "feature_params must be ir.FeatureParams, dict, or None; "
        f"got {type(feature_params).__name__}."
    )


def lower_sweep_overrides(
    network_set,
    net_spec: ir.NetworkSpec,
    compiled_net: ir.CompiledNetwork,
    param_grid: Optional[Mapping[str, Sequence[float]]],
) -> List[ir.SweepOverrideSpec]:
    """Lower a named parameter-sweep grid into typed ``ir.SweepOverrideSpec`` entries.

    Supported key formats (matching :class:`CppHybridBackend` conventions):
      - ``"<subnet>.<param>"`` (or ``"<subnet>.<param>[<node_idx>]"``): subnet model
        parameter classified via ``ir.classify_sweep_param`` into ``LanePatchable``,
        ``DerivedRecompute`` (re-running ``model.configure()`` per sweep row to emit
        ``OverrideTarget.DerivedData`` and/or derived ``SubnetParam`` slots), or
        ``Structural`` (raising ``ValueError`` before execution).
      - ``"<proj>.<cfun_attr>"``: coupling function parameter (``OverrideTarget.CouplingParam``).
      - ``"<proj>.scale"``: projection output scale (``OverrideTarget.CouplingScale``).
      - ``"<subnet>.stim.<stim_idx>.scale"`` (or ``"<subnet>.stim.scale"``):
        per-lane stimulus scale (``OverrideTarget.StimScale``).
      - Legacy top-level coupling aliases (``"coupling_scale"``, ``"coupling_a"``,
        ``"coupling_b"``, ``"scale"``, ``"sigma"``, ``"midpoint"``).
    """
    if not param_grid:
        return []

    parsed_grid: List[Tuple[str, np.ndarray]] = []
    n_sweep: Optional[int] = None
    for key, raw_vals in param_grid.items():
        arr = np.ascontiguousarray(raw_vals, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(
                f"Sweep parameter {key!r} values must be 1D, got shape {arr.shape}."
            )
        if n_sweep is None:
            n_sweep = int(arr.shape[0])
        elif int(arr.shape[0]) != n_sweep:
            raise ValueError(
                f"All sweep parameters must have the same length: {key!r} has "
                f"length {arr.shape[0]}, expected {n_sweep}."
            )
        parsed_grid.append((str(key), arr))

    if n_sweep is None or n_sweep == 0:
        return []

    subnets_in = list(network_set.subnets)
    subnet_index = {str(sn.name): si for si, sn in enumerate(subnets_in)}

    # Collect projections in exact lower_hybrid_network order (intra then inter).
    proj_entries = []
    for sn in subnets_in:
        sn_projs = list(sn.projections or ())
        for p in sn_projs:
            proj_entries.append((p, str(sn.name), str(sn.name), False, len(sn_projs)))
    for p in (network_set.projections or ()):
        proj_entries.append((p, str(p.source.name), str(p.target.name), True, 0))

    if len(proj_entries) != len(net_spec.projections):
        raise ValueError(
            f"Projection count mismatch between NetworkSet ({len(proj_entries)}) "
            f"and NetworkSpec ({len(net_spec.projections)})."
        )

    proj_lookup = []
    for pi, (p, src_name, tgt_name, is_inter, n_sn_intra) in enumerate(proj_entries):
        pspec = net_spec.projections[pi]
        aliases = {str(pspec.name)}
        raw_name = getattr(p, "name", None)
        if is_inter:
            aliases.add(f"{src_name}_to_{tgt_name}")
            if raw_name:
                aliases.add(str(raw_name))
        else:
            rname = str(raw_name or "intra")
            aliases.add(f"{src_name}.{rname}")
            if rname == "intra" or n_sn_intra == 1:
                aliases.add(f"{src_name}.intra")
            if raw_name and str(raw_name) != "intra":
                aliases.add(str(raw_name))
        proj_lookup.append((pi, p, pspec, aliases, is_inter))

    proj_lookup_inter_first = [e for e in proj_lookup if e[4]] + [
        e for e in proj_lookup if not e[4]
    ]

    def _find_projection(proj_key: str):
        for entry in proj_lookup_inter_first:
            if proj_key in entry[3]:
                return entry
        suffix = "." + proj_key
        for entry in proj_lookup_inter_first:
            if any(a.endswith(suffix) for a in entry[3]):
                return entry
        return None

    overrides: List[ir.SweepOverrideSpec] = []
    subnet_lane_overrides: Dict[int, List[Tuple[str, np.ndarray, int]]] = {}
    subnet_derived_overrides: Dict[int, List[Tuple[str, np.ndarray]]] = {}

    for key, vals_f32 in parsed_grid:
        # 1. Stimulus scale: "<subnet>.stim.<idx>.scale" or "<subnet>.stim.scale"
        parts = key.split(".")
        if (
            len(parts) == 4
            and parts[0] in subnet_index
            and parts[1] == "stim"
            and parts[3] == "scale"
        ):
            si = subnet_index[parts[0]]
            try:
                stim_idx = int(parts[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid stimulus index in sweep key {key!r}."
                ) from exc
            n_stims = len(net_spec.subnets[si].stimuli)
            if stim_idx < 0 or stim_idx >= n_stims:
                raise ValueError(
                    f"Stimulus index {stim_idx} out of range for subnet {parts[0]!r} "
                    f"(has {n_stims} stimuli)."
                )
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.StimScale,
                    index=si,
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=stim_idx,
                    values=vals_f32,
                )
            )
            continue

        if (
            len(parts) == 3
            and parts[0] in subnet_index
            and parts[1] == "stim"
            and parts[2] == "scale"
        ):
            si = subnet_index[parts[0]]
            n_stims = len(net_spec.subnets[si].stimuli)
            if n_stims == 0:
                raise ValueError(
                    f"Subnet {parts[0]!r} has no stimuli for sweep key {key!r}."
                )
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.StimScale,
                    index=si,
                    param_idx=0,
                    node_idx=-1,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            continue

        # 2. Legacy top-level coupling aliases ("coupling_scale", "coupling_a", ...)
        if "." not in key and key in _NAMED_PARAM_ALIASES:
            alias_attr = _NAMED_PARAM_ALIASES[key]["attr"]
            matched = False
            for pi, p, pspec, _aliases, _is_inter in proj_lookup_inter_first:
                if p.cfun is None:
                    continue
                cfun_cls = type(p.cfun).__name__
                if (cfun_cls, alias_attr) in _IR_CFUN_ATTR_TO_IDX:
                    pidx = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, alias_attr)]
                    vals_use = vals_f32
                    if (
                        pspec.coupling_kind == ir.CouplingKind.SigmoidalJansenRitLegacy
                        and pidx == 0
                        and bool(np.asarray(getattr(p.cfun, "use_classic", 1)).ravel()[0])
                    ):
                        vals_use = np.ascontiguousarray(vals_f32 * vals_f32, dtype=np.float32)
                    overrides.append(
                        ir.SweepOverrideSpec(
                            target=ir.OverrideTarget.CouplingParam,
                            index=pi,
                            param_idx=pidx,
                            node_idx=-1,
                            stim_idx=0,
                            values=vals_use,
                        )
                    )
                    matched = True
                    break
            if matched:
                continue

        # 3. Projection overrides: "<proj>.scale" or "<proj>.<cfun_attr>"
        if "." in key:
            proj_key, attr = key.rsplit(".", 1)
            found_proj = _find_projection(proj_key)
            if found_proj is not None:
                pi, p, pspec, _aliases, _is_inter = found_proj
                if attr == "scale":
                    overrides.append(
                        ir.SweepOverrideSpec(
                            target=ir.OverrideTarget.CouplingScale,
                            index=pi,
                            param_idx=0,
                            node_idx=-1,
                            stim_idx=0,
                            values=vals_f32,
                        )
                    )
                    continue
                if p.cfun is not None:
                    cfun_cls = type(p.cfun).__name__
                    if (cfun_cls, attr) in _IR_CFUN_ATTR_TO_IDX:
                        pidx = _IR_CFUN_ATTR_TO_IDX[(cfun_cls, attr)]
                        vals_use = vals_f32
                        if (
                            pspec.coupling_kind == ir.CouplingKind.SigmoidalJansenRitLegacy
                            and pidx == 0
                            and bool(np.asarray(getattr(p.cfun, "use_classic", 1)).ravel()[0])
                        ):
                            vals_use = np.ascontiguousarray(
                                vals_f32 * vals_f32, dtype=np.float32
                            )
                        overrides.append(
                            ir.SweepOverrideSpec(
                                target=ir.OverrideTarget.CouplingParam,
                                index=pi,
                                param_idx=pidx,
                                node_idx=-1,
                                stim_idx=0,
                                values=vals_use,
                            )
                        )
                        continue
                if proj_key not in subnet_index:
                    cfun_desc = type(p.cfun).__name__ if p.cfun is not None else "None"
                    raise ValueError(
                        f"Unknown coupling parameter {attr!r} for projection "
                        f"{proj_key!r} (coupling={cfun_desc})."
                    )

        # 4. Subnet model parameter: "<subnet>.<param>" or "<subnet>.<param>[<node>]"
        if "." in key:
            sname, raw_param = key.split(".", 1)
            if sname in subnet_index:
                si = subnet_index[sname]
                param, node_idx = _parse_subnet_param_key(raw_param)
                n_nodes = int(compiled_net.subnets[si].n_nodes)
                if node_idx != -1 and (node_idx < 0 or node_idx >= n_nodes):
                    raise ValueError(
                        f"Node index {node_idx} out of range for subnet {sname!r} "
                        f"(n_nodes={n_nodes}) in sweep key {key!r}."
                    )
                model = subnets_in[si].model
                model_name = type(model).__name__
                if ir.find_model_by_name(model_name) is not None:
                    pclass = ir.classify_sweep_param(model_name, param)
                else:
                    custom_info = _lookup_model_info(model, allow_custom=True)
                    pclass = (
                        ir.SweepParamClass.LanePatchable
                        if param in custom_info.parm_names
                        else ir.SweepParamClass.Structural
                    )
                if pclass == ir.SweepParamClass.Structural:
                    raise ValueError(
                        f"Cannot sweep structural parameter {model_name}.{param!r} "
                        f"on subnet {sname!r}; structural parameters require "
                        "recompiling the network."
                    )
                if pclass == ir.SweepParamClass.DerivedRecompute:
                    if node_idx != -1:
                        raise ValueError(
                            f"Per-node sweep override is not supported for "
                            f"DerivedRecompute parameter {model_name}.{param!r}."
                        )
                    subnet_derived_overrides.setdefault(si, []).append((param, vals_f32))
                else:
                    subnet_lane_overrides.setdefault(si, []).append(
                        (param, vals_f32, node_idx)
                    )
                continue

        raise ValueError(
            f"Cannot resolve sweep parameter {key!r}. Expected '<subnet>.<param>', "
            f"'<proj>.<cfun_attr>', '<proj>.scale', or '<subnet>.stim.<idx>.scale'. "
            f"Subnets: {list(subnet_index.keys())}; "
            f"Projections: {[sorted(entry[3])[0] for entry in proj_lookup]}."
        )

    # Emit subnet overrides (LanePatchable + DerivedRecompute).
    affected_subnets = sorted(
        set(subnet_lane_overrides.keys()) | set(subnet_derived_overrides.keys())
    )
    for si in affected_subnets:
        sn = subnets_in[si]
        model = sn.model
        model_name = type(model).__name__
        model_info = _lookup_model_info(model, allow_custom=True)
        parm_names = [str(p) for p in model_info.parm_names]
        parm_to_idx = {p: idx for idx, p in enumerate(parm_names)}
        emitted_param_keys = set()

        lane_list = subnet_lane_overrides.get(si, [])
        derived_list = subnet_derived_overrides.get(si, [])

        for param, vals_f32, node_idx in lane_list:
            if param not in parm_to_idx:
                raise ValueError(
                    f"Parameter {param!r} is not in compiled parameter table "
                    f"for {model_name} (available: {parm_names})."
                )
            pidx = parm_to_idx[param]
            overrides.append(
                ir.SweepOverrideSpec(
                    target=ir.OverrideTarget.SubnetParam,
                    index=si,
                    param_idx=pidx,
                    node_idx=node_idx,
                    stim_idx=0,
                    values=vals_f32,
                )
            )
            emitted_param_keys.add((pidx, node_idx))

        if derived_list:
            # Also patch any DerivedRecompute parameter that appears directly in
            # parm_names (e.g., r and s in ReducedSetHindmarshRose, mu/sigma/a in
            # ReducedSetFitzHughNagumo).
            for param, vals_f32 in derived_list:
                if param in parm_to_idx:
                    pidx = parm_to_idx[param]
                    if (pidx, -1) not in emitted_param_keys:
                        overrides.append(
                            ir.SweepOverrideSpec(
                                target=ir.OverrideTarget.SubnetParam,
                                index=si,
                                param_idx=pidx,
                                node_idx=-1,
                                stim_idx=0,
                                values=vals_f32,
                            )
                        )
                        emitted_param_keys.add((pidx, -1))

            derived_size = _expected_derived_size(
                model_info, int(getattr(model, "number_of_modes", 1))
            )
            derived_rows = (
                np.empty((n_sweep, derived_size), dtype=np.float32)
                if derived_size > 0
                else None
            )

            # Determine scalar derived parameter slots to extract per row
            # (EpileptorCodim3 E0..F2, EpileptorCodim3SlowMod G0..M2, or any
            # scalar parameter slot that changes after configure()).
            explicit_slots = [
                p for p in _MODEL_DERIVED_PARAM_SLOTS.get(model_name, ())
                if p in parm_to_idx and (parm_to_idx[p], -1) not in emitted_param_keys
            ]
            # Track candidate scalar slots so any derived slot is captured cleanly.
            candidate_slots = list(explicit_slots)
            if not candidate_slots and derived_size == 0:
                for p in parm_names:
                    if ":" in p or (parm_to_idx[p], -1) in emitted_param_keys:
                        continue
                    raw_attr = getattr(model, p, None)
                    if raw_attr is not None and np.asarray(raw_attr).size == 1:
                        candidate_slots.append(p)

            slot_values = {
                p: np.empty(n_sweep, dtype=np.float32) for p in candidate_slots
            }
            base_slot_vals = {}
            if not explicit_slots and candidate_slots:
                for p in candidate_slots:
                    base_slot_vals[p] = float(np.asarray(getattr(model, p)).ravel()[0])

            for row_i in range(n_sweep):
                m_clone = _clone_model(model)
                for param, vals_f32, node_idx in lane_list:
                    if node_idx == -1:
                        _set_model_param_scalar(m_clone, param, float(vals_f32[row_i]))
                for param, vals_f32 in derived_list:
                    _set_model_param_scalar(m_clone, param, float(vals_f32[row_i]))
                m_clone.configure()

                if derived_rows is not None:
                    packed = np.ascontiguousarray(
                        dfungen.pack_derived_data(m_clone), dtype=np.float32
                    ).ravel()
                    if packed.size != derived_size:
                        raise ValueError(
                            f"Recomputed derived_data size ({packed.size}) != "
                            f"expected derived_size ({derived_size}) for {model_name}."
                        )
                    derived_rows[row_i, :] = packed

                for p in candidate_slots:
                    slot_values[p][row_i] = float(
                        np.asarray(getattr(m_clone, p)).ravel()[0]
                    )

            if derived_rows is not None:
                overrides.append(
                    ir.SweepOverrideSpec(
                        target=ir.OverrideTarget.DerivedData,
                        index=si,
                        param_idx=0,
                        node_idx=-1,
                        stim_idx=0,
                        values=np.ascontiguousarray(derived_rows, dtype=np.float32).ravel(),
                    )
                )

            for p in candidate_slots:
                vals_arr = slot_values[p]
                if not explicit_slots:
                    if np.all(vals_arr == np.float32(base_slot_vals[p])):
                        continue
                pidx = parm_to_idx[p]
                if (pidx, -1) not in emitted_param_keys:
                    overrides.append(
                        ir.SweepOverrideSpec(
                            target=ir.OverrideTarget.SubnetParam,
                            index=si,
                            param_idx=pidx,
                            node_idx=-1,
                            stim_idx=0,
                            values=np.ascontiguousarray(vals_arr, dtype=np.float32),
                        )
                    )
                    emitted_param_keys.add((pidx, -1))

    return overrides


def run_ir_sweep(
    network_set,
    nstep: int,
    param_grid: Optional[Mapping[str, Sequence[float]]],
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    width: int = 8,
    n_threads: int = 0,
    n_workers: Optional[int] = None,
    retain_traces: bool = True,
    features: Optional[Sequence[str]] = None,
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]] = None,
    feature_monitor_idx: int = 0,
    feature_monitor_indices: Optional[Sequence[int]] = None,
    shared_noise: bool = False,
    seed: int = 42,
    row_seeds: Optional[Sequence[int]] = None,
    rng_mode: str = "philox",
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    profile: Optional[Union[str, ir.ScientificProfile]] = ir.ScientificProfile.UnifiedV2,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
) -> ir.SweepResult:
    """Lower a hybrid ``NetworkSet`` and execute a SIMD multi-threaded IR parameter sweep."""
    prof_enum = _resolve_hybrid_profile(profile)
    nstep_int = int(nstep)
    if nstep_int < 0:
        raise ValueError(f"nstep must be >= 0, got {nstep_int}")

    eff_threads = int(n_threads)
    if n_workers is not None:
        nw_int = int(n_workers)
        if eff_threads != 0 and eff_threads != nw_int:
            raise ValueError(
                f"Conflicting n_threads={eff_threads} and n_workers={nw_int}; specify only one."
            )
        eff_threads = nw_int

    if param_grid:
        first_vals = np.asarray(next(iter(param_grid.values())))
        if first_vals.ndim != 1:
            raise ValueError(
                f"Sweep parameter arrays must be 1D, got shape {first_vals.shape}."
            )
        n_sweep = int(first_vals.shape[0])
    else:
        n_sweep = 1

    net_spec, mon_specs = lower_hybrid_network(
        network_set,
        monitors=monitors,
        subnet_monitors=subnet_monitors,
        profile=prof_enum,
        coupling_schedule=coupling_schedule,
        nstep=nstep_int,
        rng_mode=rng_mode,
    )
    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    overrides = lower_sweep_overrides(network_set, net_spec, compiled_net, param_grid)

    cfg = ir.SweepConfig()
    cfg.n_sweep = int(n_sweep)
    cfg.width = int(width)
    cfg.n_threads = eff_threads
    cfg.n_steps = nstep_int
    cfg.retain_traces = bool(retain_traces)
    cfg.shared_noise = bool(shared_noise)
    cfg.seed = int(seed)
    if row_seeds is not None:
        cfg.row_seeds = [int(s) & 0xFFFFFFFFFFFFFFFF for s in row_seeds]
    cfg.feature_names = [str(f) for f in features] if features is not None else []
    cfg.feature_params = _lower_feature_params(feature_params)
    if feature_monitor_indices is not None:
        fmi_list = [int(i) for i in feature_monitor_indices]
        cfg.feature_monitor_indices = fmi_list
        cfg.feature_monitor_idx = fmi_list[0] if fmi_list else int(feature_monitor_idx)
    else:
        cfg.feature_monitor_idx = int(feature_monitor_idx)
    cfg.overrides = overrides
    cfg.worker_scratch_budget_bytes = int(worker_scratch_budget_bytes)

    if initial_states is not None:
        init_list: List[np.ndarray] = []
        for si, sn_spec in enumerate(net_spec.subnets):
            n_svar = int(compiled_net.subnets[si].n_svar)
            shape = (n_svar, int(sn_spec.n_nodes), int(sn_spec.n_modes))
            if si < len(initial_states) and initial_states[si] is not None:
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape == (n_sweep,) + shape:
                    x0 = arr
                else:
                    x0 = arr.reshape(shape)
            else:
                x0 = np.zeros(shape, dtype=np.float32)
            init_list.append(x0)
        cfg.initial_states = init_list

    runner = ir.SweepRunner(compiled_net, mon_plan, cfg)
    return runner.run()


def _recompute_banded_welch_from_trace(
    trace_5d: np.ndarray,
    welch_names: Sequence[str],
    fs: float,
    fp: ir.FeatureParams,
) -> Dict[str, np.ndarray]:
    """Recompute Welch spectral features from a retained 5D trace with per-subnet *fs*."""
    from tvb.simulator.backend.cpp_hybrid import features as _feat_mod

    arr = np.asarray(trace_5d, dtype=np.float64)
    n_sweep, n_emit, n_voi, n_space, n_modes = arr.shape
    # compute_features expects time on axis 0: (n_emit, n_sweep, n_voi, n_space, n_modes)
    ts_t = np.moveaxis(arr, 1, 0)
    kw: Dict[str, object] = {"fs": float(fs), "order": int(fp.order), "bins": int(fp.bins)}
    if fp.has_band:
        kw["lo"] = float(fp.lo)
        kw["hi"] = float(fp.hi)
    res_pairs = _feat_mod.compute_features(ts_t, list(welch_names), **kw)
    out: Dict[str, np.ndarray] = {}
    for fn, val in res_pairs:
        v_arr = np.asarray(val, dtype=np.float64)
        if fn == "psd_raw":
            # compute_features returns (1 + n_sweep, n_voi, n_space, n_modes, n_freq) with row 0 = freqs
            if v_arr.ndim >= 2 and v_arr.shape[0] == n_sweep + 1:
                v_arr = v_arr[1:]
            out[fn] = v_arr
        elif fn in ("spectrum_stats", "spectrum_moments"):
            # compute_features returns (n_comp, n_sweep, n_voi, n_space, n_modes)
            out[fn] = np.moveaxis(v_arr, 0, 1)
        else:
            # (n_sweep, n_voi, n_space, n_modes)
            out[fn] = v_arr
    return out


def run_ir_sweep_result(
    network_set,
    nstep: int,
    param_grid: Optional[Mapping[str, Sequence[float]]],
    *,
    monitors: Optional[Sequence] = None,
    subnet_monitors: Optional[Mapping[str, Sequence]] = None,
    monitor: Optional[str] = None,
    monitor_period: Optional[Union[int, float]] = None,
    bold_period: Optional[float] = None,
    initial_states: Optional[Sequence[Optional[np.ndarray]]] = None,
    width: int = 8,
    n_threads: int = 0,
    n_workers: Optional[int] = None,
    retain_traces: bool = True,
    features: Optional[Sequence[str]] = None,
    feature_params: Optional[Union[ir.FeatureParams, Mapping[str, object]]] = None,
    feature_monitor_idx: int = 0,
    feature_monitor_indices: Optional[Sequence[int]] = None,
    shared_noise: bool = False,
    seed: int = 42,
    row_seeds: Optional[Sequence[int]] = None,
    rng_mode: str = "philox",
    worker_scratch_budget_bytes: int = 256 * 1024 * 1024,
    profile: Optional[Union[str, ir.ScientificProfile]] = None,
    coupling_schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    node_indices: Optional[Mapping[str, Sequence[int]]] = None,
    merge: Optional[bool] = None,
    progress=None,
    want_ctavg: bool = False,
    master_grid_zoh: bool = False,
):
    """Run ``run_ir_sweep`` and package outputs into a unified ``hybrid_common.SweepResult``.

    Enforces Multi-dt Rule 12: merging per-subnet traces into ``merged_tavg``
    requires equal ``dt`` and equal VOI/mode shapes across subnetworks. When
    subnetworks have unequal ``dt``, ``merged_tavg`` stays ``None`` if
    ``merge`` is ``None``/``False``, and raises :class:`ValueError` if
    ``merge=True`` is explicitly requested.
    """
    import time as _time_mod
    from tvb.simulator import monitors as tvb_mon
    from tvb.simulator.backend.hybrid_common import SweepResult as UnifiedSweepResult

    prof_enum = _resolve_hybrid_profile(profile)
    subnets_in = list(network_set.subnets)
    if not subnets_in:
        raise ValueError("NetworkSet must contain at least one subnetwork.")
    subnet_index = {sn.name: i for i, sn in enumerate(subnets_in)}
    dt0 = min(float(sn.scheme.dt) for sn in subnets_in)

    eff_threads = int(n_threads)
    if n_workers is not None:
        nw_int = int(n_workers)
        if eff_threads != 0 and eff_threads != nw_int:
            raise ValueError(
                f"Conflicting n_threads={eff_threads} and n_workers={nw_int}; specify only one."
            )
        eff_threads = nw_int

    eff_monitors = monitors
    eff_subnet_monitors = (
        {str(k): list(v or ()) for k, v in subnet_monitors.items()}
        if subnet_monitors is not None
        else None
    )
    eff_retain_traces = bool(retain_traces)
    auto_per_subnet_monitors = False

    if monitor is not None and eff_monitors is None and eff_subnet_monitors is None:
        mon_mode = str(monitor).lower()
        if mon_mode == "raw":
            auto_per_subnet_monitors = True
        elif mon_mode == "tavg":
            mp = 1 if monitor_period is None else int(monitor_period)
            if mp <= 1:
                auto_per_subnet_monitors = True
            else:
                eff_subnet_monitors = {
                    sn.name: [tvb_mon.TemporalAverage(period=float(mp) * float(sn.scheme.dt))]
                    for sn in subnets_in
                }
                auto_per_subnet_monitors = True
        elif mon_mode == "subsample":
            mp = max(1, 1 if monitor_period is None else int(monitor_period))
            eff_subnet_monitors = {
                sn.name: [tvb_mon.SubSample(period=float(mp) * float(sn.scheme.dt))]
                for sn in subnets_in
            }
            auto_per_subnet_monitors = True
        elif mon_mode == "bold":
            bp = float(bold_period) if bold_period is not None else 2000.0
            eff_subnet_monitors = {
                sn.name: [tvb_mon.Bold(period=bp)] for sn in subnets_in
            }
            auto_per_subnet_monitors = True
        elif mon_mode in ("features", "none"):
            eff_retain_traces = False
            auto_per_subnet_monitors = True
        else:
            raise ValueError(
                f"Unsupported monitor={monitor!r}; expected one of "
                "'tavg', 'raw', 'subsample', 'bold', 'features', or 'none'."
            )

    same_dt = len({float(sn.scheme.dt) for sn in subnets_in}) <= 1
    if merge is True and len(subnets_in) > 1 and not same_dt:
        raise ValueError(
            "Cannot merge subnetworks with unequal dt into a single SweepResult "
            "trace (multi-dt Rule 12)."
        )

    # Optional afferent coupling monitors (matching v1 SweepResult.ctavg).
    auto_ctavg_mon_ids: set = set()
    if want_ctavg and eff_retain_traces:
        if eff_monitors is None and eff_subnet_monitors is None:
            eff_subnet_monitors = {sn.name: [tvb_mon.Raw()] for sn in subnets_in}
        elif eff_subnet_monitors is None:
            eff_subnet_monitors = {}
        else:
            eff_subnet_monitors = {
                k: list(v) if v is not None else []
                for k, v in eff_subnet_monitors.items()
            }

        # On multi-dt networks, v1 accumulates afferent coupling on every master
        # tick dt0 (even on slow-subnet off-ticks, e.g. for master-grid stimuli).
        # Use a single Global afferent monitor (cadence_K == 1) whenever global
        # gather layout is valid, then slice back per subnet.
        can_global_ctavg = False
        if not same_dt and len(subnets_in) > 1:
            same_cvar_cnt = (
                len({len(np.atleast_1d(sn.model.cvar)) for sn in subnets_in}) == 1
            )
            if same_cvar_cnt:
                n_idx_raw = [getattr(sn, "node_indices", None) for sn in subnets_in]
                if all(idx is None for idx in n_idx_raw):
                    can_global_ctavg = True
                elif all(idx is not None for idx in n_idx_raw):
                    total_n = sum(int(sn.nnodes) for sn in subnets_in)
                    flat_idx = np.concatenate(
                        [np.asarray(idx, dtype=np.int64).ravel() for idx in n_idx_raw]
                    )
                    if (
                        flat_idx.size == total_n
                        and np.array_equal(np.sort(flat_idx), np.arange(total_n))
                    ):
                        can_global_ctavg = True

        if can_global_ctavg:
            fast_ta_period = None
            for sn in subnets_in:
                if abs(float(sn.scheme.dt) - dt0) <= 1e-12 * max(1.0, dt0):
                    for existing_m in eff_subnet_monitors.get(sn.name, ()):
                        if isinstance(existing_m, tvb_mon.TemporalAverage) and not isinstance(
                            existing_m, tvb_mon.AfferentCouplingTemporalAverage
                        ):
                            fast_ta_period = float(existing_m.period)
                            break
                    break
            if fast_ta_period is not None and fast_ta_period > dt0 * (1.0 + 1e-6):
                c_mon = tvb_mon.AfferentCouplingTemporalAverage(period=fast_ta_period)
            else:
                c_mon = tvb_mon.AfferentCoupling()
            auto_ctavg_mon_ids.add(id(c_mon))
            eff_monitors = list(eff_monitors or ()) + [c_mon]
        else:
            for sn in subnets_in:
                sn_list = eff_subnet_monitors.setdefault(sn.name, [])
                ta_period = None
                for existing_m in sn_list:
                    if isinstance(existing_m, tvb_mon.TemporalAverage) and not isinstance(
                        existing_m, tvb_mon.AfferentCouplingTemporalAverage
                    ):
                        ta_period = float(existing_m.period)
                        break
                if ta_period is not None and ta_period > float(sn.scheme.dt) * (1.0 + 1e-6):
                    c_mon = tvb_mon.AfferentCouplingTemporalAverage(period=ta_period)
                else:
                    c_mon = tvb_mon.AfferentCoupling()
                auto_ctavg_mon_ids.add(id(c_mon))
                sn_list.append(c_mon)

    # Under HybridLegacy, sweep monitors use legacy float32(dt) midpoint timestamps
    # and flush partial tail chunks on TemporalAverage / AfferentCouplingTemporalAverage
    # so (nstep + chunk_size - 1) // chunk_size chunks emit cleanly matching v1.
    if prof_enum == ir.ScientificProfile.HybridLegacy:
        _legacy_sweep_mon_types = (
            tvb_mon.Raw,
            tvb_mon.SubSample,
            tvb_mon.TemporalAverage,
            tvb_mon.AfferentCoupling,
            tvb_mon.AfferentCouplingTemporalAverage,
        )
        _tail_flush_kinds = (
            ir.MonitorKind.TemporalAverage,
            ir.MonitorKind.AfferentCouplingTemporalAverage,
        )

        def _lower_hybrid_legacy_sweep_mon(mon_obj, *, scope, si_idx, dt_fb, sn_hint):
            if isinstance(mon_obj, ir.MonitorSpec) or not isinstance(
                mon_obj, _legacy_sweep_mon_types
            ):
                return mon_obj
            was_ac = id(mon_obj) in auto_ctavg_mon_ids
            spec = _lower_monitor(
                mon_obj,
                profile=prof_enum,
                scope=scope,
                subnet_idx=si_idx,
                mode_reduction=ir.ModeReduction.Sum,
                dt_fallback=dt_fb,
                rng_mode=rng_mode,
                subnet_hint=sn_hint,
            )
            spec.hybrid_legacy_timestamps = True
            if spec.kind in _tail_flush_kinds:
                spec.flush_partial_tail = True
            if was_ac:
                auto_ctavg_mon_ids.add(id(spec))
            return spec

        if eff_monitors is not None:
            default_sn_hint = subnets_in[0] if len(subnets_in) == 1 else None
            eff_monitors = [
                _lower_hybrid_legacy_sweep_mon(
                    m,
                    scope=ir.MonitorScope.Global,
                    si_idx=0,
                    dt_fb=dt0,
                    sn_hint=default_sn_hint,
                )
                for m in eff_monitors
            ]
        if eff_subnet_monitors is not None:
            eff_subnet_monitors = {
                sname: [
                    _lower_hybrid_legacy_sweep_mon(
                        m,
                        scope=ir.MonitorScope.Local,
                        si_idx=subnet_index[sname],
                        dt_fb=float(subnets_in[subnet_index[sname]].scheme.dt),
                        sn_hint=subnets_in[subnet_index[sname]],
                    )
                    for m in (mlist or ())
                ]
                for sname, mlist in eff_subnet_monitors.items()
            }

    # Build tagged monitor inventory in exact lower_hybrid_network order BEFORE execution
    # so we can select feature_monitor_indices for ALL subnets and compute per-subnet dt_samp.
    # Each entry is (mon_obj, is_local, subnet_idx, is_auto_ctavg).
    tagged_mons: List[Tuple[object, bool, int, bool]] = []
    is_default_auto_raw = eff_monitors is None and eff_subnet_monitors is None
    if is_default_auto_raw:
        for si in range(len(subnets_in)):
            tagged_mons.append((None, True, si, False))
    else:
        for mon in (eff_monitors or ()):
            is_ac = id(mon) in auto_ctavg_mon_ids
            if isinstance(mon, ir.MonitorSpec):
                tagged_mons.append(
                    (mon, mon.scope == ir.MonitorScope.Local, int(mon.subnet_idx), is_ac)
                )
            else:
                tagged_mons.append((mon, False, 0, is_ac))
        if eff_subnet_monitors is not None:
            for sname, mon_list in eff_subnet_monitors.items():
                si = subnet_index[sname]
                for mon in (mon_list or ()):
                    is_ac = id(mon) in auto_ctavg_mon_ids
                    if isinstance(mon, ir.MonitorSpec):
                        tagged_mons.append(
                            (mon, mon.scope == ir.MonitorScope.Local, int(mon.subnet_idx), is_ac)
                        )
                    else:
                        tagged_mons.append((mon, True, si, is_ac))

    def _is_bw_mon(mon_obj) -> bool:
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind == ir.MonitorKind.BalloonWindkessel
        return isinstance(mon_obj, tvb_mon.BalloonWindkessel)

    def _is_bold_mon(mon_obj) -> bool:
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (ir.MonitorKind.Bold, ir.MonitorKind.BoldRegionROI)
        return isinstance(mon_obj, tvb_mon.Bold)

    def _is_raw_mon(mon_obj) -> bool:
        if mon_obj is None:
            return True
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.SubSample)
        return isinstance(mon_obj, (tvb_mon.Raw, tvb_mon.SubSample)) and not isinstance(
            mon_obj, tvb_mon.AfferentCoupling
        )

    def _is_zoh_mon(mon_obj) -> bool:
        if mon_obj is None:
            return True
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (
                ir.MonitorKind.Raw,
                ir.MonitorKind.TemporalAverage,
                ir.MonitorKind.SubSample,
                ir.MonitorKind.AfferentCoupling,
                ir.MonitorKind.AfferentCouplingTemporalAverage,
            )
        return isinstance(
            mon_obj,
            (
                tvb_mon.Raw,
                tvb_mon.TemporalAverage,
                tvb_mon.SubSample,
                tvb_mon.AfferentCoupling,
                tvb_mon.AfferentCouplingTemporalAverage,
            ),
        )

    def _is_point_raw_mon(mon_obj) -> bool:
        if mon_obj is None:
            return True
        if isinstance(mon_obj, ir.MonitorSpec):
            return mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling)
        return (
            isinstance(mon_obj, tvb_mon.Raw)
            and not isinstance(mon_obj, tvb_mon.AfferentCouplingTemporalAverage)
        )

    def _mon_dt_samp(mon_obj, is_local: bool, si: int) -> float:
        base_dt = float(subnets_in[si].scheme.dt) if is_local else dt0
        if mon_obj is None:
            return base_dt
        if isinstance(mon_obj, ir.MonitorSpec):
            if mon_obj.kind in (ir.MonitorKind.Raw, ir.MonitorKind.AfferentCoupling):
                return base_dt
            p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
            if p_val > 0.0 and base_dt > 0.0:
                istep = max(1, int(round(p_val / base_dt)))
                return float(istep) * base_dt
            return base_dt
        if isinstance(mon_obj, tvb_mon.Raw) and not isinstance(
            mon_obj, tvb_mon.AfferentCouplingTemporalAverage
        ):
            return base_dt
        p_val = float(getattr(mon_obj, "period", 0.0) or 0.0)
        if p_val > 0.0 and base_dt > 0.0:
            istep = max(1, int(round(p_val / base_dt)))
            return float(istep) * base_dt
        return base_dt

    # Select feature_monitor_indices covering ALL subnets when not explicitly specified.
    eff_feature_monitor_indices: Optional[List[int]] = None
    if feature_monitor_indices is not None:
        eff_feature_monitor_indices = [int(i) for i in feature_monitor_indices]
    elif features is not None and len(features) > 0 and int(feature_monitor_idx) == 0:
        if is_default_auto_raw:
            eff_feature_monitor_indices = list(range(len(subnets_in)))
        else:
            primary_by_sn: Dict[int, int] = {}
            fallback_bold_by_sn: Dict[int, int] = {}
            for mi, (mon_obj, is_local, si, is_ac) in enumerate(tagged_mons):
                if not is_local or is_ac or _is_bw_mon(mon_obj):
                    continue
                if _is_bold_mon(mon_obj):
                    fallback_bold_by_sn.setdefault(si, mi)
                else:
                    primary_by_sn.setdefault(si, mi)
            per_sn_fmis: List[int] = []
            for si in range(len(subnets_in)):
                if si in primary_by_sn:
                    per_sn_fmis.append(primary_by_sn[si])
                elif si in fallback_bold_by_sn:
                    per_sn_fmis.append(fallback_bold_by_sn[si])
            if per_sn_fmis:
                eff_feature_monitor_indices = per_sn_fmis

    # Compute per-monitor dt_samp so Welch / auc_trapz use each subnet's own sn.dt.
    used_fmis_planned = (
        eff_feature_monitor_indices
        if eff_feature_monitor_indices is not None
        else ([int(feature_monitor_idx)] if (features is not None and len(features) > 0) else [])
    )
    mon_dt_samps: Dict[int, float] = {}
    for fmi in used_fmis_planned:
        if 0 <= fmi < len(tagged_mons):
            mon_obj, is_local_f, si_f, _ = tagged_mons[fmi]
            mon_dt_samps[fmi] = _mon_dt_samp(mon_obj, is_local_f, si_f)

    eff_fp = _lower_feature_params(feature_params)
    min_dt_samp = min(mon_dt_samps.values()) if mon_dt_samps else dt0
    explicit_fs_given = (
        isinstance(feature_params, ir.FeatureParams)
        or (isinstance(feature_params, Mapping) and "fs" in feature_params)
    )
    if not explicit_fs_given and min_dt_samp > 0.0:
        eff_fp.fs = 1.0 / float(min_dt_samp)

    t0 = _time_mod.perf_counter()
    ir_res = run_ir_sweep(
        network_set,
        nstep,
        param_grid,
        monitors=eff_monitors,
        subnet_monitors=eff_subnet_monitors,
        initial_states=initial_states,
        width=width,
        n_threads=eff_threads,
        retain_traces=eff_retain_traces,
        features=features,
        feature_params=eff_fp,
        feature_monitor_idx=feature_monitor_idx,
        feature_monitor_indices=eff_feature_monitor_indices,
        shared_noise=shared_noise,
        seed=seed,
        row_seeds=row_seeds,
        rng_mode=rng_mode,
        worker_scratch_budget_bytes=worker_scratch_budget_bytes,
        profile=prof_enum,
        coupling_schedule=coupling_schedule,
    )
    elapsed = _time_mod.perf_counter() - t0

    if progress is not None and progress is not False:
        n_done = int(getattr(ir_res, "n_completed", ir_res.n_sweep))
        n_tot = int(ir_res.n_sweep)
        if callable(progress):
            try:
                progress(n_done, n_tot)
            except TypeError:
                progress(n_done)
        elif progress is True:
            try:
                import tqdm.auto

                with tqdm.auto.tqdm(
                    total=n_tot,
                    desc=f"cpp-ir(width={int(width)})",
                    unit="row",
                ) as pbar:
                    pbar.update(n_done)
            except Exception:
                pass

    if param_grid:
        param_keys = [str(k) for k in param_grid.keys()]
        cols = [np.asarray(v, dtype=np.float32).ravel() for v in param_grid.values()]
        sweep_values = (
            np.column_stack(cols).astype(np.float32)
            if len(cols) > 1
            else cols[0].reshape(-1, 1)
        )
    else:
        param_keys = None
        sweep_values = np.zeros((int(ir_res.n_sweep), 0), dtype=np.float32)

    tavg: Dict[str, np.ndarray] = {}
    ctavg: Dict[str, np.ndarray] = {}
    raw_out: Optional[Dict[str, np.ndarray]] = None
    bold_out: Optional[Dict[str, np.ndarray]] = None
    bw_global: Optional[Tuple[np.ndarray, np.ndarray]] = None
    bw_local: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    times: Optional[np.ndarray] = None
    global_trace: Optional[np.ndarray] = None

    # Precompute per-subnet initial VOI observations if master_grid_zoh is requested.
    mode_red_eff = (
        ir.ModeReduction.Preserve
        if prof_enum == ir.ScientificProfile.ClassicCompat
        else ir.ModeReduction.Sum
    )
    n_sweep_eff = int(ir_res.n_sweep)
    sn_init_states_cache: Dict[int, np.ndarray] = {}

    def _get_sn_init_obs(si: int, mon_obj) -> np.ndarray:
        if si not in sn_init_states_cache:
            sn_obj = subnets_in[si]
            m_info = _lookup_model_info(sn_obj.model, allow_custom=True)
            shape = (
                int(m_info.n_svar),
                int(sn_obj.nnodes),
                int(getattr(sn_obj.model, "number_of_modes", 1)),
            )
            if (
                initial_states is not None
                and si < len(initial_states)
                and initial_states[si] is not None
            ):
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape == (n_sweep_eff,) + shape:
                    sn_init_states_cache[si] = arr
                else:
                    sn_init_states_cache[si] = arr.reshape(shape)
            else:
                sn_init_states_cache[si] = np.zeros(shape, dtype=np.float32)
        voi_specs = _extract_voi_specs(subnets_in[si].model)
        voi_idx = (
            list(mon_obj.voi_indices)
            if isinstance(mon_obj, ir.MonitorSpec)
            else (
                _monitor_voi_indices(mon_obj, is_raw_base=isinstance(mon_obj, tvb_mon.Raw))
                if mon_obj is not None
                else []
            )
        )
        return _compute_init_voi_obs(
            sn_init_states_cache[si], voi_specs, mode_red_eff, voi_idx
        )

    mon_outputs = list(ir_res.monitor_outputs)
    if is_default_auto_raw:
        raw_out = {}
        for si, sn in enumerate(subnets_in):
            t_arr, d_arr = mon_outputs[si]
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            if master_grid_zoh and eff_retain_traces and int(nstep) > 0:
                K_j = max(1, int(round(float(sn.scheme.dt) / dt0)))
                if K_j > 1:
                    t_np, d_np = _zoh_expand_trace(
                        t_np,
                        d_np,
                        K=K_j,
                        nstep=int(nstep),
                        dt0=dt0,
                        profile=prof_enum,
                        time_axis=1,
                        init_obs=_get_sn_init_obs(si, None),
                        is_point_raw=True,
                    )
            if times is None:
                times = t_np
            if eff_retain_traces:
                tavg[sn.name] = d_np
                raw_out[sn.name] = d_np
    else:
        for (mon, is_local, si, is_ac), (t_arr, d_arr) in zip(tagged_mons, mon_outputs):
            t_np = np.asarray(t_arr, dtype=np.float64)
            d_np = np.asarray(d_arr, dtype=np.float32)
            is_bw = _is_bw_mon(mon)
            is_bold = _is_bold_mon(mon)
            is_raw = _is_raw_mon(mon)

            if is_bw:
                if is_local:
                    bw_local[subnets_in[si].name] = (t_np, d_np)
                else:
                    bw_global = (t_np, d_np)
                continue

            if (
                master_grid_zoh
                and eff_retain_traces
                and is_local
                and _is_zoh_mon(mon)
                and int(nstep) > 0
            ):
                K_j = max(1, int(round(float(subnets_in[si].scheme.dt) / dt0)))
                if K_j > 1:
                    is_pt = _is_point_raw_mon(mon)
                    sn_dt_j = float(subnets_in[si].scheme.dt)
                    is_unit_tavg = (
                        isinstance(mon, ir.MonitorSpec)
                        and mon.kind == ir.MonitorKind.TemporalAverage
                        and float(mon.period) <= sn_dt_j * (1.0 + 1e-6)
                    ) or (
                        isinstance(mon, tvb_mon.TemporalAverage)
                        and not isinstance(mon, tvb_mon.AfferentCouplingTemporalAverage)
                        and float(mon.period) <= sn_dt_j * (1.0 + 1e-6)
                    )
                    is_pt_eff = is_pt or is_unit_tavg
                    is_state_raw = is_pt_eff and not is_ac and not (
                        isinstance(mon, tvb_mon.AfferentCoupling)
                        or (
                            isinstance(mon, ir.MonitorSpec)
                            and mon.kind == ir.MonitorKind.AfferentCoupling
                        )
                    )
                    init_obs = _get_sn_init_obs(si, mon) if is_state_raw else None
                    t_np, d_np = _zoh_expand_trace(
                        t_np,
                        d_np,
                        K=K_j,
                        nstep=int(nstep),
                        dt0=dt0,
                        profile=prof_enum,
                        time_axis=1,
                        init_obs=init_obs,
                        is_point_raw=is_pt_eff,
                    )

            if is_ac:
                if eff_retain_traces:
                    if is_local:
                        ctavg[subnets_in[si].name] = d_np
                    else:
                        if all(
                            getattr(sn, "node_indices", None) is not None
                            for sn in subnets_in
                        ):
                            for sn in subnets_in:
                                idx_arr = np.asarray(sn.node_indices, dtype=np.intp).ravel()
                                ctavg[sn.name] = np.ascontiguousarray(
                                    d_np[:, :, :, idx_arr, :]
                                )
                        else:
                            off = 0
                            for sn in subnets_in:
                                nn = int(sn.nnodes)
                                ctavg[sn.name] = np.ascontiguousarray(
                                    d_np[:, :, :, off : off + nn, :]
                                )
                                off += nn
                continue

            if times is None:
                times = t_np
            if not eff_retain_traces:
                continue

            if is_bold:
                bold_out = bold_out or {}
                key = subnets_in[si].name if (is_local or len(subnets_in) == 1) else "global"
                bold_out[key] = d_np
            elif is_local:
                sname = subnets_in[si].name
                if is_raw:
                    raw_out = raw_out or {}
                    raw_out[sname] = d_np
                    if sname not in tavg:
                        tavg[sname] = d_np
                else:
                    tavg[sname] = d_np
            else:
                global_trace = d_np
                if len(subnets_in) == 1 and (
                    not is_raw or subnets_in[0].name not in tavg
                ):
                    tavg[subnets_in[0].name] = d_np
                if is_raw:
                    raw_out = raw_out or {}
                    raw_out["global" if len(subnets_in) > 1 else subnets_in[0].name] = d_np

    merged: Optional[np.ndarray] = None
    if eff_retain_traces and merge is not False:
        if tavg:
            same_shape = (
                len({(v.shape[1], v.shape[2], v.shape[4]) for v in tavg.values()}) == 1
            )
            if len(subnets_in) == 1 and subnets_in[0].name in tavg:
                merged = tavg[subnets_in[0].name]
            elif len(tavg) == len(subnets_in) and same_dt and same_shape:
                if node_indices:
                    n_global = max(max(idx) for idx in node_indices.values()) + 1
                    ref = next(iter(tavg.values()))
                    merged = np.zeros(
                        (ref.shape[0], ref.shape[1], ref.shape[2], n_global, ref.shape[4]),
                        dtype=ref.dtype,
                    )
                    for sn in subnets_in:
                        if sn.name in node_indices:
                            merged[:, :, :, node_indices[sn.name], :] = tavg[sn.name]
                elif all(getattr(sn, "node_indices", None) is not None for sn in subnets_in):
                    n_global = max(int(np.max(sn.node_indices)) for sn in subnets_in) + 1
                    ref = next(iter(tavg.values()))
                    merged = np.zeros(
                        (ref.shape[0], ref.shape[1], ref.shape[2], n_global, ref.shape[4]),
                        dtype=ref.dtype,
                    )
                    for sn in subnets_in:
                        merged[:, :, :, np.asarray(sn.node_indices, dtype=np.intp), :] = tavg[sn.name]
                else:
                    merged = np.concatenate([tavg[sn.name] for sn in subnets_in], axis=3)
            elif merge is True:
                raise ValueError(
                    "Cannot merge subnetworks with unequal VOI/mode shapes or dt "
                    "into a single SweepResult trace."
                )
        elif global_trace is not None:
            if same_dt:
                merged = global_trace
            elif merge is True:
                raise ValueError(
                    "Cannot merge subnetworks with unequal dt into a single "
                    "SweepResult trace (multi-dt Rule 12)."
                )

    online_features = None
    mon_feats = list(getattr(ir_res, "monitor_features", ()) or ())
    if mon_feats:
        used_fmis = (
            eff_feature_monitor_indices
            if eff_feature_monitor_indices is not None
            else [int(feature_monitor_idx)]
        )
        feat_map: Dict[str, Dict[str, np.ndarray]] = {}
        # Group any banded Welch secondary dt_samp monitors when traces were not retained.
        banded_rerun_groups: Dict[float, List[Tuple[int, str, List[str]]]] = {}
        for fmi, fdict_raw in zip(used_fmis, mon_feats):
            if not fdict_raw:
                continue
            fdict = {str(k): np.asarray(v, dtype=np.float64) for k, v in fdict_raw.items()}
            if is_default_auto_raw and 0 <= fmi < len(subnets_in):
                feat_key = subnets_in[fmi].name
            elif 0 <= fmi < len(tagged_mons):
                _, is_local_f, si_f, _ = tagged_mons[fmi]
                if is_local_f or len(subnets_in) == 1:
                    feat_key = subnets_in[si_f].name
                else:
                    feat_key = "global" if "global" not in feat_map else f"monitor_{fmi}"
            else:
                feat_key = f"monitor_{fmi}"

            # Per-subnet dt_samp adjustment for multi-dt networks (uses sn.dt, not dt0).
            dt_i = mon_dt_samps.get(fmi, min_dt_samp)
            ratio = (min_dt_samp / dt_i) if (dt_i > 0.0 and min_dt_samp > 0.0) else 1.0
            if abs(ratio - 1.0) > 1e-12 and any(k in _FS_DEPENDENT_FEATURES for k in fdict):
                fs_i = float(eff_fp.fs) * ratio
                if "auc_trapz" in fdict:
                    fdict["auc_trapz"] = fdict["auc_trapz"] / ratio
                welch_present = [k for k in fdict if k in _WELCH_FEATURES]
                if welch_present:
                    if not eff_fp.has_band:
                        if "psd_raw" in fdict:
                            fdict["psd_raw"] = fdict["psd_raw"] / ratio
                        if "spectrum_auc" in fdict:
                            fdict["spectrum_auc"] = fdict["spectrum_auc"] / ratio
                        if "spectrum_stats" in fdict:
                            ss = fdict["spectrum_stats"].copy()
                            ss[:, 0, ...] *= ratio
                            ss[:, 1, ...] *= ratio
                            ss[:, 2, ...] /= ratio
                            fdict["spectrum_stats"] = ss
                        if "spectrum_moments" in fdict:
                            sm = fdict["spectrum_moments"].copy()
                            sm[:, 0, ...] /= ratio
                            for k_ord in range(1, sm.shape[1]):
                                sm[:, k_ord, ...] *= ratio ** k_ord
                            fdict["spectrum_moments"] = sm
                    elif eff_retain_traces and 0 <= fmi < len(mon_outputs):
                        raw_tr = np.asarray(mon_outputs[fmi][1], dtype=np.float32)
                        recomp = _recompute_banded_welch_from_trace(
                            raw_tr, welch_present, fs_i, eff_fp
                        )
                        for wk, wv in recomp.items():
                            fdict[wk] = wv
                    else:
                        banded_rerun_groups.setdefault(fs_i, []).append(
                            (fmi, feat_key, welch_present)
                        )

            feat_map[feat_key] = _normalize_sweep_feature_dict(fdict)

        for fs_i, entries in banded_rerun_groups.items():
            grp_fmis = [e[0] for e in entries]
            grp_welch = sorted({fn for _, _, wlist in entries for fn in wlist})
            grp_fp = ir.FeatureParams(
                fs=float(fs_i),
                bins=int(eff_fp.bins),
                order=int(eff_fp.order),
                has_band=bool(eff_fp.has_band),
                lo=float(eff_fp.lo),
                hi=float(eff_fp.hi),
            )
            sub_res = run_ir_sweep(
                network_set,
                nstep,
                param_grid,
                monitors=eff_monitors,
                subnet_monitors=eff_subnet_monitors,
                initial_states=initial_states,
                width=width,
                n_threads=eff_threads,
                retain_traces=False,
                features=grp_welch,
                feature_params=grp_fp,
                feature_monitor_indices=grp_fmis,
                shared_noise=shared_noise,
                seed=seed,
                row_seeds=row_seeds,
                rng_mode=rng_mode,
                worker_scratch_budget_bytes=worker_scratch_budget_bytes,
                profile=prof_enum,
                coupling_schedule=coupling_schedule,
            )
            sub_mfeats = list(getattr(sub_res, "monitor_features", ()) or ())
            for (_, fkey, wlist), sub_fdict in zip(entries, sub_mfeats):
                norm_sub = _normalize_sweep_feature_dict(sub_fdict)
                for wk in wlist:
                    if wk in norm_sub:
                        feat_map[fkey][wk] = norm_sub[wk]

        if feat_map:
            online_features = feat_map
    else:
        raw_feats = dict(ir_res.features) if ir_res.features else None
        if raw_feats:
            feat_key = (
                subnets_in[feature_monitor_idx].name
                if (is_default_auto_raw and feature_monitor_idx < len(subnets_in))
                else (subnets_in[0].name if len(subnets_in) == 1 else "global")
            )
            online_features = {feat_key: _normalize_sweep_feature_dict(raw_feats)}

    return UnifiedSweepResult(
        tavg=tavg,
        merged_tavg=merged,
        ctavg=ctavg,
        times=times if times is not None else np.zeros(0, dtype=np.float64),
        sweep_values=sweep_values,
        backend=f"cpp-ir(width={int(width)},threads={eff_threads})",
        elapsed=float(elapsed),
        raw=raw_out,
        bold=bold_out,
        param_keys=param_keys,
        online_features=online_features,
        bw_global=bw_global,
        bw_local=bw_local,
    )
