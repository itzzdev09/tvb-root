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

"""Milestone M2b 3-part deletion-gate test suite across all 30 ModelsEnum classes.

Covers:
  - Consolidation contract: all 30 concrete TVB models in ``ir.list_models()``,
    only the 3 custom mean-field models marked ``is_handwritten == True``, and
    all 10 retired duplicate models served by generated kernels (``id >= 100``).
  - Gate 1: All-30-model configured ``model.dfun`` derivative parity (1-step
    Euler probe vs Python ``model.dfun``) plus non-default mode flags, Cardano
    branches, runtime derived matrices, Zerlaut clamp-order & 2nd-order
    covariances, and CerebellarMF flags.
  - Gate 2: All-30-model active-projection trajectory parity (20 Heun steps on
    a 3-node asymmetric delayed connectivity vs classic ``Simulator``).
  - Gate 3: Precision watchlist (``-expm1f`` cancellation in RWW/Deco models,
    ``KIonEx`` inner-double 100-step parity), live runtime ``derived_data`` for
    Stefanescu-Jirsa reduced-set models, split fingerprints, and single-class
    ``only_extra=True`` runtime compilation without scanning stock models.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, monitors
from tvb.simulator.backend.cpp_hybrid import dfungen
from tvb.simulator.backend.cpp_hybrid._cpp_hybrid import ir
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    _extract_sv_bounds,
    lower_classic_simulator,
    run_classic_slice,
)
from tvb.simulator.models import ModelsEnum
from tvb.simulator.simulator import Simulator


ALL_30_MODEL_NAMES = tuple(
    e.value for e in ModelsEnum if e != ModelsEnum.BASE_MODEL
)

HANDWRITTEN_MODEL_NAMES = frozenset((
    "ZerlautAdaptationFirstOrder",
    "ZerlautAdaptationSecondOrder",
    "CerebellarMF",
))

RETIRED_DUPLICATE_NAMES = frozenset((
    "MontbrioPazoRoxin",
    "Generic2dOscillator",
    "Kuramoto",
    "SupHopf",
    "Linear",
    "ReducedWongWang",
    "WilsonCowan",
    "JansenRit",
    "Epileptor",
    "Epileptor2D",
))

_SKIP_WASM_RUNTIME_COMPILE = pytest.mark.skipif(
    sys.platform == "emscripten",
    reason="Runtime C++ compilation via dfungen.generate_lib is unavailable in Emscripten/WASM",
)


# ---------------------------------------------------------------------------
# Helpers: connectivity, safe interior states, 1-step Euler probe, classic run
# ---------------------------------------------------------------------------

def _instantiate_model(name: str):
    cls = ModelsEnum(name).get_class()
    m = cls()
    m.configure()
    return m


def _make_connectivity(n_nodes: int, *, delays: bool = True) -> Connectivity:
    if n_nodes == 2:
        weights = np.array([[0.0, 0.45], [0.35, 0.0]], dtype=np.float64)
        tracts = (
            np.array([[0.0, 2.0], [4.0, 0.0]], dtype=np.float64)
            if delays else np.zeros((2, 2), dtype=np.float64)
        )
    elif n_nodes == 3:
        weights = np.array(
            [
                [0.0, 0.40, 0.20],
                [0.50, 0.0, 0.30],
                [0.15, 0.55, 0.0],
            ],
            dtype=np.float64,
        )
        tracts = (
            np.array(
                [
                    [0.0, 2.0, 5.0],
                    [3.0, 0.0, 1.0],
                    [4.0, 2.0, 0.0],
                ],
                dtype=np.float64,
            )
            if delays else np.zeros((3, 3), dtype=np.float64)
        )
    else:
        raise ValueError(f"Unsupported n_nodes={n_nodes}")

    conn = Connectivity(
        weights=weights,
        tract_lengths=tracts,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3), dtype=np.float64),
        speed=np.array([20.0], dtype=np.float64),
    )
    conn.configure()
    return conn


# Per-model explicit interior state presets (svar -> base value) for models
# whose wide default state_variable_range would saturate exponentials or blow
# up stiff/cubic terms during 20-step integration.
_INTERIOR_STATE_OVERRIDES = {
    "JansenRit": {
        "y0": 0.12, "y1": 12.0, "y2": 8.0, "y3": 0.4, "y4": 2.5, "y5": 6.0,
    },
    "ZetterbergJansen": {
        "v1": 2.0, "y1": 1.5, "v2": 1.0, "y2": -1.5,
        "v3": 0.5, "y3": 0.8, "v4": -1.0, "y4": 1.2,
        "v5": 0.6, "y5": -0.9, "v6": 0.4, "v7": 0.3,
    },
    "Epileptor": {
        "x1": -1.1, "y1": -4.0, "z": 3.2, "x2": -0.6, "y2": 0.5, "g": -0.1,
    },
    "Epileptor2D": {
        "x1": -1.1, "z": 3.2,
    },
    "EpileptorRestingState": {
        "x1": -1.1, "y1": -4.0, "z": 3.2, "x2": -0.6, "y2": 0.5, "g": -0.1,
        "x_rs": -0.3, "y_rs": 0.2,
    },
    "EpileptorCodim3": {
        "x": 0.5, "y": 0.02, "z": 0.08,
    },
    "EpileptorCodim3SlowMod": {
        "x": 0.5, "y": 0.02, "z": 0.05, "uA": 0.03, "uB": 0.04,
    },
    "CoombesByrne": {
        "r": 0.6, "V": -0.8, "g": 1.3, "q": 0.1,
    },
    "CoombesByrne2D": {
        "r": 0.6, "V": -0.5,
    },
    "DumontGutkin": {
        "r_e": 0.35, "V_e": -0.4, "s_ee": 0.25, "s_ei": 0.20,
        "r_i": 0.35, "V_i": -0.4, "s_ie": 0.25, "s_ii": 0.20,
    },
    "GastSchmidtKnosche_SD": {
        "r": 0.5, "V": -0.8, "A": 0.15, "B": 0.05,
    },
    "GastSchmidtKnosche_SF": {
        "r": 0.5, "V": -0.8, "A": 0.15, "B": 0.05,
    },
    "GastSollaKennedy": {
        "r": 0.12, "v": -55.0, "u": 4.0, "s": 0.8,
        "r_i": 0.12, "v_i": -55.0, "u_i": 4.0, "s_i": 0.8,
    },
    "KIonEx": {
        "x": 0.35, "V": -58.0, "n": 0.35, "DKi": -3.5, "Kg": -11.0,
    },
    "LarterBreakspear": {
        "V": -0.25, "W": 0.25, "Z": 0.05,
    },
    "ReducedSetFitzHughNagumo": {
        "xi": 0.3, "eta": -0.2, "alpha": -0.25, "beta": 0.15,
    },
    "ReducedSetHindmarshRose": {
        "xi": 0.25, "eta": -1.5, "tau": 4.0,
        "alpha": -0.2, "beta": -1.0, "gamma": 4.5,
    },
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025, "I": 0.035, "W_e": 25.0, "W_i": 5.0, "ou_drift": 0.02,
    },
    "ZerlautAdaptationSecondOrder": {
        "E": 0.025, "I": 0.035, "C_ee": 1.5e-4, "C_ei": 4.0e-5,
        "C_ii": 1.5e-4, "W_e": 25.0, "W_i": 5.0, "ou_drift": 0.02,
    },
    "CerebellarMF": {
        "GrC": 500.0, "GoC": 5000.0, "MLI": 15000.0, "PC": 38000.0, "noise": 0.2,
    },
}


def _make_interior_state(model, n_nodes: int) -> np.ndarray:
    """Build a deterministic float32-representable interior state (n_svar, n_nodes, n_modes)."""
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _INTERIOR_STATE_OVERRIDES.get(name, {})

    x0 = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.15, 0.05)
            if name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and sv in ("C_ee", "C_ei", "C_ii"):
                span = 3e-5
            elif name == "CerebellarMF" and sv != "noise":
                span = base * 0.05
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            if lo_r == hi_r:
                base = lo_r
                span = 0.0
            else:
                base = 0.5 * (lo_r + hi_r)
                span = 0.2 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                # Deterministic spread across nodes and modes
                frac = ((ni + 1) / (n_nodes + 1) - 0.5) + 0.35 * ((mi + 1) / (n_modes + 1) - 0.5)
                val = base + span * frac
                if sv_lo is not None and np.isfinite(sv_lo[si]):
                    lo_b = float(sv_lo[si])
                    margin = max(0.05, 0.05 * abs(base)) if abs(base) > 1e-3 else 1e-3
                    if sv_hi is not None and np.isfinite(sv_hi[si]):
                        hi_b = float(sv_hi[si])
                        margin = min(margin, 0.15 * (hi_b - lo_b))
                        val = float(np.clip(val, lo_b + margin, hi_b - margin))
                    else:
                        val = max(val, lo_b + margin)
                elif sv_hi is not None and np.isfinite(sv_hi[si]):
                    hi_b = float(sv_hi[si])
                    val = min(val, hi_b - 0.05)
                x0[si, ni, mi] = val

    # Round-trip through float32 so Python and C++ see identical initial bits.
    return x0.astype(np.float32).astype(np.float64)


def _seed_simulator_state(sim: Simulator, x0: np.ndarray) -> None:
    """Deterministically seed sim.current_state and sim.history.buffer from x0."""
    sim.current_step = 0
    sim.current_state = x0.copy()
    cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    n_time = int(sim.history.n_time)
    for t_slot in range(n_time):
        # Slight deterministic variation across delay slots (exact in float32)
        scale = np.float32(1.0 + 0.02 * (t_slot % 5))
        for k, sv in enumerate(cvars):
            sim.history.buffer[t_slot, k, :, :] = (
                x0[sv, :, :].astype(np.float32) * scale
            ).astype(np.float64)


def _choose_probe_dt(model, x0: np.ndarray, dx_py: np.ndarray) -> float:
    """Pick a 1-step Euler dt large enough for low float32 subtraction error,
    yet small enough that no finite state_variable_boundary clamp triggers."""
    n_svar = int(model.nvar)
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    dt = 0.05
    if sv_lo is not None:
        for si in range(n_svar):
            dx_s = dx_py[si]
            x_s = x0[si]
            if np.isfinite(sv_lo[si]):
                lo = float(sv_lo[si])
                neg = dx_s < 0.0
                if np.any(neg):
                    margins = np.maximum(x_s[neg] - lo, 0.0)
                    max_dt = float(np.min(0.4 * margins / np.maximum(-dx_s[neg], 1e-12)))
                    dt = min(dt, max_dt)
            if sv_hi is not None and np.isfinite(sv_hi[si]):
                hi = float(sv_hi[si])
                pos = dx_s > 0.0
                if np.any(pos):
                    margins = np.maximum(hi - x_s[pos], 0.0)
                    max_dt = float(np.min(0.4 * margins / np.maximum(dx_s[pos], 1e-12)))
                    dt = min(dt, max_dt)
    # Keep dt in a float32-clean range
    return float(np.float32(max(min(dt, 0.05), 1e-5)))


def _probe_dfun_parity(
    model,
    *,
    x0: np.ndarray | None = None,
    cfun=None,
    rtol: float = 2e-3,
    atol: float = 2e-4,
    n_nodes: int = 2,
):
    """Compare C++ IR 1-step Euler derivative (x1 - x0) / dt against Python model.dfun."""
    name = type(model).__name__
    if x0 is None:
        x0 = _make_interior_state(model, n_nodes)
    else:
        x0 = np.asarray(x0, dtype=np.float32).astype(np.float64)

    if cfun is None:
        a_scale = 1e-4 if name == "CerebellarMF" else 0.05
        cfun = coupling.Linear(a=np.array([a_scale], dtype=np.float64))

    conn = _make_connectivity(n_nodes, delays=True)
    # Build a temporary simulator to evaluate exact step-1 delayed coupling c0
    sim_probe = Simulator(
        model=model,
        connectivity=conn,
        coupling=cfun,
        integrator=integrators.EulerDeterministic(dt=0.05),
        monitors=(monitors.Raw(),),
    ).configure()
    _seed_simulator_state(sim_probe, x0)
    c0 = sim_probe.coupling(sim_probe.current_step + 1, sim_probe.history)
    dx_py = np.asarray(model.dfun(x0, c0), dtype=np.float64)
    assert np.all(np.isfinite(dx_py)), f"{name}: Python dfun returned NaN/Inf: {dx_py}"

    dt = _choose_probe_dt(model, x0, dx_py)

    # Re-configure Simulator with the chosen probe dt (and recompute c0 for its idelays)
    sim = Simulator(
        model=model,
        connectivity=_make_connectivity(n_nodes, delays=True),
        coupling=cfun,
        integrator=integrators.EulerDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
    ).configure()
    _seed_simulator_state(sim, x0)
    c0 = sim.coupling(sim.current_step + 1, sim.history)
    dx_py = np.asarray(model.dfun(x0, c0), dtype=np.float64)
    assert np.all(np.isfinite(dx_py)), f"{name}: Python dfun returned NaN/Inf at dt={dt}"

    run_classic_slice(sim, n_steps=1)
    x1 = np.asarray(sim.current_state, dtype=np.float64)
    assert np.all(np.isfinite(x1)), f"{name}: C++ IR state returned NaN/Inf after 1 Euler step"

    dx_cpp = (x1 - x0) / float(np.float32(dt))
    assert np.all(np.isfinite(dx_cpp)), f"{name}: extracted dx_cpp has NaN/Inf"

    # Scale atol safely when |x0| / dt introduces float32 ULP quantization noise
    f32_eps = float(np.finfo(np.float32).eps)
    ulp_floor = 4.0 * f32_eps * float(np.max(np.abs(x0))) / float(np.float32(dt))
    eff_atol = max(atol, ulp_floor)
    np.testing.assert_allclose(
        dx_cpp,
        dx_py,
        rtol=rtol,
        atol=eff_atol,
        err_msg=f"{name}: 1-step Euler derivative mismatch (dt={dt})",
    )
    return dx_py, dx_cpp


def _run_classic_py_vs_ir(
    model_factory,
    *,
    dt: float = 0.05,
    n_steps: int = 20,
    coupling_a: float = 0.05,
    cfun_factory=None,
    n_nodes: int = 3,
):
    """Run identical classic Simulator (Python Heun) and run_classic_slice (C++ IR)."""
    m_py = model_factory()
    m_ir = model_factory()
    x0 = _make_interior_state(m_py, n_nodes)

    if cfun_factory is None:
        cfun_py = coupling.Linear(a=np.array([coupling_a], dtype=np.float64))
        cfun_ir = coupling.Linear(a=np.array([coupling_a], dtype=np.float64))
    else:
        cfun_py = cfun_factory()
        cfun_ir = cfun_factory()

    sim_py = Simulator(
        model=m_py,
        connectivity=_make_connectivity(n_nodes, delays=True),
        coupling=cfun_py,
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
    ).configure()
    sim_ir = Simulator(
        model=m_ir,
        connectivity=_make_connectivity(n_nodes, delays=True),
        coupling=cfun_ir,
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
    ).configure()

    _seed_simulator_state(sim_py, x0)
    _seed_simulator_state(sim_ir, x0)

    (t_py, y_py), = sim_py.run(n_steps=n_steps)
    (t_ir, y_ir), = run_classic_slice(sim_ir, n_steps=n_steps)
    return (
        np.asarray(t_py, dtype=np.float64),
        np.asarray(y_py, dtype=np.float64),
        np.asarray(t_ir, dtype=np.float64),
        np.asarray(y_ir, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Consolidation Contract Test
# ---------------------------------------------------------------------------

def test_m2b_exactly_three_handwritten_models():
    """Verify M2b ModelRegistry consolidation across all 30 ModelsEnum classes."""
    models = ir.list_models()
    by_name = {m.name: m for m in models}

    # All 30 concrete ModelsEnum classes must be registered
    missing = set(ALL_30_MODEL_NAMES) - set(by_name)
    assert not missing, f"Models missing from ir.list_models(): {sorted(missing)}"

    # Exactly 3 hand-written models remain
    hw_names = {m.name for m in models if m.is_handwritten}
    assert hw_names == HANDWRITTEN_MODEL_NAMES, (
        f"Expected handwritten models {sorted(HANDWRITTEN_MODEL_NAMES)}, got {sorted(hw_names)}"
    )

    # All 10 retired duplicate models are now generated kernels (id >= 100)
    for name in sorted(RETIRED_DUPLICATE_NAMES):
        info = ir.find_model_by_name(name)
        assert info is not None, f"Retired model {name!r} missing from ModelRegistry"
        assert info.is_handwritten is False, f"{name} must not be handwritten"
        assert info.id >= 100, f"{name} must use generated id >= 100, got {info.id}"

    # Verify M2b ModelInfo metadata fields are populated
    rfhn = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    assert rfhn is not None
    assert rfhn.n_modes == 3
    assert rfhn.derived_size > 0
    assert rfhn.kernel_def_fingerprint

    rhr = ir.find_model_by_name("ReducedSetHindmarshRose")
    assert rhr is not None
    assert rhr.n_modes == 3
    assert rhr.derived_size > 0

    hop = ir.find_model_by_name("Hopfield")
    assert hop is not None
    assert hop.n_cvar == 2
    assert "dynamic" in list(hop.parm_names)


# ---------------------------------------------------------------------------
# Gate 1: All-30-Model Configured model.dfun Derivative Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_name", ALL_30_MODEL_NAMES)
def test_gate1_all_30_models_dfun_derivative_parity(model_name):
    """Gate 1: 1-step Euler C++ IR derivative matches Python model.dfun across all 30 models."""
    model = _instantiate_model(model_name)
    _probe_dfun_parity(model, rtol=2e-3, atol=2e-4)


def _nondefault_gate1_cases():
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    from tvb.simulator.models.epileptor import Epileptor, Epileptor2D
    from tvb.simulator.models.epileptorcodim3 import (
        EpileptorCodim3,
        EpileptorCodim3SlowMod,
    )
    from tvb.simulator.models.hopfield import Hopfield
    from tvb.simulator.models.stefanescu_jirsa import (
        ReducedSetFitzHughNagumo,
        ReducedSetHindmarshRose,
    )
    from tvb.simulator.models.wilson_cowan import WilsonCowan
    from tvb.simulator.models.zerlaut import (
        ZerlautAdaptationFirstOrder,
        ZerlautAdaptationSecondOrder,
    )

    cases = []

    def _add(case_id, model_fn, x0_fn=None, cfun_fn=None):
        cases.append(pytest.param(model_fn, x0_fn, cfun_fn, id=case_id))

    # 1. WilsonCowan(shift_sigmoid=False)
    def _wc_unshifted():
        m = WilsonCowan(shift_sigmoid=np.array([False]))
        m.configure()
        return m
    _add("WilsonCowan_shift_sigmoid_False", _wc_unshifted)

    # 2. Epileptor(modification=True) and Epileptor2D(modification=True)
    def _epi_mod():
        m = Epileptor(modification=np.array([True]))
        m.configure()
        return m
    _add("Epileptor_modification_True", _epi_mod)

    def _epi2d_mod():
        m = Epileptor2D(modification=np.array([True]))
        m.configure()
        return m
    _add("Epileptor2D_modification_True", _epi2d_mod)

    # 3. Hopfield(dynamic=0) and Hopfield(dynamic=1) with Linear & PreSigmoidal(dynamic=True)
    def _hop_static():
        m = Hopfield(dynamic=np.array([0]), taux=np.array([1.5]), tauT=np.array([4.0]))
        m.configure()
        return m
    _add("Hopfield_dynamic_0", _hop_static)

    def _hop_dyn():
        m = Hopfield(dynamic=np.array([1]), taux=np.array([1.5]), tauT=np.array([4.0]))
        m.configure()
        return m
    _add("Hopfield_dynamic_1_linear", _hop_dyn)
    _add(
        "Hopfield_dynamic_1_presigmoidal_dyn",
        _hop_dyn,
        cfun_fn=lambda: coupling.PreSigmoidal(
            dynamic=True, globalT=False, G=np.array([1.2]), H=np.array([0.8])
        ),
    )
    _add(
        "Hopfield_dynamic_1_presigmoidal_globalT",
        _hop_dyn,
        cfun_fn=lambda: coupling.PreSigmoidal(
            dynamic=True, globalT=True, G=np.array([1.2]), H=np.array([0.8])
        ),
    )

    # 4. EpileptorCodim3 (N=1,2,3 x modification=True/False)
    for n_branch in (1, 2, 3):
        for mod_flag in (True, False):
            def _ec3(nb=n_branch, mf=mod_flag):
                m = EpileptorCodim3(
                    N=np.array([nb]),
                    modification=np.array([mf]),
                    Ks=np.array([0.2]),
                )
                m.configure()
                return m
            _add(f"EpileptorCodim3_N{n_branch}_mod{int(mod_flag)}", _ec3)

    # 5. EpileptorCodim3SlowMod (N=1,2,3)
    for n_branch in (1, 2, 3):
        def _ec3s(nb=n_branch):
            m = EpileptorCodim3SlowMod(
                N=np.array([nb]),
                Ks=np.array([0.2]),
            )
            m.configure()
            return m
        _add(f"EpileptorCodim3SlowMod_N{n_branch}", _ec3s)

    # 6. ReducedSetFitzHughNagumo & ReducedSetHindmarshRose with non-default derived params
    def _rfhn_nondef():
        m = ReducedSetFitzHughNagumo(
            mu=np.array([1.2]), sigma=np.array([0.45]), a=np.array([0.35]),
        )
        m.configure()
        return m
    _add("ReducedSetFitzHughNagumo_nondefault", _rfhn_nondef)

    def _rhr_nondef():
        m = ReducedSetHindmarshRose(
            mu=np.array([2.8]), sigma=np.array([0.35]), a=np.array([1.1]),
        )
        m.configure()
        return m
    _add("ReducedSetHindmarshRose_nondefault", _rhr_nondef)

    # 7. Zerlaut 1st & 2nd order with non-zero ou_drift, coupling, S_i=0.7,
    #    external_input_*, and clamp-order edge case (c_0 + wn*ou < 0 before external_input > 0!)
    def _z1_edge():
        m = ZerlautAdaptationFirstOrder(
            weight_noise=np.array([0.05]),
            external_input_ex_ex=np.array([0.15]),
            external_input_ex_in=np.array([0.01]),
            external_input_in_ex=np.array([0.12]),
            external_input_in_in=np.array([0.015]),
        )
        m.configure()
        return m

    def _z1_x0():
        # Node 0 has ou_drift=-2.0 -> weight_noise*ou_drift = -0.10, c_0 ~ +0.01
        # => c_0 + wn*ou_drift = -0.09 < 0, then + external_input_ex_ex(0.15) = +0.06 > 0!
        # Node 1 has positive ou_drift=+0.4.
        return np.array(
            [
                [[0.025], [0.040]],  # E
                [[0.035], [0.050]],  # I
                [[25.0],  [40.0]],   # W_e
                [[5.0],   [10.0]],   # W_i
                [[-2.0],  [0.4]],    # ou_drift
            ],
            dtype=np.float64,
        )

    _add("Zerlaut1_clamp_order_and_ou", _z1_edge, x0_fn=_z1_x0)

    def _z2_edge():
        m = ZerlautAdaptationSecondOrder(
            S_i=np.array([0.7]),
            weight_noise=np.array([0.05]),
            external_input_ex_ex=np.array([0.15]),
            external_input_ex_in=np.array([0.01]),
            external_input_in_ex=np.array([0.12]),
            external_input_in_in=np.array([0.015]),
        )
        m.configure()
        return m

    def _z2_x0():
        return np.array(
            [
                [[0.025],   [0.040]],    # E
                [[0.035],   [0.050]],    # I
                [[1.8e-4],  [2.5e-4]],   # C_ee
                [[6.0e-5],  [-5.0e-5]],  # C_ei
                [[1.6e-4],  [2.2e-4]],   # C_ii
                [[25.0],    [40.0]],     # W_e
                [[5.0],     [10.0]],     # W_i
                [[-2.0],    [0.4]],      # ou_drift
            ],
            dtype=np.float64,
        )

    _add("Zerlaut2_clamp_order_Si_cov", _z2_edge, x0_fn=_z2_x0)

    # 8. CerebellarMF flag combinations
    for leg in (False, True):
        for add_n in (False, True):
            def _crbl(ul=leg, an=add_n):
                m = CerebellarMF(
                    use_legacy_goc_e_e=np.array([ul]),
                    add_noise_mli_pc=np.array([an]),
                    weight_noise=np.array([1.0]),
                )
                m.configure()
                return m
            _add(f"CerebellarMF_legacy{int(leg)}_noise{int(add_n)}", _crbl)

    return cases


@pytest.mark.parametrize("model_fn,x0_fn,cfun_fn", _nondefault_gate1_cases())
def test_gate1_configured_nondefault_flags_and_derived(model_fn, x0_fn, cfun_fn):
    """Gate 1: non-default flags, Cardano branches, derived params, and Zerlaut/CerebellarMF edge cases."""
    model = model_fn()
    x0 = x0_fn() if x0_fn is not None else None
    cfun = cfun_fn() if cfun_fn is not None else None
    _probe_dfun_parity(model, x0=x0, cfun=cfun, rtol=2e-3, atol=2e-4)


# ---------------------------------------------------------------------------
# Gate 2: All-30-Model Active-Projection Trajectory Parity (20 Heun steps)
# ---------------------------------------------------------------------------

_GATE2_STEP_PARAMS = {
    "KIonEx": (0.005, 0.01),
    "CerebellarMF": (0.05, 1e-4),
    "GastSollaKennedy": (0.01, 0.01),
    "Epileptor": (0.02, 0.05),
    "Epileptor2D": (0.02, 0.05),
    "EpileptorRestingState": (0.02, 0.05),
    "JansenRit": (0.02, 0.02),
    "ZetterbergJansen": (0.02, 0.02),
    "ReducedSetFitzHughNagumo": (0.02, 0.05),
    "ReducedSetHindmarshRose": (0.02, 0.05),
    "MontbrioPazoRoxin": (0.01, 0.02),
    "CoombesByrne": (0.01, 0.02),
    "CoombesByrne2D": (0.01, 0.02),
    "DumontGutkin": (0.01, 0.02),
    "GastSchmidtKnosche_SD": (0.01, 0.02),
    "GastSchmidtKnosche_SF": (0.01, 0.02),
}


@pytest.mark.parametrize("model_name", ALL_30_MODEL_NAMES)
def test_gate2_all_30_models_active_projection_trajectory(model_name):
    """Gate 2: 20-step Heun trajectory parity on 3-node asymmetric delayed connectivity."""
    dt, c_a = _GATE2_STEP_PARAMS.get(model_name, (0.05, 0.05))
    t_py, y_py, t_ir, y_ir = _run_classic_py_vs_ir(
        lambda: _instantiate_model(model_name),
        dt=dt,
        n_steps=20,
        coupling_a=c_a,
    )

    assert y_py.shape == y_ir.shape
    assert np.all(np.isfinite(y_py)), f"{model_name}: Python trajectory has NaN/Inf"
    assert np.all(np.isfinite(y_ir)), f"{model_name}: C++ IR trajectory has NaN/Inf"
    np.testing.assert_allclose(t_ir, t_py, rtol=1e-6, atol=1e-6)

    atol = 1e-3 if model_name in ("CerebellarMF", "KIonEx", "JansenRit", "ZetterbergJansen") else 2e-4
    np.testing.assert_allclose(
        y_ir,
        y_py,
        rtol=2e-3,
        atol=atol,
        err_msg=f"{model_name}: 20-step Heun active-projection trajectory mismatch",
    )


# ---------------------------------------------------------------------------
# Gate 3: Precision Watchlist, -expm1f, Runtime derived_data, Split Fingerprints
# ---------------------------------------------------------------------------

def test_gate3_rww_expm1_cancellation():
    """Gate 3a: RWW / RWWExcInh / DecoBalancedExcInh stay finite and accurate at a*x - b ~ 1e-7."""
    from tvb.simulator.models.wong_wang import ReducedWongWang
    from tvb.simulator.models.wong_wang_exc_inh import (
        DecoBalancedExcInh,
        ReducedWongWangExcInh,
    )

    # ReducedWongWang: d * (a * x_ww - b) ~ 1e-7 (< float32 eps -> 1 - expf() == 0 -> inf without -expm1f)
    m_rww = ReducedWongWang(
        a=np.array([0.27]),
        b=np.array([0.0]),
        d=np.array([154.0]),
        w=np.array([0.0]),
        J_N=np.array([0.0]),
        I_o=np.array([1e-7 / (0.27 * 154.0)]),
    )
    m_rww.configure()
    x0_rww = np.array([[[0.35], [0.55]]], dtype=np.float64)
    _probe_dfun_parity(
        m_rww,
        x0=x0_rww,
        cfun=coupling.Linear(a=np.array([0.0])),
        rtol=1e-3,
        atol=1e-4,
    )

    # ReducedWongWangExcInh: both x_e * d_e ~ 5e-8 and x_i * d_i ~ 5.4e-8
    m_ei = ReducedWongWangExcInh(
        b_e=np.array([0.0]),
        b_i=np.array([0.0]),
        J_N=np.array([0.0]),
        J_i=np.array([0.0]),
        W_e=np.array([1.0]),
        W_i=np.array([1.0]),
        I_ext=np.array([0.0]),
        I_o=np.array([1e-9]),
    )
    m_ei.configure()
    x0_ei = np.array([[[0.30], [0.50]], [[0.25], [0.45]]], dtype=np.float64)
    _probe_dfun_parity(
        m_ei,
        x0=x0_ei,
        cfun=coupling.Linear(a=np.array([0.0])),
        rtol=1e-3,
        atol=1e-4,
    )

    # DecoBalancedExcInh: M_i-scaled excitatory/inhibitory transfer functions near 0/0
    m_deco = DecoBalancedExcInh(
        b_e=np.array([0.0]),
        b_i=np.array([0.0]),
        J_N=np.array([0.0]),
        J_i=np.array([0.0]),
        W_e=np.array([1.0]),
        W_i=np.array([1.0]),
        I_ext=np.array([0.0]),
        I_o=np.array([1e-9]),
        M_i=np.array([1.2]),
    )
    m_deco.configure()
    _probe_dfun_parity(
        m_deco,
        x0=x0_ei,
        cfun=coupling.Linear(a=np.array([0.0])),
        rtol=1e-3,
        atol=1e-4,
    )


def test_gate3_kionex_inner_double():
    """Gate 3b: KIonEx (inner-double precision allowlist) over 100 steps vs classic float64."""
    t_py, y_py, t_ir, y_ir = _run_classic_py_vs_ir(
        lambda: _instantiate_model("KIonEx"),
        dt=0.005,
        n_steps=100,
        coupling_a=0.01,
    )
    assert np.all(np.isfinite(y_py))
    assert np.all(np.isfinite(y_ir))
    np.testing.assert_allclose(t_ir, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ir, y_py, rtol=2e-3, atol=2e-3)


def test_gate3_reduced_set_runtime_derived_data():
    """Gate 3c: ReducedSet* non-default parameters use live runtime derived_data, not baked *_lit."""
    from tvb.simulator.models.stefanescu_jirsa import (
        ReducedSetFitzHughNagumo,
        ReducedSetHindmarshRose,
    )

    # ReducedSetFitzHughNagumo: non-default (mu=1.3, sigma=0.5, a=0.3)
    def _rfhn_nondef():
        m = ReducedSetFitzHughNagumo(
            mu=np.array([1.3]), sigma=np.array([0.5]), a=np.array([0.3]),
        )
        m.configure()
        return m

    def _rfhn_def():
        m = ReducedSetFitzHughNagumo()
        m.configure()
        return m

    # Verify lower_classic_simulator packs runtime derived_data of exact derived_size
    sim_check = Simulator(
        model=_rfhn_nondef(),
        connectivity=_make_connectivity(3, delays=True),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=0.02),
        monitors=(monitors.Raw(),),
    ).configure()
    net_spec, _, _ = lower_classic_simulator(sim_check, n_steps=5)
    rfhn_info = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    assert len(net_spec.subnets[0].derived_data) == rfhn_info.derived_size > 0
    assert len(net_spec.projections[0].mode_map) == 9

    t_py, y_py, t_ir, y_ir = _run_classic_py_vs_ir(
        _rfhn_nondef, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    _, _, _, y_def_ir = _run_classic_py_vs_ir(
        _rfhn_def, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    assert np.all(np.isfinite(y_ir))
    np.testing.assert_allclose(t_ir, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ir, y_py, rtol=2e-3, atol=2e-4)
    assert float(np.max(np.abs(y_ir - y_def_ir))) > 1e-2, (
        "ReducedSetFitzHughNagumo non-default run matched default run — derived_data may be baked!"
    )

    # Also verify Scaling and Difference (has_pre=True) projections lower cleanly across 3 modes
    for cfun_factory in (
        lambda: coupling.Scaling(a=np.array([0.05])),
        lambda: coupling.Difference(a=np.array([0.05])),
    ):
        _, yp, _, yi = _run_classic_py_vs_ir(
            _rfhn_nondef, dt=0.02, n_steps=10, cfun_factory=cfun_factory,
        )
        assert np.all(np.isfinite(yi))
        np.testing.assert_allclose(yi, yp, rtol=2e-3, atol=2e-4)

    # ReducedSetHindmarshRose: non-default (mu=2.9, sigma=0.4, a=1.1)
    def _rhr_nondef():
        m = ReducedSetHindmarshRose(
            mu=np.array([2.9]), sigma=np.array([0.4]), a=np.array([1.1]),
        )
        m.configure()
        return m

    def _rhr_def():
        m = ReducedSetHindmarshRose()
        m.configure()
        return m

    t_py_hr, y_py_hr, t_ir_hr, y_ir_hr = _run_classic_py_vs_ir(
        _rhr_nondef, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    _, _, _, y_def_hr = _run_classic_py_vs_ir(
        _rhr_def, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    assert np.all(np.isfinite(y_ir_hr))
    np.testing.assert_allclose(t_ir_hr, t_py_hr, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ir_hr, y_py_hr, rtol=2e-3, atol=2e-4)
    assert float(np.max(np.abs(y_ir_hr - y_def_hr))) > 1e-2, (
        "ReducedSetHindmarshRose non-default run matched default run — derived_data may be baked!"
    )


@_SKIP_WASM_RUNTIME_COMPILE
def test_gate3_split_fingerprints_and_single_class_extra_models(tmp_path, monkeypatch):
    """Gate 3d: split kernel_def vs configured_instance fingerprints, and single-class only_extra=True."""
    from tvb.basic.neotraits.api import Final, List, NArray
    from tvb.simulator.models.base import Model
    from tvb.simulator.models.hopfield import Hopfield
    from tvb.simulator.models.linear import Linear
    from tvb.simulator.models.stefanescu_jirsa import ReducedSetFitzHughNagumo

    # 1. Runtime parameter changes preserve kernel_def_fingerprint but change configured_instance_fingerprint
    lin_a = Linear(gamma=np.array([-0.5]))
    lin_a.configure()
    lin_b = Linear(gamma=np.array([-2.0]))
    lin_b.configure()
    assert dfungen.kernel_def_fingerprint(lin_a) == dfungen.kernel_def_fingerprint(lin_b)
    assert dfungen.kernel_def_fingerprint(Linear) == dfungen.kernel_def_fingerprint(lin_a)
    assert dfungen.configured_instance_fingerprint(lin_a) != dfungen.configured_instance_fingerprint(lin_b)

    rfhn_a = ReducedSetFitzHughNagumo()
    rfhn_a.configure()
    rfhn_b = ReducedSetFitzHughNagumo(mu=np.array([1.3]), sigma=np.array([0.5]), a=np.array([0.3]))
    rfhn_b.configure()
    assert dfungen.kernel_def_fingerprint(rfhn_a) == dfungen.kernel_def_fingerprint(rfhn_b)
    assert dfungen.configured_instance_fingerprint(rfhn_a) != dfungen.configured_instance_fingerprint(rfhn_b)

    hop_0 = Hopfield(dynamic=np.array([0]))
    hop_0.configure()
    hop_1 = Hopfield(dynamic=np.array([1]))
    hop_1.configure()
    assert dfungen.kernel_def_fingerprint(hop_0) == dfungen.kernel_def_fingerprint(hop_1)
    assert dfungen.kernel_def_fingerprint(Hopfield) == dfungen.kernel_def_fingerprint(hop_0)
    assert dfungen.configured_instance_fingerprint(hop_0) != dfungen.configured_instance_fingerprint(hop_1)

    # 2. generate_lib(..., extra_models={"MyCustomOsc": ...}, only_extra=True)
    #    compiles ONLY 1 model without calling collect_models()!
    class MyCustomOsc(Model):
        alpha = NArray(default=np.array([0.8]))
        beta = NArray(default=np.array([0.4]))
        coupling_terms = Final(default=["Coupling_Term"])
        parameter_names = List(of=str, default=["alpha", "beta"])
        state_variable_dfuns = Final(
            default={
                "u": "-alpha * u + v + Coupling_Term",
                "v": "-beta * u - 0.1 * v",
            }
        )
        state_variable_range = Final(
            default={"u": np.array([-1.0, 1.0]), "v": np.array([-1.0, 1.0])}
        )
        variables_of_interest = List(of=str, choices=("u", "v"), default=("u",))
        state_variables = ("u", "v")
        _nvar = 2
        cvar = np.array([0], dtype=np.int32)

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            u, v = state_variables
            return np.array([-self.alpha * u + v + coupling[0], -self.beta * u - 0.1 * v])

    custom = MyCustomOsc()
    custom.configure()

    def _forbid_collect(*args, **kwargs):
        raise AssertionError("collect_models() must not be called when only_extra=True")

    monkeypatch.setattr(dfungen, "collect_models", _forbid_collect)
    so_path, model_ids, meta = dfungen.generate_lib(
        tmp_path,
        extra_models={"MyCustomOsc": custom},
        only_extra=True,
    )
    assert so_path.exists()
    assert len(meta) == 1
    assert set(meta) == {"MyCustomOsc"}
    assert set(model_ids) == {"MyCustomOsc"}
