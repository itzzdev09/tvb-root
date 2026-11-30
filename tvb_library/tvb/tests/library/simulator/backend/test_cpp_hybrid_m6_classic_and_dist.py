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

"""Milestone M6 characterization, classic Simulator integration & distribution suite.

Covers all M6 exit gates per ``ARCHITECTURE_SPEC.md`` §5, §6, and §8:

1. **Gate 1 — Classic ``Simulator`` Backend Selection, Diagnostics & Rejection Matrix:**
   - Default attributes (``backend == "python"``, ``_ref_backend`` is ``ReferenceBackend``).
   - ``Simulator(backend="cpp")`` and ``Simulator(backend="auto")`` parity + diagnostics
     on delayed regional ``Generic2dOscillator`` & ``MontbrioPazoRoxin`` with ``Raw``,
     ``TemporalAverage``, ``GlobalAverage``, ``SpatialAverage``, ``AfferentCoupling``.
   - Explicit ``NotImplementedError`` under ``backend="cpp"`` and clean Python fallback
     with populated diagnostics under ``backend="auto"`` for every unsupported category:
     SciPy adaptive solvers (``Dopri5``, ``Dop853``, ``VODE``), custom subclass overrides
     (``Model.dfun``, ``Coupling.__call__``, ``Monitor.record``, ``Integrator.scheme``),
     unsupported stock monitors (``ProgressLogger``), static ``PreSigmoidal(dynamic=False)``
     under ``classic_compat``, and ``coupling_schedule="per_stage"`` with RK4.
   - Stochastic ``HeunStochastic`` + ``Additive`` noise (white and coloured OU) parity,
     ``random_stream`` + ``_eta`` sync, continuation parity, and ``rng_mode="philox"``.
   - Streaming ``for out in sim():`` yield-for-yield parity, early break after 3 yields,
     and seamless continuation under both ``backend="cpp"`` and ``backend="python"``.
   - ``tvb_framework``-style ``SimulationHistory`` HDF5 write -> fresh reload -> continue
     round-trip using ``Simulator(backend="cpp")`` directly.

2. **Gate 2 — ``PerStage`` vs ``OncePerStep`` Convergence Characterization (§5.3):**
   - (i) Smooth zero-delay coupled analytic ``Linear`` system vs ``scipy.linalg.expm``.
   - (ii) Fixed physical delay ``tau = 0.2 ms`` across ``dt ∈ [0.1, 0.05, 0.025]`` vs
     fine-grid reference (``dt = 0.0025``).
   - (iii) Asymmetric single-rate 2-subnet ``NetworkSet`` (2-node A vs 1-node B, mutual
     zero-delay edges) verifying ``[A, B] == [B, A]`` order-invariance and 2nd-order
     convergence vs 1st-order ``OncePerStep``.
   - (iv) Multi-rate ``PerStage`` (``K_j > 1``) explicit rejection.

3. **Gate 3 — Migrated Complete-Window vs ``ClassicCompat`` Characterization (§5.2):**
   - Independent selection and diagnostics of ``classic_compat`` vs ``unified_v2`` across
     ``TemporalAverage``, ``GlobalAverage``, ``SpatialAverage``, and
     ``AfferentCouplingTemporalAverage``.
   - Verifies ``classic_compat`` preserves ``Point`` semantics and zero-init first-window
     dilution, while ``unified_v2`` emits true complete-window midpoint averages matching
     manual exact window means over ``Raw`` / ``AfferentCoupling``.

4. **Gate 4 — Multi-Model ``ClassicCompat`` Float32 vs Python Float64 Characterization (§5.3):**
   - Representative 10-model matrix (``Linear``, ``Generic2dOscillator``, ``JansenRit``,
     ``MontbrioPazoRoxin``, ``WilsonCowan``, ``Kuramoto``, ``ReducedWongWang``,
     ``Epileptor``, ``ZerlautAdaptationFirstOrder``, ``KIonEx``) plus synthetic surface
     ``Simulator(backend="cpp")`` parity.

5. **Gate 5 — Distribution, ``TVB_CPP_PREGENERATED_DIR`` & CI Hygiene (§6.4):**
   - ``dfungen`` pre-generation of all 4 artifacts (27 models in ``models_gen.json``).
   - ``CMakeLists.txt`` and ``.github/workflows/cpp-hybrid.yml`` distribution gate checks.
   - In-process pure-Python no-extension fallback when ``_cpp_hybrid`` import fails.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend.ref import ReferenceBackend
from tvb.simulator.hybrid import NetworkSet, Subnetwork
from tvb.simulator.hybrid import coupling as hybrid_coupling
from tvb.simulator.hybrid.inter_projection import InterProjection
from tvb.simulator.hybrid.intra_projection import IntraProjection
from tvb.simulator.models import ModelsEnum
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip(
        "_cpp_hybrid.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp_hybrid.ir

from tvb.simulator.backend.cpp_hybrid import dfungen
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    _extract_sv_bounds,
    check_classic_cpp_support,
    lower_hybrid_network,
    run_hybrid_slice,
)


# ---------------------------------------------------------------------------
# Shared synthetic fixtures & helpers (fast, deterministic, zero disk I/O)
# ---------------------------------------------------------------------------

REG_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.50, 0.0, 0.30],
        [0.15, 0.55, 0.0],
    ],
    dtype=np.float64,
)
REG_DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)

# 5-ROI synthetic surface (6 cortical vertices + 2 unmapped subcortical ROIs).
SURF_WEIGHTS_5 = np.array(
    [
        [0.0, 0.45, 0.20, 0.35, 0.10],
        [0.30, 0.0, 0.50, 0.15, 0.25],
        [0.25, 0.40, 0.0, 0.30, 0.20],
        [0.40, 0.10, 0.35, 0.0, 0.45],
        [0.15, 0.35, 0.20, 0.50, 0.0],
    ],
    dtype=np.float64,
)
SURF_DELAY_STEPS_5 = np.array(
    [
        [0.0, 1.0, 3.0, 2.0, 4.0],
        [2.0, 0.0, 1.0, 3.0, 2.0],
        [3.0, 2.0, 0.0, 1.0, 4.0],
        [1.0, 4.0, 2.0, 0.0, 3.0],
        [4.0, 2.0, 3.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
SURF_LOCAL_DENSE_6 = np.array(
    [
        [0.0, 0.35, 0.15, 0.0, 0.10, 0.0],
        [0.20, 0.0, 0.0, 0.40, 0.0, 0.12],
        [0.25, 0.10, 0.0, 0.30, 0.18, 0.0],
        [0.0, 0.15, 0.45, 0.0, 0.0, 0.22],
        [0.14, 0.0, 0.28, 0.0, 0.0, 0.36],
        [0.08, 0.30, 0.0, 0.16, 0.24, 0.0],
    ],
    dtype=np.float64,
)
SURF_VERTEX_RM = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)


def _make_connectivity(
    weights=REG_WEIGHTS_3,
    delay_steps=REG_DELAY_STEPS_3,
    dt: float = 0.05,
    speed: float = 1.0,
) -> Connectivity:
    w = np.asarray(weights, dtype=np.float64).copy()
    d = np.asarray(delay_steps, dtype=np.float64).copy()
    n = int(w.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)], axis=1
    )
    conn = Connectivity(
        weights=w,
        tract_lengths=d * float(speed) * float(dt),
        speed=np.array([float(speed)]),
        centres=centres,
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _make_synthetic_cortex(conn: Connectivity, coupling_strength: float = 0.8) -> Cortex:
    """Build a 6-vertex synthetic Cortex with 2 unmapped subcortical ROIs."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.2],
            [0.5, 0.5, 1.0],
            [1.5, 0.5, 0.8],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [0, 1, 4],
            [1, 5, 4],
        ],
        dtype=np.int32,
    )
    surf = CorticalSurface(vertices=vertices, triangles=triangles)
    surf.configure()

    rm = RegionMapping(
        array_data=SURF_VERTEX_RM.copy(),
        connectivity=conn,
        surface=surf,
    )
    lc = LocalConnectivity(
        surface=surf,
        matrix=sp.csr_matrix(SURF_LOCAL_DENSE_6.copy()),
    )
    return Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([float(coupling_strength)], dtype=np.float64),
    )


def _assert_mt_state_equal(st_a, st_b, msg: str = "") -> None:
    """Assert two ``np.random.RandomState.get_state()`` 5-tuples match bit-for-bit."""
    assert st_a[0] == st_b[0] == "MT19937", msg
    np.testing.assert_array_equal(st_a[1], st_b[1], err_msg=f"{msg} key mismatch")
    assert int(st_a[2]) == int(st_b[2]), f"{msg} pos mismatch: {st_a[2]} != {st_b[2]}"
    assert int(st_a[3]) == int(st_b[3]), f"{msg} has_gauss mismatch: {st_a[3]} != {st_b[3]}"
    assert float(st_a[4]) == float(st_b[4]), (
        f"{msg} cached_gauss mismatch: {st_a[4]!r} != {st_b[4]!r}"
    )


def _make_g2d_ic(horizon: int, n_nodes: int = 3) -> np.ndarray:
    base_v = np.linspace(-0.85, -0.35, n_nodes, dtype=np.float64)
    base_w = np.linspace(0.35, 0.75, n_nodes, dtype=np.float64)
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_v + 0.03 * t
        ic[t, 1, :, 0] = base_w - 0.02 * t
    return ic.astype(np.float32).astype(np.float64)


def _make_mpr_ic(horizon: int, n_nodes: int = 3) -> np.ndarray:
    base_r = np.linspace(0.20, 0.45, n_nodes, dtype=np.float64)
    base_v = np.linspace(-0.90, -0.40, n_nodes, dtype=np.float64)
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_r + 0.015 * t
        ic[t, 1, :, 0] = base_v + 0.025 * t
    return ic.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------------------
# Gate 1: Classic Simulator Backend Selection, Diagnostics & Rejection Matrix
# ---------------------------------------------------------------------------


def test_gate1_default_simulator_attributes_and_ref_backend():
    sim = ClassicSimulator()
    assert sim.backend == "python"
    assert sim.scientific_profile == "classic_compat"
    assert sim.coupling_schedule == "once_per_step"
    assert sim.rng_mode == "numpy"
    assert isinstance(sim._ref_backend, ReferenceBackend)


@pytest.mark.parametrize("model_kind", ["Generic2dOscillator", "MontbrioPazoRoxin"])
def test_gate1_classic_cpp_vs_python_parity_and_diagnostics(model_kind):
    dt = 0.05 if model_kind == "Generic2dOscillator" else 0.01
    period = 5 * dt
    n_steps = 25
    sim_len = n_steps * dt

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 4

    ic = _make_g2d_ic(horizon) if model_kind == "Generic2dOscillator" else _make_mpr_ic(horizon)

    def _build(backend: str):
        conn = _make_connectivity(dt=dt)
        if model_kind == "Generic2dOscillator":
            model = models.Generic2dOscillator(variables_of_interest=("V", "W"))
            cfun = coupling.Linear(a=np.array([0.08]), b=np.array([0.0]))
        else:
            model = models.MontbrioPazoRoxin(variables_of_interest=("r", "V"))
            cfun = coupling.Linear(a=np.array([0.05]), b=np.array([0.0]))

        mons = [
            monitors.Raw(),
            monitors.TemporalAverage(period=period),
            monitors.GlobalAverage(period=period),
            monitors.SpatialAverage(period=period, spatial_mask=np.array([0, 0, 1])),
            monitors.AfferentCoupling(),
        ]
        return ClassicSimulator(
            connectivity=conn,
            model=model,
            coupling=cfun,
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=mons,
            initial_conditions=ic.copy(),
            simulation_length=sim_len,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")

    out_py = sim_py.run(n_steps=n_steps)
    out_cpp = sim_cpp.run(n_steps=n_steps)

    assert len(out_cpp) == len(out_py) == 5
    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(out_py, out_cpp)):
        np.testing.assert_allclose(
            t_cpp, t_py, rtol=1e-12, atol=1e-12,
            err_msg=f"{model_kind} monitor {mi} timestamp mismatch",
        )
        assert y_cpp.shape == y_py.shape
        assert np.all(np.isfinite(y_cpp))
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=5e-4, atol=5e-4,
            err_msg=f"{model_kind} monitor {mi} data mismatch",
        )

    diag_cpp = sim_cpp.last_run_diagnostics
    assert diag_cpp["requested_backend"] == "cpp"
    assert diag_cpp["executor"] == "cpp"
    assert diag_cpp["scientific_profile"] == "classic_compat"
    assert diag_cpp["coupling_schedule"] == "once_per_step"
    assert diag_cpp["state_precision"] == "float32"
    assert diag_cpp["rng"] == "none"
    assert isinstance(diag_cpp["isa"], str) and len(diag_cpp["isa"]) > 0
    assert diag_cpp["fallback_reason"] is None
    assert diag_cpp["unsupported_reasons"] == []

    diag_py = sim_py.last_run_diagnostics
    assert diag_py["requested_backend"] == "python"
    assert diag_py["executor"] == "python"
    assert diag_py["scientific_profile"] == "classic_compat"
    assert diag_py["coupling_schedule"] == "once_per_step"
    assert diag_py["state_precision"] == "float64"
    assert diag_py["fallback_reason"] is None


def test_gate1_auto_backend_selects_cpp_when_supported():
    dt = 0.05
    n_steps = 15
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = _make_g2d_ic(int(conn_probe.horizon))

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=5 * dt)],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_cpp = _build("cpp")
    sim_auto = _build("auto")

    supported, reasons = check_classic_cpp_support(sim_auto)
    assert supported is True
    assert reasons == []

    out_cpp = sim_cpp.run(n_steps=n_steps)
    out_auto = sim_auto.run(n_steps=n_steps)

    diag = sim_auto.last_run_diagnostics
    assert diag["requested_backend"] == "auto"
    assert diag["executor"] == "cpp"
    assert diag["state_precision"] == "float32"
    assert diag["fallback_reason"] is None
    assert diag["unsupported_reasons"] == []
    assert isinstance(diag["isa"], str) and len(diag["isa"]) > 0

    for (t_c, y_c), (t_a, y_a) in zip(out_cpp, out_auto):
        np.testing.assert_array_equal(t_a, t_c)
        np.testing.assert_array_equal(y_a, y_c)


# Custom user subclasses overriding hot-path methods (must be rejected by C++).
class _CustomLinearModel(models.Linear):
    def dfun(self, state_variables, coupling, local_coupling=0.0):
        return super().dfun(state_variables, coupling, local_coupling)


class _CustomLinearCoupling(coupling.Linear):
    def __call__(self, step, history):
        return super().__call__(step, history)


class _CustomRawMonitor(monitors.Raw):
    def record(self, step, state):
        return super().record(step, state)


class _CustomHeunIntegrator(integrators.HeunDeterministic):
    def scheme(self, X, dfun, coupling=0.0, local_coupling=0.0, stimulus=0.0):
        return super().scheme(
            X, dfun, coupling=coupling, local_coupling=local_coupling, stimulus=stimulus
        )


@pytest.mark.parametrize(
    "case_id",
    [
        "dopri5",
        "dop853",
        "vode",
        "custom_model_dfun",
        "custom_coupling_call",
        "custom_monitor_record",
        "custom_integrator_scheme",
        "unsupported_monitor_progress_logger",
        "presigmoidal_static_classic_compat",
        "per_stage_rk4",
    ],
)
def test_gate1_rejection_matrix_strict_cpp_and_auto_fallback(case_id):
    dt = 0.05
    n_steps = 4
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic_1 = np.full((horizon, 1, 3, 1), 0.25, dtype=np.float64)

    def _build_case(backend: str):
        conn = _make_connectivity(dt=dt)
        model = models.Linear(gamma=np.array([-0.5]))
        cfun = coupling.Linear(a=np.array([0.2]))
        integ = integrators.HeunDeterministic(dt=dt)
        mons = [monitors.Raw()]
        sched = "once_per_step"

        if case_id == "dopri5":
            integ = integrators.Dopri5(dt=dt)
        elif case_id == "dop853":
            integ = integrators.Dop853(dt=dt)
        elif case_id == "vode":
            integ = integrators.VODE(dt=dt)
        elif case_id == "custom_model_dfun":
            model = _CustomLinearModel(gamma=np.array([-0.5]))
        elif case_id == "custom_coupling_call":
            cfun = _CustomLinearCoupling(a=np.array([0.2]))
        elif case_id == "custom_monitor_record":
            mons = [_CustomRawMonitor()]
        elif case_id == "custom_integrator_scheme":
            integ = _CustomHeunIntegrator(dt=dt)
        elif case_id == "unsupported_monitor_progress_logger":
            mons = [monitors.Raw(), monitors.ProgressLogger(period=2 * dt)]
        elif case_id == "presigmoidal_static_classic_compat":
            cfun = coupling.PreSigmoidal(
                H=np.array([0.5]),
                Q=np.array([1.0]),
                G=np.array([1.0]),
                P=np.array([1.0]),
                theta=np.array([0.2]),
                dynamic=False,
            )
        elif case_id == "per_stage_rk4":
            integ = integrators.RungeKutta4thOrderDeterministic(dt=dt)
            sched = "per_stage"
        else:
            raise AssertionError(f"Unhandled case_id {case_id}")

        return ClassicSimulator(
            connectivity=conn,
            model=model,
            coupling=cfun,
            integrator=integ,
            monitors=mons,
            initial_conditions=ic_1.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
            scientific_profile="classic_compat",
            coupling_schedule=sched,
        ).configure()

    sim_cpp = _build_case("cpp")
    supported, reasons = check_classic_cpp_support(
        sim_cpp,
        profile=sim_cpp.scientific_profile,
        coupling_schedule=sim_cpp.coupling_schedule,
        rng_mode=sim_cpp.rng_mode,
    )
    assert supported is False, f"{case_id} should be reported unsupported"
    assert isinstance(reasons, list) and len(reasons) >= 1

    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=n_steps)

    if case_id == "per_stage_rk4":
        # Non-classic coupling_schedule='per_stage' must NEVER silently fall back
        # to the Python backend (which only implements once_per_step).
        sim_auto = _build_case("auto")
        with pytest.raises(NotImplementedError):
            sim_auto.run(n_steps=n_steps)
        return

    sim_py = _build_case("python")
    sim_auto = _build_case("auto")
    out_py = sim_py.run(n_steps=n_steps)
    out_auto = sim_auto.run(n_steps=n_steps)

    diag = sim_auto.last_run_diagnostics
    assert diag["requested_backend"] == "auto"
    assert diag["executor"] == "python"
    assert diag["state_precision"] == "float64"
    assert isinstance(diag["fallback_reason"], str) and len(diag["fallback_reason"]) > 0
    assert isinstance(diag["unsupported_reasons"], list) and len(diag["unsupported_reasons"]) >= 1

    # Raw output (index 0) must match Python reference identically.
    t_py, y_py = out_py[0]
    t_auto, y_auto = out_auto[0]
    np.testing.assert_allclose(t_auto, t_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_auto, y_py, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ntau", [0.0, 0.5], ids=["white", "coloured_ou"])
def test_gate1_stochastic_heun_additive_white_and_coloured_continuation(ntau):
    dt = 0.05
    n_part1 = 16
    n_part2 = 16
    seed = 202611

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = _make_g2d_ic(int(conn_probe.horizon))

    def _build(backend: str, rng_mode: str = "numpy"):
        nz = noise.Additive(
            nsig=np.array([0.02, 0.015]),
            ntau=float(ntau),
            random_stream=np.random.RandomState(seed),
        )
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunStochastic(dt=dt, noise=nz),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=4 * dt)],
            initial_conditions=ic.copy(),
            simulation_length=(n_part1 + n_part2) * dt,
            backend=backend,
            rng_mode=rng_mode,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp", rng_mode="numpy")

    # Part 1
    out1_py = sim_py.run(n_steps=n_part1)
    out1_cpp = sim_cpp.run(n_steps=n_part1)

    diag1 = sim_cpp.last_run_diagnostics
    assert diag1["executor"] == "cpp"
    assert diag1["rng"] == "numpy_mt19937"
    assert diag1["state_precision"] == "float32"

    for (t_py, y_py), (t_cpp, y_cpp) in zip(out1_py, out1_cpp):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y_cpp, y_py, rtol=5e-4, atol=5e-4)

    _assert_mt_state_equal(
        sim_cpp.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"Part 1 ntau={ntau}",
    )
    if ntau > 0.0:
        np.testing.assert_allclose(
            sim_cpp.integrator.noise._eta,
            sim_py.integrator.noise._eta,
            rtol=1e-12,
            atol=1e-12,
        )

    # Part 2 continuation directly on the same Simulator instances
    out2_py = sim_py.run(n_steps=n_part2)
    out2_cpp = sim_cpp.run(n_steps=n_part2)

    for (t_py, y_py), (t_cpp, y_cpp) in zip(out2_py, out2_cpp):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y_cpp, y_py, rtol=5e-4, atol=5e-4)

    _assert_mt_state_equal(
        sim_cpp.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"Part 2 ntau={ntau}",
    )

    # Also verify philox rng_mode executes and reports philox4x32 in diagnostics.
    sim_philox = _build("cpp", rng_mode="philox")
    out_ph = sim_philox.run(n_steps=n_part1)
    assert sim_philox.last_run_diagnostics["executor"] == "cpp"
    assert sim_philox.last_run_diagnostics["rng"] == "philox4x32"
    assert np.all(np.isfinite(out_ph[0][1]))


def test_gate1_streaming_yield_parity_and_early_break_continuation():
    dt = 0.05
    period = 5 * dt  # istep = 5
    n_total = 20
    n_early = 3

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic = _make_g2d_ic(horizon)

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            initial_conditions=ic.copy(),
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    # 1. Full yield-for-yield streaming comparison
    sim_py_full = _build("python")
    sim_cpp_full = _build("cpp")

    yields_py = list(sim_py_full(n_steps=n_total))
    yields_cpp = list(sim_cpp_full(n_steps=n_total))

    assert len(yields_cpp) == len(yields_py) == n_total
    assert sim_cpp_full.last_run_diagnostics["executor"] == "cpp"

    for step_i, (row_py, row_cpp) in enumerate(zip(yields_py, yields_cpp)):
        assert len(row_cpp) == len(row_py) == 2
        for mi, (item_py, item_cpp) in enumerate(zip(row_py, row_cpp)):
            if item_py is None:
                assert item_cpp is None, f"step {step_i} mon {mi}: expected None"
            else:
                assert item_cpp is not None, f"step {step_i} mon {mi}: expected tuple"
                t_py, arr_py = item_py
                t_cpp, arr_cpp = item_cpp
                assert np.isclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
                assert arr_cpp.shape == arr_py.shape
                np.testing.assert_allclose(arr_cpp, arr_py, rtol=5e-4, atol=5e-4)

    # 2. Early break after 3 yields commits exact state & allows seamless continuation
    # (Classic Python Simulator only writes current_step/current_state on loop exit,
    #  so compare against a Python Simulator run for exactly n_early steps.)
    sim_py_early = _build("python")
    sim_cpp_early_cpp = _build("cpp")
    sim_cpp_early_py = _build("cpp")
    init_step = int(sim_cpp_early_cpp.current_step)

    list(sim_py_early(n_steps=n_early))

    early_rows_cpp = []
    for idx, row in enumerate(sim_cpp_early_cpp(n_steps=n_total)):
        early_rows_cpp.append(row)
        if idx == n_early - 1:
            break

    early_rows_py_cont = []
    for idx, row in enumerate(sim_cpp_early_py(n_steps=n_total)):
        early_rows_py_cont.append(row)
        if idx == n_early - 1:
            break

    assert sim_cpp_early_cpp.current_step == init_step + n_early
    assert sim_cpp_early_cpp.current_step == sim_py_early.current_step
    np.testing.assert_allclose(
        sim_cpp_early_cpp.current_state, sim_py_early.current_state, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_cpp_early_cpp.history.buffer, sim_py_early.history.buffer, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_cpp_early_cpp.monitors[1]._stock,
        sim_py_early.monitors[1]._stock,
        rtol=5e-4,
        atol=5e-4,
    )

    # Continue remaining 17 steps on C++ and on Python
    rem_cpp = sim_cpp_early_cpp.run(n_steps=n_total - n_early)
    assert sim_cpp_early_cpp.last_run_diagnostics["executor"] == "cpp"
    assert sim_cpp_early_cpp.current_step == sim_cpp_full.current_step

    sim_cpp_early_py.backend = "python"
    rem_py = sim_cpp_early_py.run(n_steps=n_total - n_early)
    assert sim_cpp_early_py.last_run_diagnostics["executor"] == "python"
    assert sim_cpp_early_py.current_step == sim_cpp_full.current_step

    def _combine_stream_and_run(early_rows, rem_out):
        combined = []
        for mi in range(2):
            ts_early = [r[mi][0] for r in early_rows if r[mi] is not None]
            ys_early = [r[mi][1] for r in early_rows if r[mi] is not None]
            t_rem, y_rem = rem_out[mi]
            if ts_early:
                t_all = np.concatenate([np.asarray(ts_early, dtype=np.float64), t_rem])
                y_all = np.concatenate([np.stack(ys_early, axis=0), y_rem], axis=0)
            else:
                t_all, y_all = t_rem, y_rem
            combined.append((t_all, y_all))
        return combined

    def _collect_full(yields_list):
        out = []
        for mi in range(2):
            ts = np.asarray([r[mi][0] for r in yields_list if r[mi] is not None], dtype=np.float64)
            ys = np.stack([r[mi][1] for r in yields_list if r[mi] is not None], axis=0)
            out.append((ts, ys))
        return out

    full_cpp = _collect_full(yields_cpp)
    full_py = _collect_full(yields_py)
    comb_cpp = _combine_stream_and_run(early_rows_cpp, rem_cpp)
    comb_cpp_then_py = _combine_stream_and_run(early_rows_py_cont, rem_py)

    for mi in range(2):
        np.testing.assert_array_equal(comb_cpp[mi][0], full_cpp[mi][0])
        np.testing.assert_array_equal(comb_cpp[mi][1], full_cpp[mi][1])
        np.testing.assert_allclose(comb_cpp_then_py[mi][0], full_py[mi][0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(comb_cpp_then_py[mi][1], full_py[mi][1], rtol=5e-4, atol=5e-4)


def test_gate1_classic_cpp_h5_write_reload_continue_round_trip(tmp_path):
    dt = 0.0625
    period = 8 * dt  # istep = 8
    n_part1 = 13     # mid-window (13 % 8 == 5)
    n_part2 = 19
    n_total = n_part1 + n_part2  # 32 steps

    weights = np.array(
        [
            [0.125, 0.75, 0.25],
            [0.5, 0.0625, 0.375],
            [0.875, 0.25, 0.1875],
        ],
        dtype=np.float64,
    )
    delay_steps = np.array(
        [
            [0.0, 1.0, 4.0],
            [3.0, 0.0, 6.0],
            [5.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )

    conn_probe = _make_connectivity(weights, delay_steps, dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 7

    ic_main = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic_main[t, 0, :, 0] = np.array([0.2, -0.35, 0.6]) + 0.07 * t
    ic_decoy = np.full((horizon, 1, 3, 1), -9.5, dtype=np.float64)

    def _build_sim(ic_arr, backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(weights, delay_steps, dt),
            model=models.Linear(gamma=np.array([-0.45])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    sim_py_unsplit = _build_sim(ic_main, "python")
    py_unsplit_out = sim_py_unsplit.run(n_steps=n_total)

    sim_cpp_unsplit = _build_sim(ic_main, "cpp")
    cpp_unsplit_out = sim_cpp_unsplit.run(n_steps=n_total)
    assert sim_cpp_unsplit.last_run_diagnostics["executor"] == "cpp"

    # Part 1 via Simulator(backend="cpp").run()
    sim_a = _build_sim(ic_main, "cpp")
    part1_out = sim_a.run(n_steps=n_part1)
    assert sim_a.last_run_diagnostics["executor"] == "cpp"
    assert sim_a.current_step == (horizon - 1) + n_part1

    # Persist authoritative attributes using tvb_framework SimulationHistoryH5 schema
    h5_path = tmp_path / "m6_sim_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        monitor_names = []
        for idx, mon in enumerate(sim_a.monitors):
            h5f.create_dataset(f"monitor_stock_{idx + 1}", data=np.asarray(mon._stock))
            monitor_names.append(type(mon).__name__)
        h5f.attrs["monitor_names"] = json.dumps(monitor_names)

    # Fresh Simulator with decoy IC -> reload strictly from disk H5 -> continue Part 2
    sim_b = _build_sim(ic_decoy, "cpp")
    with h5py.File(h5_path, "r") as h5f:
        assert json.loads(h5f.attrs["monitor_names"]) == [type(m).__name__ for m in sim_b.monitors]
        sim_b.history.initialize(np.asarray(h5f["history"][()]))
        sim_b.current_step = int(h5f.attrs["current_step"])
        sim_b.current_state = np.asarray(h5f["current_state"][()]).copy()
        for idx, mon in enumerate(sim_b.monitors):
            mon._stock = np.asarray(h5f[f"monitor_stock_{idx + 1}"][()]).copy()

    part2_out = sim_b.run(n_steps=n_part2)
    assert sim_b.last_run_diagnostics["executor"] == "cpp"
    assert sim_b.current_step == sim_cpp_unsplit.current_step

    combined_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_out)
    ]

    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(cpp_unsplit_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_u, err_msg=f"H5 mon {mi} time mismatch vs unsplit C++")
        np.testing.assert_array_equal(y_c, y_u, err_msg=f"H5 mon {mi} data mismatch vs unsplit C++")
    np.testing.assert_array_equal(sim_b.current_state, sim_cpp_unsplit.current_state)
    np.testing.assert_array_equal(sim_b.history.buffer, sim_cpp_unsplit.history.buffer)
    np.testing.assert_array_equal(sim_b.monitors[1]._stock, sim_cpp_unsplit.monitors[1]._stock)

    for mi, ((t_py, y_py), (t_c, y_c)) in enumerate(zip(py_unsplit_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_py)
        np.testing.assert_allclose(y_c, y_py, rtol=3e-5, atol=3e-6)

    # Also test tvb_framework SimulationHistory/SimulationHistoryH5 if available
    try:
        from tvb.core.entities.file.simulator.simulation_history_h5 import (
            SimulationHistory,
            SimulationHistoryH5,
        )
    except ImportError:
        return

    fw_h5_path = str(tmp_path / "m6_sim_history_framework.h5")
    sim_hist_out = SimulationHistory()
    sim_hist_out.populate_from(sim_a)
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.store(sim_hist_out)

    sim_hist_in = SimulationHistory()
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.load_into(sim_hist_in)

    sim_c = _build_sim(ic_decoy, "cpp")
    sim_hist_in.fill_into(sim_c)
    part2_fw = sim_c.run(n_steps=n_part2)
    combined_fw = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_fw)
    ]
    for (t_u, y_u), (t_f, y_f) in zip(cpp_unsplit_out, combined_fw):
        np.testing.assert_array_equal(t_f, t_u)
        np.testing.assert_array_equal(y_f, y_u)


# ---------------------------------------------------------------------------
# Gate 2: PerStage vs OncePerStep Convergence Characterization (§5.3)
# ---------------------------------------------------------------------------


def test_gate2_per_stage_vs_once_per_step_analytic_expm():
    """(i) Smooth coupled analytic system dx/dt = A x via zero-delay Linear coupling."""
    gamma = -0.8
    a_cpl = 1.2
    W = np.array(
        [
            [0.0, 0.7, 0.2],
            [0.5, 0.0, 0.6],
            [0.3, 0.8, 0.0],
        ],
        dtype=np.float64,
    )
    A = gamma * np.eye(3, dtype=np.float64) + a_cpl * W
    x0 = np.array([1.0, -0.5, 0.75], dtype=np.float64)
    T = 1.0
    x_exact = scipy.linalg.expm(A * T) @ x0

    dts = [0.1, 0.05, 0.025]
    errs_per_stage = []
    errs_once = []

    for dt in dts:
        n_steps = int(round(T / dt))
        ic = x0.reshape(1, 1, 3, 1).copy()

        for schedule, err_list in (
            ("per_stage", errs_per_stage),
            ("once_per_step", errs_once),
        ):
            conn = _make_connectivity(
                weights=W,
                delay_steps=np.zeros((3, 3), dtype=np.float64),
                dt=dt,
            )
            sim = ClassicSimulator(
                connectivity=conn,
                model=models.Linear(gamma=np.array([gamma])),
                coupling=coupling.Linear(a=np.array([a_cpl]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                monitors=[monitors.Raw()],
                initial_conditions=ic.copy(),
                simulation_length=T,
                backend="cpp",
                coupling_schedule=schedule,
            ).configure()
            (_, y_arr), = sim.run(n_steps=n_steps)
            assert sim.last_run_diagnostics["executor"] == "cpp"
            assert sim.last_run_diagnostics["coupling_schedule"] == schedule
            x_end = y_arr[-1, 0, :, 0].astype(np.float64)
            err_list.append(float(np.linalg.norm(x_end - x_exact, ord=np.inf)))

    # PerStage: ~2nd-order convergence (error ratio >= 3.5x per 2x dt halving)
    ratio_ps_1 = errs_per_stage[0] / errs_per_stage[1]
    ratio_ps_2 = errs_per_stage[1] / errs_per_stage[2]
    assert ratio_ps_1 >= 3.5, f"PerStage ratio1={ratio_ps_1:.3f}, errs={errs_per_stage}"
    assert ratio_ps_2 >= 3.5, f"PerStage ratio2={ratio_ps_2:.3f}, errs={errs_per_stage}"

    # OncePerStep: ~1st-order convergence (~2x per halving)
    ratio_op_1 = errs_once[0] / errs_once[1]
    ratio_op_2 = errs_once[1] / errs_once[2]
    assert 1.7 <= ratio_op_1 <= 2.4, f"OncePerStep ratio1={ratio_op_1:.3f}, errs={errs_once}"
    assert 1.7 <= ratio_op_2 <= 2.4, f"OncePerStep ratio2={ratio_op_2:.3f}, errs={errs_once}"

    # PerStage is dramatically more accurate than OncePerStep at dt=0.025
    assert errs_per_stage[-1] * 10.0 < errs_once[-1], (
        f"Expected PerStage ({errs_per_stage[-1]:.3e}) << OncePerStep ({errs_once[-1]:.3e})"
    )


def _solve_delayed_linear_reference(
    W: np.ndarray,
    gamma: float,
    a_cpl: float,
    x0: np.ndarray,
    tau: float,
    T: float,
    dt_ref: float = 0.0025,
) -> np.ndarray:
    """Independent float64 fine-grid Heun DDE solver for x'(t) = gamma x(t) + a W x(t - tau)."""
    d = int(round(tau / dt_ref))
    n_steps = int(round(T / dt_ref))
    hist = np.empty((n_steps + 1, x0.size), dtype=np.float64)
    hist[0] = x0
    for k in range(n_steps):
        x_cur = hist[k]
        x_del_1 = hist[k - d] if (k - d) >= 0 else x0
        x_del_2 = hist[k + 1 - d] if (k + 1 - d) >= 0 else x0
        k1 = gamma * x_cur + a_cpl * (W @ x_del_1)
        xi = x_cur + dt_ref * k1
        k2 = gamma * xi + a_cpl * (W @ x_del_2)
        hist[k + 1] = x_cur + 0.5 * dt_ref * (k1 + k2)
    return hist[-1]


def test_gate2_per_stage_vs_once_per_step_fixed_physical_delay():
    """(ii) Integer-delay manufactured DDE at fixed physical delay tau = 0.2 ms."""
    gamma = -0.8
    a_cpl = 1.2
    tau = 0.2
    T = 1.0
    W = np.array(
        [
            [0.0, 0.7, 0.2],
            [0.5, 0.0, 0.6],
            [0.3, 0.8, 0.0],
        ],
        dtype=np.float64,
    )
    x0 = np.array([1.0, -0.5, 0.75], dtype=np.float64)
    x_ref = _solve_delayed_linear_reference(W, gamma, a_cpl, x0, tau=tau, T=T, dt_ref=0.0025)

    dts = [0.1, 0.05, 0.025]
    errs_per_stage = []
    errs_once = []

    for dt in dts:
        idelay = int(round(tau / dt))
        assert idelay in (2, 4, 8)
        n_steps = int(round(T / dt))
        delay_mat = np.where(W != 0.0, float(idelay), 0.0)
        horizon = idelay + 1
        ic = np.broadcast_to(x0.reshape(1, 1, 3, 1), (horizon, 1, 3, 1)).copy()

        for schedule, err_list in (
            ("per_stage", errs_per_stage),
            ("once_per_step", errs_once),
        ):
            conn = _make_connectivity(weights=W, delay_steps=delay_mat, dt=dt, speed=1.0)
            sim = ClassicSimulator(
                connectivity=conn,
                model=models.Linear(gamma=np.array([gamma])),
                coupling=coupling.Linear(a=np.array([a_cpl]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                monitors=[monitors.Raw()],
                initial_conditions=ic.copy(),
                simulation_length=T,
                backend="cpp",
                coupling_schedule=schedule,
            ).configure()
            (_, y_arr), = sim.run(n_steps=n_steps)
            assert sim.last_run_diagnostics["executor"] == "cpp"
            x_end = y_arr[-1, 0, :, 0].astype(np.float64)
            err_list.append(float(np.linalg.norm(x_end - x_ref, ord=np.inf)))

    # Both schedules converge monotonically under dt refinement at fixed physical delay.
    assert errs_per_stage[2] < errs_per_stage[1] < errs_per_stage[0], errs_per_stage
    assert errs_once[2] < errs_once[1] < errs_once[0], errs_once

    # PerStage achieves super-linear (~2nd-order) improvement and beats OncePerStep.
    assert errs_per_stage[0] / errs_per_stage[1] >= 3.0, errs_per_stage
    assert errs_per_stage[1] / errs_per_stage[2] >= 3.0, errs_per_stage
    assert errs_per_stage[-1] * 5.0 < errs_once[-1], (errs_per_stage, errs_once)


def test_gate2_per_stage_asymmetric_two_subnet_order_invariance_and_convergence():
    """(iii) Asymmetric single-rate 2-subnet (2-node A vs 1-node B) order-invariance & O(dt^2)."""
    gamma_a = -0.8
    gamma_b = -0.6
    W_aa = np.array([[0.0, 0.5], [0.4, 0.0]], dtype=np.float64)
    W_ab = np.array([[0.7], [0.3]], dtype=np.float64)  # B (1) -> A (2)
    W_ba = np.array([[0.6, 0.8]], dtype=np.float64)    # A (2) -> B (1)

    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = gamma_a * np.eye(2) + W_aa
    M[:2, 2:] = W_ab
    M[2:, :2] = W_ba
    M[2, 2] = gamma_b

    xA0 = np.array([1.0, -0.5], dtype=np.float64)
    xB0 = np.array([0.75], dtype=np.float64)
    x0_all = np.concatenate([xA0, xB0])
    T = 1.0
    x_exact = scipy.linalg.expm(M * T) @ x0_all

    def _build_two_subnet(dt: float, reverse_order: bool):
        model_a = models.Linear(gamma=np.array([gamma_a]))
        model_a.configure()
        model_b = models.Linear(gamma=np.array([gamma_b]))
        model_b.configure()

        cfun_lin = lambda: hybrid_coupling.Linear(a=np.array([1.0]), b=np.array([0.0]))
        intra_a = IntraProjection(
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(W_aa),
            lengths=sp.csr_matrix(np.zeros_like(W_aa)),
            cv=1.0,
            dt=dt,
            cfun=cfun_lin(),
        )
        sn_a = Subnetwork(
            name="A",
            model=model_a,
            nnodes=2,
            node_indices=np.array([0, 1], dtype=np.int64),
            scheme=integrators.HeunDeterministic(dt=dt),
            projections=[intra_a],
        )
        sn_b = Subnetwork(
            name="B",
            model=model_b,
            nnodes=1,
            node_indices=np.array([2], dtype=np.int64),
            scheme=integrators.HeunDeterministic(dt=dt),
            projections=[],
        )
        inter_ab = InterProjection(
            source=sn_b,
            target=sn_a,
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(W_ab),
            lengths=sp.csr_matrix(np.zeros_like(W_ab)),
            cv=1.0,
            dt=dt,
            cfun=cfun_lin(),
        )
        inter_ba = InterProjection(
            source=sn_a,
            target=sn_b,
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(W_ba),
            lengths=sp.csr_matrix(np.zeros_like(W_ba)),
            cv=1.0,
            dt=dt,
            cfun=cfun_lin(),
        )

        if not reverse_order:
            ns = NetworkSet(subnets=[sn_a, sn_b], projections=[inter_ab, inter_ba])
            init_states = [xA0.reshape(1, 2, 1), xB0.reshape(1, 1, 1)]
        else:
            ns = NetworkSet(subnets=[sn_b, sn_a], projections=[inter_ba, inter_ab])
            init_states = [xB0.reshape(1, 1, 1), xA0.reshape(1, 2, 1)]
        ns.configure()
        return ns, init_states

    dts = [0.1, 0.05, 0.025]
    errs_ps = []
    errs_once = []

    for dt in dts:
        n_steps = int(round(T / dt))
        ns_ab, init_ab = _build_two_subnet(dt, reverse_order=False)
        ns_ba, init_ba = _build_two_subnet(dt, reverse_order=True)

        out_ab_ps = run_hybrid_slice(
            ns_ab,
            nstep=n_steps,
            initial_states=init_ab,
            coupling_schedule=ir.CouplingStageMode.PerStage,
        )
        out_ba_ps = run_hybrid_slice(
            ns_ba,
            nstep=n_steps,
            initial_states=init_ba,
            coupling_schedule=ir.CouplingStageMode.PerStage,
        )
        out_ab_once = run_hybrid_slice(
            ns_ab,
            nstep=n_steps,
            initial_states=init_ab,
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
        )

        # Reassemble [A(0,1), B(2)] in canonical order
        end_ab_ps = np.concatenate(
            [out_ab_ps[0][1][-1, 0, :, 0], out_ab_ps[1][1][-1, 0, :, 0]]
        ).astype(np.float64)
        end_ba_ps = np.concatenate(
            [out_ba_ps[1][1][-1, 0, :, 0], out_ba_ps[0][1][-1, 0, :, 0]]
        ).astype(np.float64)
        end_ab_once = np.concatenate(
            [out_ab_once[0][1][-1, 0, :, 0], out_ab_once[1][1][-1, 0, :, 0]]
        ).astype(np.float64)

        # PerStage must be subnet-order invariant within float32 rounding.
        np.testing.assert_allclose(
            end_ab_ps,
            end_ba_ps,
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"PerStage subnet order mismatch at dt={dt}",
        )

        errs_ps.append(float(np.linalg.norm(end_ab_ps - x_exact, ord=np.inf)))
        errs_once.append(float(np.linalg.norm(end_ab_once - x_exact, ord=np.inf)))

    assert errs_ps[0] / errs_ps[1] >= 3.5, f"PerStage 2-subnet errs={errs_ps}"
    assert errs_ps[1] / errs_ps[2] >= 3.5, f"PerStage 2-subnet errs={errs_ps}"
    assert 1.7 <= (errs_once[0] / errs_once[1]) <= 2.4, f"OncePerStep errs={errs_once}"
    assert 1.7 <= (errs_once[1] / errs_once[2]) <= 2.4, f"OncePerStep errs={errs_once}"
    assert errs_ps[-1] * 10.0 < errs_once[-1], (errs_ps, errs_once)


def test_gate2_multirate_per_stage_rejected():
    """(iv) Multi-rate PerStage (K_j > 1) must be explicitly rejected."""
    dt_fast = 0.05
    dt_slow = 0.1

    m_fast = models.Linear(gamma=np.array([-0.5]))
    m_fast.configure()
    m_slow = models.Linear(gamma=np.array([-0.4]))
    m_slow.configure()

    sn_fast = Subnetwork(
        name="fast",
        model=m_fast,
        nnodes=2,
        node_indices=np.array([0, 1], dtype=np.int64),
        scheme=integrators.HeunDeterministic(dt=dt_fast),
        projections=[],
    )
    sn_slow = Subnetwork(
        name="slow",
        model=m_slow,
        nnodes=1,
        node_indices=np.array([2], dtype=np.int64),
        scheme=integrators.HeunDeterministic(dt=dt_slow),
        projections=[],
    )
    inter = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0], dtype=np.int64),
        target_cvar=np.array([0], dtype=np.int64),
        weights=sp.csr_matrix(np.array([[0.3, 0.4]], dtype=np.float64)),
        lengths=sp.csr_matrix(np.zeros((1, 2), dtype=np.float64)),
        cv=1.0,
        dt=dt_fast,
        cfun=hybrid_coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
    )
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[inter])
    ns.configure()

    net_spec, _ = lower_hybrid_network(
        ns, coupling_schedule=ir.CouplingStageMode.PerStage
    )
    with pytest.raises((ValueError, RuntimeError)):
        ir.compile_network(net_spec)


# ---------------------------------------------------------------------------
# Gate 3: Migrated Complete-Window (unified_v2) vs ClassicCompat (§5.2)
# ---------------------------------------------------------------------------


def test_gate3_unified_v2_complete_window_vs_classic_compat():
    dt = 0.0625
    istep = 8
    period = istep * dt  # 0.5 ms
    n_steps = 24         # 3 complete windows of 8 steps

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 4  # init_step = 3 => 3 % 8 != 0 (exposes ClassicZeroInitWindow dilution!)

    ic = _make_g2d_ic(horizon)
    spatial_mask = np.array([0, 0, 1])

    def _build(backend: str, profile: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.12])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[
                monitors.Raw(),
                monitors.TemporalAverage(period=period),
                monitors.GlobalAverage(period=period),
                monitors.SpatialAverage(period=period, spatial_mask=spatial_mask.copy()),
                monitors.AfferentCoupling(),
                monitors.AfferentCouplingTemporalAverage(period=period),
            ],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
            scientific_profile=profile,
        ).configure()

    sim_py = _build("python", "classic_compat")
    sim_classic = _build("cpp", "classic_compat")
    sim_v2 = _build("cpp", "unified_v2")
    init_step = int(sim_classic.current_step)
    assert init_step == horizon - 1 == 3

    out_py = sim_py.run(n_steps=n_steps)
    out_classic = sim_classic.run(n_steps=n_steps)
    out_v2 = sim_v2.run(n_steps=n_steps)

    # Diagnostics independently report active scientific_profile
    assert sim_classic.last_run_diagnostics["executor"] == "cpp"
    assert sim_classic.last_run_diagnostics["scientific_profile"] == "classic_compat"
    assert sim_v2.last_run_diagnostics["executor"] == "cpp"
    assert sim_v2.last_run_diagnostics["scientific_profile"] == "unified_v2"

    # 1. classic_compat matches Python classic Simulator across all 6 monitors
    for mi, ((t_py, y_py), (t_cc, y_cc)) in enumerate(zip(out_py, out_classic)):
        np.testing.assert_allclose(t_cc, t_py, rtol=1e-12, atol=1e-12)
        assert y_cc.shape == y_py.shape
        np.testing.assert_allclose(
            y_cc, y_py, rtol=5e-4, atol=5e-4,
            err_msg=f"classic_compat monitor {mi} mismatch vs Python",
        )

    # Verify classic_compat GlobalAverage & SpatialAverage use Point semantics
    # Emissions at m_step = 8, 16, 24 (Raw indices 4, 12, 20 since Raw starts at m_step=4)
    _, raw_cc = out_classic[0]
    t_tavg_cc, y_tavg_cc = out_classic[1]
    t_gavg_cc, y_gavg_cc = out_classic[2]
    t_savg_cc, y_savg_cc = out_classic[3]

    expected_point_steps = np.array([8, 16, 24], dtype=np.float64)
    np.testing.assert_allclose(t_gavg_cc, expected_point_steps * dt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_savg_cc, expected_point_steps * dt, rtol=1e-12, atol=1e-12)
    point_raw_indices = [8 - init_step - 1, 16 - init_step - 1, 24 - init_step - 1]
    expected_gavg_point = raw_cc[point_raw_indices].mean(axis=2, keepdims=True)
    np.testing.assert_allclose(y_gavg_cc, expected_gavg_point, rtol=1e-5, atol=1e-5)

    # Verify classic_compat TemporalAverage exhibits ClassicZeroInitWindow dilution on window 0:
    # _stock slots [0,1,2] stay 0.0; slots [3..7] hold raw_cc[0..4] (5 samples / 8).
    expected_first_tavg_cc = raw_cc[:5].sum(axis=0) / float(istep)
    np.testing.assert_allclose(y_tavg_cc[0], expected_first_tavg_cc, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        t_tavg_cc, (expected_point_steps - 0.5 * istep) * dt, rtol=1e-12, atol=1e-12
    )

    # 2. unified_v2 emits true complete-window averages at midpoint timestamps (t_start + t_end) / 2
    _, raw_v2 = out_v2[0]
    t_tavg_v2, y_tavg_v2 = out_v2[1]
    t_gavg_v2, y_gavg_v2 = out_v2[2]
    t_savg_v2, y_savg_v2 = out_v2[3]
    _, aff_v2 = out_v2[4]
    t_actavg_v2, y_actavg_v2 = out_v2[5]

    assert raw_v2.shape[0] == n_steps
    assert aff_v2.shape[0] == n_steps

    n_windows = n_steps // istep
    assert n_windows == 3
    expected_v2_midpoints = np.array(
        [
            0.5 * ((init_step + k * istep) * dt + (init_step + (k + 1) * istep) * dt)
            for k in range(n_windows)
        ],
        dtype=np.float64,
    )

    for name, ts in (
        ("TemporalAverage", t_tavg_v2),
        ("GlobalAverage", t_gavg_v2),
        ("SpatialAverage", t_savg_v2),
        ("AfferentCouplingTemporalAverage", t_actavg_v2),
    ):
        np.testing.assert_allclose(
            ts,
            expected_v2_midpoints,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"unified_v2 {name} midpoint timestamps mismatch",
        )

    # Exact manual window averages over Raw / AfferentCoupling (NO zero-init dilution!)
    manual_tavg = np.stack(
        [raw_v2[k * istep : (k + 1) * istep].mean(axis=0) for k in range(n_windows)],
        axis=0,
    )
    manual_gavg = manual_tavg.mean(axis=2, keepdims=True)
    manual_savg = np.stack(
        [
            manual_tavg[:, :, [0, 1], :].mean(axis=2),
            manual_tavg[:, :, 2, :],
        ],
        axis=2,
    )
    manual_actavg = np.stack(
        [aff_v2[k * istep : (k + 1) * istep].mean(axis=0) for k in range(n_windows)],
        axis=0,
    )

    np.testing.assert_allclose(y_tavg_v2, manual_tavg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_gavg_v2, manual_gavg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_savg_v2, manual_savg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_actavg_v2, manual_actavg, rtol=1e-5, atol=1e-5)

    # Confirm unified_v2 window 0 is genuinely free of classic_compat's zero-init dilution
    assert np.max(np.abs(y_tavg_v2[0] - y_tavg_cc[0])) > 1e-2


# ---------------------------------------------------------------------------
# Gate 4: Multi-Model ClassicCompat Float32 vs Python Float64 (§5.3)
# ---------------------------------------------------------------------------

# (model_name, dt, coupling_a, rtol, atol)
_GATE4_MODEL_MATRIX = [
    ("Linear", 0.05, 0.05, 2e-4, 2e-4),
    ("Generic2dOscillator", 0.05, 0.05, 5e-4, 2e-4),
    ("JansenRit", 0.02, 0.02, 2e-3, 1e-3),
    ("MontbrioPazoRoxin", 0.01, 0.02, 2e-3, 2e-4),
    ("WilsonCowan", 0.05, 0.05, 5e-4, 2e-4),
    ("Kuramoto", 0.05, 0.05, 5e-4, 2e-4),
    ("ReducedWongWang", 0.05, 0.05, 5e-4, 2e-4),
    ("Epileptor", 0.02, 0.05, 2e-3, 5e-4),
    ("ZerlautAdaptationFirstOrder", 0.05, 0.05, 2e-3, 2e-4),
    ("KIonEx", 0.005, 0.01, 2e-3, 1e-3),
]

_GATE4_INTERIOR_OVERRIDES = {
    "JansenRit": {"y0": 0.12, "y1": 12.0, "y2": 8.0, "y3": 0.4, "y4": 2.5, "y5": 6.0},
    "Epileptor": {"x1": -1.1, "y1": -4.0, "z": 3.2, "x2": -0.6, "y2": 0.5, "g": -0.1},
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025, "I": 0.035, "W_e": 25.0, "W_i": 5.0, "ou_drift": 0.02,
    },
    "KIonEx": {"x": 0.35, "V": -58.0, "n": 0.35, "DKi": -3.5, "Kg": -11.0},
}


def _make_model_interior_ic(model, horizon: int, n_nodes: int = 3) -> np.ndarray:
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _GATE4_INTERIOR_OVERRIDES.get(name, {})

    x0 = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.12, 0.04)
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            base = 0.5 * (lo_r + hi_r)
            span = 0.2 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                frac = ((ni + 1) / (n_nodes + 1) - 0.5) + 0.25 * (
                    (mi + 1) / (n_modes + 1) - 0.5
                )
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
                    val = min(val, float(sv_hi[si]) - 0.05)
                x0[si, ni, mi] = val

    x0_f32 = x0.astype(np.float32).astype(np.float64)
    ic = np.empty((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    for t in range(horizon):
        ic[t] = (x0_f32.astype(np.float32) * np.float32(1.0 + 0.01 * t)).astype(np.float64)
    return ic


@pytest.mark.parametrize(
    "model_name,dt,coupling_a,rtol,atol",
    _GATE4_MODEL_MATRIX,
    ids=[row[0] for row in _GATE4_MODEL_MATRIX],
)
def test_gate4_multimodel_classic_compat_float32_vs_python_float64(
    model_name, dt, coupling_a, rtol, atol
):
    n_steps = 20
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    model_cls = ModelsEnum(model_name).get_class()
    m_probe = model_cls()
    m_probe.configure()
    ic = _make_model_interior_ic(m_probe, horizon=horizon, n_nodes=3)

    def _build(backend: str):
        m = model_cls()
        m.configure()
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=m,
            coupling=coupling.Linear(a=np.array([coupling_a]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw()],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
            scientific_profile="classic_compat",
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")

    (t_py, y_py), = sim_py.run(n_steps=n_steps)
    (t_cpp, y_cpp), = sim_cpp.run(n_steps=n_steps)

    diag = sim_cpp.last_run_diagnostics
    assert diag["executor"] == "cpp"
    assert diag["state_precision"] == "float32"
    assert diag["scientific_profile"] == "classic_compat"

    assert y_cpp.shape == y_py.shape
    assert np.all(np.isfinite(y_py)), f"{model_name}: Python non-finite"
    assert np.all(np.isfinite(y_cpp)), f"{model_name}: C++ non-finite"
    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)

    # Check each observable VOI channel separately against its declared budget.
    for voi_idx in range(y_py.shape[1]):
        np.testing.assert_allclose(
            y_cpp[:, voi_idx],
            y_py[:, voi_idx],
            rtol=rtol,
            atol=atol,
            err_msg=f"{model_name} VOI {voi_idx} exceeded short-run float32 budget",
        )


def test_gate4_surface_classic_simulator_cpp_parity():
    """Surface ClassicSimulator(backend='cpp') parity on synthetic Cortex with subcortical ROIs."""
    dt = 0.05
    period = 5 * dt
    n_steps = 25

    conn_probe = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    rng = np.random.RandomState(2026)
    base_v = np.array([-0.42, 0.31, -0.18, 0.44, 0.09, -0.35, 0.22, -0.27])
    base_w = np.array([0.12, 0.45, 0.28, 0.09, 0.51, 0.19, 0.33, 0.41])
    base_z = np.array([-0.15, 0.18, -0.04, 0.24, -0.21, 0.11, 0.08, -0.13])
    ic = np.zeros((horizon, 3, 8, 1), dtype=np.float64)
    for t in range(horizon):
        drift = 0.03 * (t - horizon // 2)
        ic[t, 0, :, 0] = base_v + drift + rng.uniform(-0.02, 0.02, size=8)
        ic[t, 1, :, 0] = base_w + 0.5 * drift + rng.uniform(-0.02, 0.02, size=8)
        ic[t, 2, :, 0] = base_z - 0.3 * drift + rng.uniform(-0.02, 0.02, size=8)

    def _build(backend: str):
        conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
        cortex = _make_synthetic_cortex(conn, coupling_strength=1.1)
        model = models.LarterBreakspear(
            C=np.array([0.25]),
            aee=np.array([0.5]),
            variables_of_interest=("V", "W", "Z"),
        )
        return ClassicSimulator(
            connectivity=conn,
            surface=cortex,
            model=model,
            coupling=coupling.Linear(a=np.array([0.35]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")

    out_py = sim_py.run(n_steps=n_steps)
    out_cpp = sim_cpp.run(n_steps=n_steps)

    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    assert sim_cpp.last_run_diagnostics["state_precision"] == "float32"

    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(out_py, out_cpp)):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        assert y_cpp.shape == y_py.shape
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=3e-4, atol=3e-4, err_msg=f"Surface monitor {mi} mismatch"
        )

    assert sim_cpp.current_step == sim_py.current_step
    np.testing.assert_allclose(sim_cpp.current_state, sim_py.current_state, rtol=3e-4, atol=3e-4)
    np.testing.assert_allclose(sim_cpp.history.buffer, sim_py.history.buffer, rtol=3e-4, atol=3e-4)


# ---------------------------------------------------------------------------
# Gate 5: Distribution, TVB_CPP_PREGENERATED_DIR & CI Hygiene (§6.4)
# ---------------------------------------------------------------------------


def test_gate5_dfungen_pregeneration_emits_all_four_artifacts(tmp_path):
    gen_cpp = tmp_path / "models_gen.cpp"
    gen_hpp = tmp_path / "models_kernels_gen.hpp"
    gen_meta_cpp = tmp_path / "models_meta_gen.cpp"
    gen_json = tmp_path / "models_gen.json"

    rc = dfungen._main(
        [
            "--emit", str(gen_cpp),
            "--emit-kernels", str(gen_hpp),
            "--emit-meta-cpp", str(gen_meta_cpp),
            "--meta", str(gen_json),
            "--entry-name", "cph_builtin_dfun",
            "--strict",
            "--only-supported",
        ]
    )
    assert rc == 0

    for artifact in (gen_cpp, gen_hpp, gen_meta_cpp, gen_json):
        assert artifact.is_file() and artifact.stat().st_size > 0, (
            f"Missing or empty pregenerated artifact: {artifact.name}"
        )

    meta = json.loads(gen_json.read_text(encoding="utf-8"))
    assert isinstance(meta, dict)
    assert len(meta) == 27, f"Expected 27 generated models, got {len(meta)}"
    ids = sorted(int(entry["mid"]) for entry in meta.values())
    assert ids == list(range(100, 127)), ids

    builtin_table = _cpp_hybrid.generic_model_table()
    assert set(meta.keys()) == set(builtin_table.keys())

    cpp_txt = gen_cpp.read_text(encoding="utf-8")
    hpp_txt = gen_hpp.read_text(encoding="utf-8")
    meta_cpp_txt = gen_meta_cpp.read_text(encoding="utf-8")
    assert "cph_builtin_dfun" in cpp_txt
    assert "namespace cph::gen" in hpp_txt
    assert "MontbrioPazoRoxin" in meta_cpp_txt
    assert "Generic2dOscillator" in meta_cpp_txt


def test_gate5_cmake_and_ci_distribution_hygiene():
    # Resolve tvb_library/CMakeLists.txt and repo-root .github/workflows/cpp-hybrid.yml.
    # Gracefully skip if running from an installed wheel outside a source checkout.
    here = Path(__file__).resolve()
    tvb_lib_dir = None
    for parent in here.parents:
        if (parent / "CMakeLists.txt").is_file() and (parent / "pyproject.toml").is_file():
            tvb_lib_dir = parent
            break
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    cmake_txt = (tvb_lib_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "TVB_CPP_PREGENERATED_DIR" in cmake_txt
    assert "models_gen.cpp" in cmake_txt
    assert "models_kernels_gen.hpp" in cmake_txt
    assert "models_meta_gen.cpp" in cmake_txt
    assert "TVB_CPP_BUILD_EXTENSION" in cmake_txt
    assert 'SKBUILD_STATE STREQUAL "editable"' in cmake_txt
    assert "TVB_CPP_NATIVE_ARCH" in cmake_txt
    assert "cph_unit_tests" in cmake_txt
    assert "cph_ir_unit_tests" in cmake_txt

    workflow_path = tvb_lib_dir.parent / ".github" / "workflows" / "cpp-hybrid.yml"
    if not workflow_path.is_file():
        pytest.skip("CI workflow .github/workflows/cpp-hybrid.yml not present outside git repo")

    wf_txt = workflow_path.read_text(encoding="utf-8")
    required_jobs = (
        "build-test",
        "wasm32-smoke",
        "sdist-pregen-wheel",
        "pure-python-no-ext",
        "build_sdist",
        "build_wheels",
    )

    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        yaml = None

    if yaml is not None:
        doc = yaml.safe_load(wf_txt)
        assert isinstance(doc, dict) and "jobs" in doc
        for job in required_jobs:
            assert job in doc["jobs"], f"Missing required CI job {job!r} in cpp-hybrid.yml"
    else:
        for job in required_jobs:
            assert re.search(rf"(?m)^  {re.escape(job)}:\s*$", wf_txt), (
                f"Missing required CI job header {job!r} in cpp-hybrid.yml"
            )

    assert "test_cpp_hybrid_m6_classic_and_dist.py" in wf_txt
    assert "cph_ir_unit_tests.js" in wf_txt
    assert "TVB_CPP_PREGENERATED_DIR" in wf_txt
    assert "TVB_CPP_BUILD_EXTENSION=OFF" in wf_txt


def test_gate5_pure_python_fallback_when_extension_missing(monkeypatch):
    """Simulate a pure-Python install without _cpp_hybrid via sys.modules monkeypatch."""
    dt = 0.05
    n_steps = 8
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = _make_g2d_ic(int(conn_probe.horizon))

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw()],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    (t_py, y_py), = sim_py.run(n_steps=n_steps)

    # Force ImportError for _cpp_hybrid / ir_adapters / cpp_hybrid package imports
    for mod_name in (
        "tvb.simulator.backend.cpp_hybrid._cpp_hybrid",
        "tvb.simulator.backend.cpp_hybrid.ir_adapters",
        "tvb.simulator.backend.cpp_hybrid",
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)

    sim_auto = _build("auto")
    (t_auto, y_auto), = sim_auto.run(n_steps=n_steps)
    np.testing.assert_allclose(t_auto, t_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_auto, y_py, rtol=1e-12, atol=1e-12)

    diag = sim_auto.last_run_diagnostics
    assert diag["requested_backend"] == "auto"
    assert diag["executor"] == "python"
    assert diag["state_precision"] == "float64"
    assert isinstance(diag["fallback_reason"], str) and len(diag["fallback_reason"]) > 0
    assert isinstance(diag["unsupported_reasons"], list) and len(diag["unsupported_reasons"]) >= 1

    sim_cpp = _build("cpp")
    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=n_steps)
