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

"""Regression test suite for Round-1 review findings (``review_r1_sol.md`` & ``review_r1_carbon.md``).

Fast, deterministic, self-contained verification covering:
  - R1-B1 / R1-B9: ``dfungen.py`` pure-NumPy isolated execution (zero scipy/numba/six/mako/
    networkx/h5py) emitting 27 models with zero ``#include <complex>`` or ``std::complex``.
  - R1-B3: ``ReducedSetFitzHughNagumo`` (non-default ``mu`` and ``number_of_modes=5``) &
    cortical surface ``NetworkSet`` v1 refusal and v2 parity.
  - R1-B4 / R1-G5: ``UnifiedV2`` delayed-horizon window averages, emitting & non-emitting
    split continuations across ``TemporalAverage``/``GlobalAverage``/``SpatialAverage``/
    ``Projection``/``EEG``/``MEG``, ``EEG(reference='average')`` usable-mask denominator &
    unusable-electrode rejection, and ``float64`` vs ``float32`` output dtypes.
  - R1-B5 / Sol-B3: Philox white ``obsnoise`` & coloured OU continuations plus
    ``last_run_diagnostics`` keys (``obsnoise_rng_modes``, ``cpp_executor_supported``).
  - R1-B6 / R1-T3: v2 ``SweepResult.features(...)`` with ``retain_traces=False`` and
    ``ReducedSetFitzHughNagumo`` ``mu`` sweeps across ``number_of_modes in {3, 5}``.
  - R1-B7: Structural sweep parameter rejection (``Hopfield.dynamic``) and resolvable
    ``NetworkSet.available_sweep_params()`` coupling aliases.
  - Sol-B1 / R1-B8: ``_sweep_v2`` per-row ``noise_seeds``, ``ctavg``, multi-subnet
    per-subnet ``online_features``, ZOH master-grid length, ``progress``, callable
    feature gating, ``_run_network_v2`` split outputs & ZOH ``monitors=None``, and
    ``HybridLegacy`` ``EEG``/``MEG``/``iEEG`` vs bare ``Projection`` timestamps.
  - Sol-B2 / R1-B13 / Sol-A2: ``check_classic_cpp_support`` hardening (``Additive.white``,
    ``StimuliRegion.configure_time``, ``Simulator.integrate_next_step``, shared
    ``RandomState`` identity, post-configure ``model.cvar`` mutation, unconfigured
    ``Raw``, bad Zerlaut 2D ``P_e``, incompatible coupling broadcast, and
    ``cpp_executor_supported() == False`` fallback).
  - Sol-B8: Classic ``sim.history.buffer`` parity across all slots when zero-weight
    long-delay edges set ``horizon > max_active_idelay + 1``.
  - Sol-B4 / R1-B10: Removed ``SubnetSpec.custom_generic_fn``, concurrent thread
    ``BusyGuard``, owning ``SweepRunner.result()``, and ``BwMon`` failure rollback +
    terminal-error latch + recovery via ``restore()``.
  - Sol-B5 / R1-B11: ``SweepCheckpoint`` experiment-identity rejection (discrete drive,
    OU ``init_eta``, seed) and ``IrCheckpoint`` discrete-stimulus continuation with
    ``stim_t0=0.0`` + ``discrete_step_offset``.
  - R1-T1 / R1-T3 / R1-B12: Multi-second stiff/precision-island model regime invariants,
    4 remaining non-LC surface models, ``MixtureOfGammas(a=200)`` + ``FirstOrderVolterra``
    all 3 discriminant branches + ``x < 0`` guard, and extreme-range ``compute_order_stats``.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.projections import (
    ProjectionMatrix,
    ProjectionSurfaceEEG,
    ProjectionSurfaceMEG,
    ProjectionSurfaceSEEG,
)
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsInternal, SensorsMEG
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.hybrid import (
    InterProjection,
    IntraProjection,
    LocalConnectivityProjection,
    NetworkSet,
    Simulator as HybridSimulator,
    Subnetwork,
    coupling as hybrid_coupling,
)
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip(
        "_cpp_hybrid.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp_hybrid.ir

from tvb.simulator.backend.cpp_hybrid import (
    CppHybridBackend,
    dfungen,
    features as cph_features,
)
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    _extract_sv_bounds,
    check_classic_cpp_support,
    run_hybrid_slice,
    run_ir_sweep_result,
)


# ---------------------------------------------------------------------------
# Deterministic synthetic fixtures (zero disk I/O)
# ---------------------------------------------------------------------------

ASYM_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.30, 0.0, 0.35],
        [0.15, 0.40, 0.0],
    ],
    dtype=np.float64,
)

DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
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

SURF_VERTEX_RM_3 = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)

_GAIN_EEG_4x3 = np.array(
    [
        [1.0, -0.4, 0.7],
        [0.3, 0.8, -0.5],
        [-0.6, 0.5, 0.9],
        [0.2, -0.7, 0.4],
    ],
    dtype=np.float64,
)

_GAIN_MEG_3x3 = np.array(
    [
        [0.6, -0.2, 0.8],
        [-0.5, 0.9, 0.1],
        [0.3, 0.4, -0.7],
    ],
    dtype=np.float64,
)

_GAIN_PROJ_2x3 = np.array(
    [
        [0.9, -0.3, 0.5],
        [-0.4, 0.7, 0.2],
    ],
    dtype=np.float64,
)

_INTERIOR_STATE_OVERRIDES = {
    "KIonEx": {
        "x": 0.35,
        "V": -58.0,
        "n": 0.35,
        "DKi": -3.5,
        "Kg": -11.0,
    },
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025,
        "I": 0.035,
        "W_e": 25.0,
        "W_i": 5.0,
        "ou_drift": 0.02,
    },
    "ZerlautAdaptationSecondOrder": {
        "E": 0.025,
        "I": 0.035,
        "C_ee": 1.5e-4,
        "C_ei": 4.0e-5,
        "C_ii": 1.5e-4,
        "W_e": 25.0,
        "W_i": 5.0,
        "ou_drift": 0.02,
    },
    "CerebellarMF": {
        "GrC": 500.0,
        "GoC": 5000.0,
        "MLI": 15000.0,
        "PC": 38000.0,
        "noise": 0.0,
    },
    "JansenRit": {
        "y0": 0.12,
        "y1": 12.0,
        "y2": 8.0,
        "y3": 0.4,
        "y4": 2.5,
        "y5": 6.0,
    },
    "ReducedWongWangExcInh": {
        "S_e": 0.25,
        "S_i": 0.20,
    },
    "Epileptor": {
        "x1": -1.1,
        "y1": -4.0,
        "z": 3.2,
        "x2": -0.6,
        "y2": 0.5,
        "g": -0.1,
    },
    "EpileptorCodim3": {
        "x": 0.5,
        "y": 0.02,
        "z": 0.08,
    },
    "EpileptorCodim3SlowMod": {
        "x": 0.5,
        "y": 0.02,
        "z": 0.05,
        "uA": 0.03,
        "uB": 0.04,
    },
    "GastSchmidtKnosche_SD": {
        "r": 0.5,
        "V": -0.8,
        "A": 0.15,
        "B": 0.05,
    },
    "GastSchmidtKnosche_SF": {
        "r": 0.5,
        "V": -0.8,
        "A": 0.15,
        "B": 0.05,
    },
}


def _make_connectivity(
    weights: np.ndarray = ASYM_WEIGHTS_3,
    delay_steps: np.ndarray = DELAY_STEPS_3,
    dt: float = 0.1,
    speed: float = 1.0,
) -> Connectivity:
    n = int(weights.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)], axis=1
    )
    conn = Connectivity(
        weights=np.asarray(weights, dtype=np.float64).copy(),
        tract_lengths=np.asarray(delay_steps, dtype=np.float64)
        * float(speed)
        * float(dt),
        speed=np.array([float(speed)]),
        centres=centres,
        orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1)),
        cortical=np.ones(n, dtype=bool),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _make_manifold_surface_6() -> CorticalSurface:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.1],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.15],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],
            [2, 3, 4],
            [3, 5, 4],
        ],
        dtype=np.int32,
    )
    surf = CorticalSurface(vertices=vertices, triangles=triangles)
    surf.configure()
    return surf


def _make_synthetic_cortex(
    conn: Connectivity,
    coupling_strength: float = 0.8,
    vertex_rm: np.ndarray = SURF_VERTEX_RM_3,
) -> Cortex:
    surf = _make_manifold_surface_6()
    rm = RegionMapping(
        array_data=np.asarray(vertex_rm, dtype=np.int32).copy(),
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


def _run_hybrid_sim(nets, mons, sim_length, backend, ics):
    sim = HybridSimulator(
        nets=nets,
        monitors=mons,
        simulation_length=sim_length,
        backend=backend,
    )
    sim.configure()
    return sim.run(initial_conditions=ics)


def _make_interior_ic(
    model,
    n_nodes: int,
    horizon: int = 1,
    seed: int = 123,
) -> np.ndarray:
    """Build deterministic interior initial conditions ``(horizon, nvar, n_nodes, n_modes)``."""
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _INTERIOR_STATE_OVERRIDES.get(name, {})

    rng = np.random.RandomState(seed)
    base_state = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.08, 0.02)
            if name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and sv in ("C_ee", "C_ei", "C_ii"):
                span = 2e-5
            elif name == "CerebellarMF":
                span = base * 0.03 if sv != "noise" else 0.0
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            base = 0.5 * (lo_r + hi_r)
            span = 0.15 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                jitter = rng.uniform(-0.5, 0.5) * span
                val = base + jitter
                if sv_lo is not None and np.isfinite(sv_lo[si]):
                    lo_b = float(sv_lo[si])
                    margin = max(1e-3, 0.05 * abs(base)) if abs(base) > 1e-3 else 1e-3
                    if sv_hi is not None and np.isfinite(sv_hi[si]):
                        hi_b = float(sv_hi[si])
                        margin = min(margin, 0.15 * (hi_b - lo_b))
                        val = float(np.clip(val, lo_b + margin, hi_b - margin))
                    else:
                        val = max(val, lo_b + margin)
                elif sv_hi is not None and np.isfinite(sv_hi[si]):
                    val = min(val, float(sv_hi[si]) - 0.05)
                base_state[si, ni, mi] = val

    ic = np.empty((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    for t in range(horizon):
        ic[t] = base_state
    return ic.astype(np.float32).astype(np.float64)


def _make_eeg_monitor(
    period: float,
    *,
    usable: np.ndarray | None = None,
    reference: str | None = "average",
    obsnoise=None,
    gain: np.ndarray = _GAIN_EEG_4x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.EEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    locs = np.zeros((n_sens, 3), dtype=np.float64)
    for i in range(n_sens):
        ang = 2.0 * np.pi * i / max(1, n_sens)
        locs[i] = [np.cos(ang), np.sin(ang), 0.1 * i]
    sens = SensorsEEG(
        labels=np.array([f"e{i}" for i in range(n_sens)]),
        locations=locs,
        usable=(
            np.asarray(usable, dtype=bool).copy()
            if usable is not None
            else np.ones(n_sens, dtype=bool)
        ),
    )
    return monitors.EEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceEEG(projection_data=gain.copy()),
        region_mapping=rm,
        reference=reference,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


def _make_meg_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_MEG_3x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.MEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    sens = SensorsMEG(
        labels=np.array([f"m{i}" for i in range(n_sens)]),
        locations=np.eye(n_sens, 3, dtype=np.float64),
        orientations=np.eye(n_sens, 3, dtype=np.float64),
    )
    return monitors.MEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceMEG(projection_data=gain.copy()),
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


def _make_bare_projection_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_PROJ_2x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.Projection:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    mon = monitors.Projection(
        period=period,
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )
    mon.sensors = SensorsInternal(
        labels=np.array([f"P{i}" for i in range(n_sens)]),
        locations=np.zeros((n_sens, 3), dtype=np.float64),
    )
    mon.projection = ProjectionMatrix(projection_data=gain.copy())
    return mon


def _make_ieeg_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_PROJ_2x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.iEEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    sens = SensorsInternal(
        labels=np.array([f"i{i}" for i in range(n_sens)]),
        locations=np.eye(n_sens, 3, dtype=np.float64),
    )
    return monitors.iEEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceSEEG(projection_data=gain.copy()),
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


# ---------------------------------------------------------------------------
# 1. R1-B1 / R1-B9: dfungen pure-NumPy isolation & zero std::complex
# ---------------------------------------------------------------------------


def test_r1_b1_b9_dfungen_pure_numpy_isolated_and_no_std_complex(tmp_path):
    """Run dfungen.py in an isolated subprocess blocking optional deps; assert 27 models & no std::complex."""
    dfungen_path = Path(dfungen.__file__).resolve()
    tvb_lib_root = dfungen_path.parents[4]
    out_dir = tmp_path / "gen_out"

    driver = (
        "import runpy, sys\n"
        "BLOCKED = {'scipy', 'numba', 'six', 'mako', 'networkx', 'h5py'}\n"
        "for mod_name in list(sys.modules):\n"
        "    if mod_name.split('.')[0] in BLOCKED:\n"
        "        del sys.modules[mod_name]\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'Blocked optional dependency: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "dfungen_path, out_dir, lib_root = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "if lib_root not in sys.path:\n"
        "    sys.path.insert(0, lib_root)\n"
        "sys.argv = [dfungen_path, '--strict', '--only-supported', '--out-dir', out_dir]\n"
        "runpy.run_path(dfungen_path, run_name='__main__')\n"
    )

    proc = subprocess.run(
        [sys.executable, "-c", driver, str(dfungen_path), str(out_dir), str(tvb_lib_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Isolated dfungen failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    expected_files = (
        "models_gen.cpp",
        "models_kernels_gen.hpp",
        "models_meta_gen.cpp",
        "models_gen.json",
    )
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty {fname}"

    meta = json.loads((out_dir / "models_gen.json").read_text(encoding="utf-8"))
    assert len(meta) == 27, f"Expected 27 generated models, got {len(meta)}"

    for cpp_name in ("models_kernels_gen.hpp", "models_gen.cpp"):
        text = (out_dir / cpp_name).read_text(encoding="utf-8")
        assert "#include <complex>" not in text, f"{cpp_name} must not #include <complex>"
        assert "std::complex" not in text, f"{cpp_name} must not reference std::complex"


# ---------------------------------------------------------------------------
# 2. R1-B3: ReducedSet* & surface v1 refusal and v2 parity
# ---------------------------------------------------------------------------


def test_r1_b3_reduced_set_and_surface_v1_refusal_and_v2_parity():
    """Verify ReducedSet* (non-default mu, nm=5) and cortical surfaces refuse v1 and match Python on v2."""
    dt = 0.02
    n_steps = 12
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.04], [0.06, 0.0]], dtype=np.float64)
    backend = CppHybridBackend()

    def _build_fhn_nets(model_factory) -> NetworkSet:
        intra = IntraProjection(
            weights=sp.csr_matrix(w2.copy()),
            lengths=sp.csr_matrix(l2.copy()),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="fhn",
            model=model_factory(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[intra],
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    def _make_rfhn_nm5():
        m = models.ReducedSetFitzHughNagumo()
        m.number_of_modes = 5
        m.configure()
        return m

    for label, factory in (
        ("mu=2.0", lambda: models.ReducedSetFitzHughNagumo(mu=np.array([2.0]))),
        ("nm=5", _make_rfhn_nm5),
    ):
        probe = factory()
        probe.configure()
        x0 = _make_interior_ic(probe, n_nodes=2, horizon=1, seed=301)[0]

        ns_v2 = _build_fhn_nets(factory)
        raw_v2 = backend.run_network(
            ns_v2,
            nstep=n_steps,
            initial_states=[x0.copy()],
            monitors=[monitors.Raw()],
        )
        _, y_v2 = raw_v2[0][0]

        [(_, y_py)] = _run_hybrid_sim(
            _build_fhn_nets(factory),
            [monitors.Raw()],
            n_steps * dt,
            "python",
            [x0.copy()],
        )
        max_diff = float(np.max(np.abs(y_v2[..., 0] - y_py[..., 0])))
        assert max_diff < 1e-3, f"ReducedSetFitzHughNagumo ({label}) max_diff={max_diff}"

        # v2 compile() and return_snapshot=True both execute with full parity.
        compiled_fhn = backend.compile(_build_fhn_nets(factory))
        raw_compiled = compiled_fhn.run(
            n_steps,
            initial_states=[x0.copy()],
            monitors=[monitors.Raw()],
        )
        _, y_compiled = raw_compiled[0][0]
        max_diff_compiled = float(np.max(np.abs(y_compiled[..., 0] - y_py[..., 0])))
        assert max_diff_compiled < 1e-3, (
            f"ReducedSetFitzHughNagumo compile() ({label}) max_diff={max_diff_compiled}"
        )

        raw_snap, snap = backend.run_network(
            _build_fhn_nets(factory),
            nstep=n_steps,
            initial_states=[x0.copy()],
            monitors=[monitors.Raw()],
            return_snapshot=True,
        )
        _, y_snap = raw_snap[0][0]
        assert snap["step"] == n_steps
        max_diff_snap = float(np.max(np.abs(y_snap[..., 0] - y_py[..., 0])))
        assert max_diff_snap < 1e-3, (
            f"ReducedSetFitzHughNagumo return_snapshot=True ({label}) max_diff={max_diff_snap}"
        )

    # Cortical surface NetworkSet now compiles, snapshots, and matches Python on v2.
    def _build_surf_nets() -> NetworkSet:
        conn = _make_connectivity(dt=0.05)
        ctx = _make_synthetic_cortex(conn, coupling_strength=0.6)
        lcp = LocalConnectivityProjection.from_cortex(ctx)
        intra_surf = IntraProjection(
            weights=sp.csr_matrix(ASYM_WEIGHTS_3.copy()),
            lengths=sp.csr_matrix(conn.tract_lengths.copy()),
            cv=1.0,
            dt=0.05,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn_surf = Subnetwork(
            name="cortex",
            model=models.WilsonCowan(variables_of_interest=("E", "I")),
            scheme=integrators.HeunDeterministic(dt=0.05),
            nnodes=6,
            projections=[intra_surf],
            local_connectivity=lcp,
        ).configure()
        return NetworkSet(subnets=[sn_surf], projections=[]).configure()

    wc_probe = models.WilsonCowan(variables_of_interest=("E", "I"))
    wc_probe.configure()
    x0_surf = _make_interior_ic(wc_probe, n_nodes=6, horizon=1, seed=303)[0]
    surf_steps = 8

    [(_, y_surf_py)] = _run_hybrid_sim(
        _build_surf_nets(),
        [monitors.Raw()],
        surf_steps * 0.05,
        "python",
        [x0_surf.copy()],
    )
    compiled_surf = backend.compile(_build_surf_nets())
    _, y_surf_compiled = compiled_surf.run(
        surf_steps,
        initial_states=[x0_surf.copy()],
        monitors=[monitors.Raw()],
    )[0][0]
    assert float(np.max(np.abs(y_surf_compiled[..., 0] - y_surf_py[..., 0]))) < 1e-3

    raw_surf_snap, surf_snap = backend.run_network(
        _build_surf_nets(),
        nstep=surf_steps,
        initial_states=[x0_surf.copy()],
        monitors=[monitors.Raw()],
        return_snapshot=True,
    )
    _, y_surf_snap = raw_surf_snap[0][0]
    assert surf_snap["step"] == surf_steps
    assert float(np.max(np.abs(y_surf_snap[..., 0] - y_surf_py[..., 0]))) < 1e-3


# ---------------------------------------------------------------------------
# 3. R1-B4 / R1-G5: UnifiedV2 continuations, EEG usable ref & output dtypes
# ---------------------------------------------------------------------------


def test_r1_b4_g5_unified_v2_continuations_eeg_usable_ref_and_dtypes():
    """Verify UnifiedV2 window averages, split continuations, EEG usable ref, and output dtypes."""
    dt = 0.1
    period = 0.4  # istep = 4
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon > 1

    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.45, -0.30, 0.65]) + 0.03 * t
        ic[t, 1, :, 0] = np.array([-0.20, 0.25, -0.10]) - 0.02 * t

    # 3a. Single UnifiedV2 run with horizon > 1: exact window average (no zero-init dilution) & timestamps.
    sim_single = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic.copy(),
        monitors=[
            monitors.Raw(),
            _make_bare_projection_monitor(period=period, obsnoise=None),
            _make_eeg_monitor(period=period, reference=None, obsnoise=None),
        ],
        simulation_length=8 * dt,
        backend="cpp",
        scientific_profile="unified_v2",
    ).configure()
    (t_raw, y_raw), (t_proj, y_proj), (t_eeg, y_eeg) = sim_single.run(n_steps=8)
    assert sim_single.last_run_diagnostics["executor"] == "cpp"
    expected_times = np.array([0.2, 0.6], dtype=np.float64)
    np.testing.assert_allclose(t_proj, expected_times, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_eeg, expected_times, rtol=1e-12, atol=1e-12)

    # Exact average over ticks 1..4 and 5..8 of Raw VOI 0 projected through gain matrices.
    raw_v0 = y_raw[:, 0, :, 0].astype(np.float64)  # (8, 3)
    for w_idx, sl in enumerate((slice(0, 4), slice(4, 8))):
        mean_src = raw_v0[sl].mean(axis=0)
        np.testing.assert_allclose(
            y_proj[w_idx, 0, :, 0], _GAIN_PROJ_2x3 @ mean_src, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            y_eeg[w_idx, 0, :, 0], _GAIN_EEG_4x3 @ mean_src, rtol=1e-5, atol=1e-5
        )

    # 3b. UnifiedV2 split continuations (emitting 4+4 AND non-emitting 3+5 vs uninterrupted 8)
    #     across TemporalAverage, GlobalAverage, SpatialAverage, Projection, EEG, MEG.
    def _build_all_six_sim():
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[
                monitors.TemporalAverage(period=period),
                monitors.GlobalAverage(period=period),
                monitors.SpatialAverage(
                    period=period, spatial_mask=np.array([0, 0, 1], dtype=int)
                ),
                _make_bare_projection_monitor(period=period, obsnoise=None),
                _make_eeg_monitor(period=period, reference="average", obsnoise=None),
                _make_meg_monitor(period=period, obsnoise=None),
            ],
            simulation_length=8 * dt,
            backend="cpp",
            scientific_profile="unified_v2",
        ).configure()

    ref_outs = _build_all_six_sim().run(n_steps=8)
    for splits in ((4, 4), (3, 5)):
        sim_split = _build_all_six_sim()
        acc_t = [[] for _ in range(6)]
        acc_y = [[] for _ in range(6)]
        for ns_part in splits:
            part = sim_split.run(n_steps=ns_part)
            for mi, (tp, yp) in enumerate(part):
                if len(tp) > 0:
                    acc_t[mi].append(tp)
                    acc_y[mi].append(yp)
        for mi in range(6):
            t_cat = np.concatenate(acc_t[mi])
            y_cat = np.concatenate(acc_y[mi], axis=0)
            np.testing.assert_array_equal(t_cat, ref_outs[mi][0])
            np.testing.assert_allclose(y_cat, ref_outs[mi][1], rtol=1e-6, atol=1e-6)

    # 3c. UnifiedV2 EEG(reference="average") with usable=[True, True, False, True]:
    #     average reference divides by 3 (n_valid_usable), NOT 4; unusable ref electrode rejected.
    usable_mask = np.array([True, True, False, True], dtype=bool)
    sim_usable = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic.copy(),
        monitors=[
            monitors.Raw(),
            _make_eeg_monitor(
                period=period, usable=usable_mask, reference="average", obsnoise=None
            ),
        ],
        simulation_length=4 * dt,
        backend="cpp",
        scientific_profile="unified_v2",
    ).configure()
    (_, y_raw_u), (_, y_eeg_u) = sim_usable.run(n_steps=4)
    mean_src_u = y_raw_u[:, 0, :, 0].astype(np.float64).mean(axis=0)
    proj_u = _GAIN_EEG_4x3 @ mean_src_u
    ref_div3 = (proj_u[0] + proj_u[1] + proj_u[3]) / 3.0
    ref_div4 = (proj_u[0] + proj_u[1] + proj_u[3]) / 4.0
    assert abs(ref_div3 - ref_div4) > 1e-3
    for s_idx in (0, 1, 3):
        np.testing.assert_allclose(
            y_eeg_u[0, 0, s_idx, 0], proj_u[s_idx] - ref_div3, rtol=1e-5, atol=1e-5
        )

    sim_bad_ref = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic.copy(),
        monitors=[
            _make_eeg_monitor(
                period=period, usable=usable_mask, reference="e2", obsnoise=None
            )
        ],
        simulation_length=4 * dt,
        backend="cpp",
        scientific_profile="unified_v2",
    ).configure()
    ok_bad, reasons_bad = check_classic_cpp_support(
        sim_bad_ref, profile="unified_v2"
    )
    assert ok_bad is False and reasons_bad
    with pytest.raises((ValueError, NotImplementedError)):
        sim_bad_ref.run(n_steps=4)

    # 3d. Output dtypes (R1-G5): classic_compat -> float64, unified_v2 -> float32 (n_emit > 0 and == 0).
    for prof_name, expected_dtype in (
        ("classic_compat", np.float64),
        ("unified_v2", np.float32),
    ):
        for n_run in (10, 2, 0):
            sim_dt = ClassicSimulator(
                connectivity=_make_connectivity(dt=dt),
                model=models.Linear(gamma=np.array([-0.5])),
                coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=ic[:, :1, :, :].copy(),
                monitors=[monitors.TemporalAverage(period=1.0)],
                simulation_length=max(1, n_run) * dt,
                backend="cpp",
                scientific_profile=prof_name,
            ).configure()
            [(t_d, y_d)] = sim_dt.run(n_steps=n_run)
            assert t_d.dtype == np.float64
            assert y_d.dtype == expected_dtype, (
                f"profile={prof_name}, n_steps={n_run}: got {y_d.dtype}, expected {expected_dtype}"
            )
            if n_run == 10:
                assert len(t_d) > 0
            else:
                assert len(t_d) == 0


# ---------------------------------------------------------------------------
# 4. R1-B5 / Sol-B3: Philox continuations (obsnoise & OU) + diagnostics
# ---------------------------------------------------------------------------


def test_r1_b5_sol_b3_philox_continuations_obsnoise_and_ou():
    """Verify Philox white obsnoise & coloured OU persist across continuations + diagnostics keys."""
    dt = 0.1
    period = 0.2  # istep = 2 -> 4 emissions in 8 steps (2 per 4-step split)
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.3, -0.2, 0.5]) + 0.01 * t
        ic[t, 1, :, 0] = np.array([-0.1, 0.4, -0.3])

    # 4a. Deterministic integrator + white-Philox EEG/MEG monitors: 4+4 vs uninterrupted 8.
    def _build_obs_philox_sim():
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[
                _make_eeg_monitor(
                    period=period,
                    reference="average",
                    obsnoise=noise.Additive(nsig=np.array([0.08]), noise_seed=111),
                ),
                _make_meg_monitor(
                    period=period,
                    obsnoise=noise.Additive(nsig=np.array([0.06]), noise_seed=222),
                ),
            ],
            simulation_length=8 * dt,
            backend="cpp",
            rng_mode="philox",
        ).configure()

    sim_ref = _build_obs_philox_sim()
    ref_eeg, ref_meg = sim_ref.run(n_steps=8)
    diag = sim_ref.last_run_diagnostics
    assert diag["executor"] == "cpp"
    assert "obsnoise_rng_modes" in diag
    assert diag["obsnoise_rng_modes"] == ["philox4x32", "philox4x32"]
    assert "cpp_executor_supported" in diag
    assert diag["cpp_executor_supported"] is True

    sim_split = _build_obs_philox_sim()
    p1_eeg, p1_meg = sim_split.run(n_steps=4)
    p2_eeg, p2_meg = sim_split.run(n_steps=4)

    np.testing.assert_array_equal(np.concatenate([p1_eeg[0], p2_eeg[0]]), ref_eeg[0])
    np.testing.assert_array_equal(np.concatenate([p1_eeg[1], p2_eeg[1]], axis=0), ref_eeg[1])
    np.testing.assert_array_equal(np.concatenate([p1_meg[0], p2_meg[0]]), ref_meg[0])
    np.testing.assert_array_equal(np.concatenate([p1_meg[1], p2_meg[1]], axis=0), ref_meg[1])
    # Second half must not replay step-0 noise.
    assert float(np.max(np.abs(p1_meg[1] - p2_meg[1]))) > 1e-3

    # 4b. Coloured OU integrator (ntau > 0) with rng_mode="philox": 4+4 vs uninterrupted 8.
    def _build_ou_philox_sim():
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(
                dt=dt,
                noise=noise.Additive(
                    nsig=np.array([0.15]), ntau=0.5, noise_seed=333
                ),
            ),
            initial_conditions=ic[:, :1, :, :].copy(),
            monitors=[monitors.Raw()],
            simulation_length=8 * dt,
            backend="cpp",
            rng_mode="philox",
        ).configure()

    sim_ou_ref = _build_ou_philox_sim()
    [(t_ou_ref, y_ou_ref)] = sim_ou_ref.run(n_steps=8)
    assert sim_ou_ref.last_run_diagnostics["rng"] == "philox4x32"
    assert sim_ou_ref.last_run_diagnostics["cpp_executor_supported"] is True

    sim_ou_split = _build_ou_philox_sim()
    [(t_ou1, y_ou1)] = sim_ou_split.run(n_steps=4)
    assert sim_ou_split.integrator.noise._eta is not None
    assert np.any(sim_ou_split.integrator.noise._eta != 0.0)
    [(t_ou2, y_ou2)] = sim_ou_split.run(n_steps=4)

    np.testing.assert_array_equal(np.concatenate([t_ou1, t_ou2]), t_ou_ref)
    np.testing.assert_array_equal(np.concatenate([y_ou1, y_ou2], axis=0), y_ou_ref)


# ---------------------------------------------------------------------------
# 5. R1-B6 / R1-T3: v2 SweepResult.features & ReducedSet nm={3,5} derived recompute
# ---------------------------------------------------------------------------


def test_r1_b6_t3_v2_sweep_result_features_and_nm5_derived_recompute():
    """Verify v2 sweep(retain_traces=False) feature shapes & ReducedSet mu sweep for nm in {3, 5}."""
    dt = 0.02
    nstep = 64
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.04], [0.04, 0.0]], dtype=np.float64)
    backend = CppHybridBackend()

    sweep_feats = [
        "mean",
        "moments",
        "spectrum_stats",
        "spectrum_moments",
        "median",
        "iqr",
        "entropy",
        "psd_raw",
    ]

    for n_modes in (3, 5):
        def _build_fhn(mu_val: float, _nm: int = n_modes) -> NetworkSet:
            m = models.ReducedSetFitzHughNagumo(mu=np.array([mu_val]))
            m.number_of_modes = _nm
            m.configure()
            intra = IntraProjection(
                weights=sp.csr_matrix(w2.copy()),
                lengths=sp.csr_matrix(l2.copy()),
                cv=1.0,
                dt=dt,
                scale=1.0,
                source_cvar=np.array([0], dtype=int),
                target_cvar=np.array([0], dtype=int),
                cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            )
            sn = Subnetwork(
                name="fhn",
                model=m,
                scheme=integrators.HeunDeterministic(dt=dt),
                nnodes=2,
                projections=[intra],
            ).configure()
            return NetworkSet(subnets=[sn], projections=[]).configure()

        probe = models.ReducedSetFitzHughNagumo(mu=np.array([1.5]))
        probe.number_of_modes = n_modes
        probe.configure()
        x0 = _make_interior_ic(probe, n_nodes=2, horizon=1, seed=500 + n_modes)[0]

        res = backend.sweep(
            _build_fhn(1.5),
            {"fhn.mu": [1.4, 2.2]},
            nstep=nstep,
            width=1,
            n_workers=1,
            monitor="raw",
            retain_traces=False,
            initial_states=[x0.copy()],
            features=sweep_feats,
        )
        assert not res.tavg and not res.raw
        assert res.online_features is not None and "fhn" in res.online_features

        # Also exercise SweepResult.features("order_stats") 5D multi-component layout handling.
        n_voi = len(probe.variables_of_interest)
        res.online_features["fhn"]["order_stats"] = np.ones(
            (2, 5, n_voi, 2, 1), dtype=np.float64
        )

        feats = res.features(
            [
                "mean",
                "moments",
                "spectrum_stats",
                "spectrum_moments",
                "order_stats",
                "psd_raw",
            ],
            svar=0,
        )
        assert feats["mean"].shape == (2, 2)
        assert feats["moments"].shape == (5, 2, 2)
        assert feats["spectrum_stats"].shape == (3, 2, 2)
        assert feats["spectrum_moments"].shape == (5, 2, 2)
        assert feats["order_stats"].shape == (5, 2, 2)
        assert feats["psd_raw"].ndim == 3
        assert feats["psd_raw"].shape[:2] == (2, 2)
        assert feats["psd_raw"].shape[2] > 0

        for fname, arr in feats.items():
            assert np.all(np.isfinite(arr)), f"Non-finite {fname} for nm={n_modes}"

        # Derived recompute must actually differentiate mu=1.4 vs mu=2.2 and match Python mean.
        assert float(np.max(np.abs(feats["mean"][0] - feats["mean"][1]))) > 1e-3, (
            f"Derived recompute did not affect fhn.mu sweep for nm={n_modes}"
        )
        for row_idx, mu_val in enumerate((1.4, 2.2)):
            [(_, y_py)] = _run_hybrid_sim(
                _build_fhn(mu_val),
                [monitors.Raw()],
                nstep * dt,
                "python",
                [x0.copy()],
            )
            py_mean = y_py[:, 0, :, 0].mean(axis=0)
            np.testing.assert_allclose(
                feats["mean"][row_idx],
                py_mean,
                rtol=5e-3,
                atol=2e-3,
                err_msg=f"nm={n_modes} mu={mu_val}",
            )


# ---------------------------------------------------------------------------
# 6. R1-B7: Structural sweep rejection & resolvable available_sweep_params()
# ---------------------------------------------------------------------------


def test_r1_b7_structural_sweep_rejected_and_available_sweep_params():
    """Verify Hopfield.dynamic is excluded/rejected and all coupling aliases resolve cleanly."""
    dt = 0.1
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)

    intra_lin = IntraProjection(
        weights=sp.csr_matrix(w2.copy()),
        lengths=sp.csr_matrix(l2.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
    )
    sn_h = Subnetwork(
        name="h",
        model=models.Hopfield(),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        projections=[intra_lin],
    ).configure()
    ns_hop = NetworkSet(subnets=[sn_h], projections=[]).configure()

    avail = ns_hop.available_sweep_params()
    assert "h.dynamic" not in avail["model"]
    assert avail["coupling"]  # Linear exposes coupling_a, coupling_b, coupling_scale, scale
    assert "midpoint" not in avail["coupling"]
    assert "sigma" not in avail["coupling"]

    # Every coupling key reported by available_sweep_params() must resolve cleanly.
    for ckey in avail["coupling"]:
        targets, sweep_vals = CppHybridBackend._resolve_sweep(ns_hop, {ckey: [0.1, 0.2]})
        assert len(targets) >= 1 and sweep_vals.shape == (2, 1)

    # Attempting to sweep h.dynamic must raise ValueError upfront before executing.
    with pytest.raises(ValueError, match="structural|dynamic"):
        CppHybridBackend().sweep(
            ns_hop,
            {"h.dynamic": [0.0, 1.0]},
            nstep=4,
            width=1,
            n_workers=1,
        )

    # Also verify a Sigmoidal projection exposes midpoint/sigma and every key resolves.
    intra_sig = IntraProjection(
        weights=sp.csr_matrix(w2.copy()),
        lengths=sp.csr_matrix(l2.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Sigmoidal(a=np.array([0.1])),
    )
    sn_s = Subnetwork(
        name="s",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        projections=[intra_sig],
    ).configure()
    ns_sig = NetworkSet(subnets=[sn_s], projections=[]).configure()
    avail_sig = ns_sig.available_sweep_params()
    assert "midpoint" in avail_sig["coupling"] and "sigma" in avail_sig["coupling"]
    for ckey in avail_sig["coupling"]:
        targets, _ = CppHybridBackend._resolve_sweep(ns_sig, {ckey: [0.1, 0.2]})
        assert len(targets) >= 1


# ---------------------------------------------------------------------------
# 7. Sol-B1 / R1-B8: _sweep_v2 & _run_network_v2 semantics + HybridLegacy ts
# ---------------------------------------------------------------------------


def test_sol_b1_r1_b8_sweep_v2_and_run_network_v2_semantics():
    """Verify _sweep_v2 seeds/ctavg/multi-subnet features/ZOH/progress/callables & _run_network_v2."""
    backend = CppHybridBackend()
    dt_fast = 0.1
    dt_slow = 0.2  # K_slow = 2
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64)

    # 7a. Stochastic v2 sweep (per-node override forcing _sweep_v2) with explicit noise_seeds.
    def _build_stoch_ns():
        sn = Subnetwork(
            name="sn",
            model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.HeunStochastic(
                dt=dt_fast,
                noise=noise.Additive(nsig=np.array([0.25]), noise_seed=7),
            ),
            nnodes=2,
            projections=[],
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    x0_2 = np.array([[[0.3], [-0.4]]], dtype=np.float64)
    res_s1 = backend.sweep(
        _build_stoch_ns(),
        {"sn.gamma[0]": [-0.5, -0.5]},
        nstep=12,
        width=1,
        n_workers=1,
        monitor="tavg",
        initial_states=[x0_2.copy()],
        noise_seeds=np.array([101, 909], dtype=np.uint64),
    )
    res_s2 = backend.sweep(
        _build_stoch_ns(),
        {"sn.gamma[0]": [-0.5, -0.5]},
        nstep=12,
        width=1,
        n_workers=1,
        monitor="tavg",
        initial_states=[x0_2.copy()],
        noise_seeds=np.array([101, 910], dtype=np.uint64),
    )
    np.testing.assert_array_equal(res_s1.tavg["sn"][0], res_s2.tavg["sn"][0])
    assert float(np.max(np.abs(res_s1.tavg["sn"][1] - res_s2.tavg["sn"][1]))) > 1e-4

    # 7b. Multi-subnet multi-dt _sweep_v2: ctavg, per-subnet online_features (with per-subnet dt),
    #     ZOH master-grid length, progress callback, callable features with retain_traces True/False.
    def _build_multi_dt_ns():
        sn_f = Subnetwork(
            name="fast",
            model=models.Linear(gamma=np.array([-0.4])),
            scheme=integrators.HeunDeterministic(dt=dt_fast),
            nnodes=2,
            projections=[],
        ).configure()
        sn_s = Subnetwork(
            name="slow",
            model=models.Linear(gamma=np.array([-0.3])),
            scheme=integrators.HeunDeterministic(dt=dt_slow),
            nnodes=2,
            projections=[],
        ).configure()
        p_fs = InterProjection(
            source=sn_f,
            target=sn_s,
            weights=sp.csr_matrix(w2.copy()),
            lengths=sp.csr_matrix(l2.copy()),
            cv=1.0,
            dt=dt_fast,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
        )
        p_sf = InterProjection(
            source=sn_s,
            target=sn_f,
            weights=sp.csr_matrix(w2.copy()),
            lengths=sp.csr_matrix(l2.copy()),
            cv=1.0,
            dt=dt_slow,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
        )
        return NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    x0_f = np.array([[[0.5], [-0.2]]], dtype=np.float64)
    x0_s = np.array([[[-0.3], [0.6]]], dtype=np.float64)
    custom_peak = lambda ts, fs=1.0: np.max(np.abs(ts), axis=0)

    # Reject callable features when retain_traces=False.
    with pytest.raises(ValueError, match="Callable|retain_traces"):
        backend.sweep(
            _build_multi_dt_ns(),
            {"fast.gamma[0]": [-0.3, -0.6]},
            nstep=16,
            width=1,
            n_workers=1,
            monitor="tavg",
            retain_traces=False,
            initial_states=[x0_f.copy(), x0_s.copy()],
            features=[custom_peak],
        )

    # Retain traces = True: evaluates both string & callable features, preserves ctavg & ZOH length.
    nstep_m = 32
    res_m = backend.sweep(
        _build_multi_dt_ns(),
        {"fast.gamma[0]": [-0.3, -0.6]},
        nstep=nstep_m,
        width=1,
        n_workers=1,
        monitor="tavg",
        retain_traces=True,
        progress=True,
        initial_states=[x0_f.copy(), x0_s.copy()],
        features=["mean", "spectrum_stats", custom_peak],
    )
    assert res_m.ctavg is not None and set(res_m.ctavg.keys()) == {"fast", "slow"}
    assert res_m.tavg["fast"].shape[1] == nstep_m
    assert res_m.tavg["slow"].shape[1] == nstep_m  # ZOH expanded to master-grid length
    assert res_m.online_features is not None
    assert set(res_m.online_features.keys()) == {"fast", "slow"}
    for sname in ("fast", "slow"):
        assert "mean" in res_m.online_features[sname]
        assert "spectrum_stats" in res_m.online_features[sname]
        assert custom_peak in res_m.online_features[sname]
        assert np.all(np.isfinite(res_m.online_features[sname][custom_peak]))

    # Verify progress callback fires with expected completion counts via run_ir_sweep_result.
    prog_calls = []
    res_prog = run_ir_sweep_result(
        _build_multi_dt_ns(),
        nstep=16,
        param_grid={"fast.gamma[0]": [-0.3, -0.6]},
        monitor="tavg",
        width=1,
        n_threads=1,
        retain_traces=False,
        features=["mean", "spectrum_stats"],
        initial_states=[x0_f.copy(), x0_s.copy()],
        progress=lambda done, tot: prog_calls.append((done, tot)),
    )
    assert prog_calls and prog_calls[-1] == (2, 2)
    assert res_prog.online_features is not None and set(res_prog.online_features.keys()) == {"fast", "slow"}

    # 7c. run_network on multi-subnet homogeneous-VOI NetworkSet returns per-subnet split outputs,
    #     and monitors=None with K_j > 1 returns master-grid ZOH with legacy timestamps.
    outs_split = backend.run_network(
        _build_multi_dt_ns(),
        nstep=8,
        initial_states=[x0_f.copy(), x0_s.copy()],
        monitors=[monitors.Raw()],
    )
    assert len(outs_split) == 1
    assert len(outs_split[0]) == 2  # split per subnet

    outs_none = backend.run_network(
        _build_multi_dt_ns(),
        nstep=8,
        initial_states=[x0_f.copy(), x0_s.copy()],
        monitors=None,
    )
    assert len(outs_none) == 2
    t_slow_zoh, y_slow_zoh, c_slow_zoh = outs_none[1]
    assert len(t_slow_zoh) == 8
    assert y_slow_zoh.shape[0] == 8 and c_slow_zoh.shape[0] == 8
    expected_legacy_t = np.arange(1, 9, dtype=np.float64) * float(np.float32(dt_fast))
    np.testing.assert_allclose(t_slow_zoh, expected_legacy_t, rtol=1e-12, atol=1e-12)

    # 7d. HybridLegacy EEG/MEG/iEEG timestamps are NOT shifted by +0.5*dt, while bare Projection is.
    sn_ts = Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=3,
        projections=[],
    ).configure()
    ns_ts = NetworkSet(subnets=[sn_ts], projections=[]).configure()
    x0_3 = np.array(
        [[[0.2], [-0.3], [0.4]], [[-0.1], [0.2], [-0.2]]], dtype=np.float64
    )
    per = 0.4  # istep = 4 -> midpoint (4 - 2)*0.1 = 0.2, 0.6; legacy shift +0.05 -> 0.25, 0.65
    hl_outs = run_hybrid_slice(
        ns_ts,
        8,
        initial_states=[x0_3],
        monitors=[
            _make_bare_projection_monitor(period=per, obsnoise=None),
            _make_eeg_monitor(period=per, reference=None, obsnoise=None),
            _make_meg_monitor(period=per, obsnoise=None),
            _make_ieeg_monitor(period=per, obsnoise=None),
        ],
        profile=ir.ScientificProfile.HybridLegacy,
    )
    t_p_hl, t_e_hl, t_m_hl, t_i_hl = [o[0] for o in hl_outs]
    np.testing.assert_allclose(t_e_hl, np.array([0.2, 0.6]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_m_hl, np.array([0.2, 0.6]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_i_hl, np.array([0.2, 0.6]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        t_p_hl,
        np.array([2.5, 6.5]) * float(np.float32(0.1)),
        rtol=1e-12,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 8. Sol-B2 / R1-B13 / Sol-A2: check_classic_cpp_support hardening
# ---------------------------------------------------------------------------


def test_sol_b2_r1_b13_sol_a2_classic_support_hardening(monkeypatch):
    """Verify check_classic_cpp_support rejects custom hooks, shared RNG, bad shapes, and ISA disable."""
    dt = 0.1
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic_1 = np.full((horizon, 1, 3, 1), 0.35, dtype=np.float64)
    ic_2 = np.full((horizon, 2, 3, 1), 0.25, dtype=np.float64)

    # 8a. Additive subclass overriding ONLY white() to return zeros.
    class _ZeroWhiteNoise(noise.Additive):
        def white(self, shape):
            return np.zeros(shape, dtype=np.float64)

    def _build_zero_white_sim(backend_name: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(
                dt=dt,
                noise=_ZeroWhiteNoise(nsig=np.array([0.5]), noise_seed=17),
            ),
            initial_conditions=ic_1.copy(),
            monitors=[monitors.Raw()],
            simulation_length=6 * dt,
            backend=backend_name,
        ).configure()

    sim_zw_cpp = _build_zero_white_sim("cpp")
    ok, reasons = check_classic_cpp_support(sim_zw_cpp)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_zw_cpp.run(n_steps=6)

    sim_zw_auto = _build_zero_white_sim("auto")
    [(t_zw_auto, y_zw_auto)] = sim_zw_auto.run(n_steps=6)
    [(t_zw_py, y_zw_py)] = _build_zero_white_sim("python").run(n_steps=6)
    assert sim_zw_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(t_zw_auto, t_zw_py)
    np.testing.assert_array_equal(y_zw_auto, y_zw_py)

    # 8b. StimuliRegion subclass overriding ONLY configure_time() to shift pulse.
    class _ShiftedStim(patterns.StimuliRegion):
        def configure_time(self, time):
            super().configure_time(time + 5.0)

    def _build_shifted_stim_sim(backend_name: str):
        conn = _make_connectivity(dt=dt)
        stim = _ShiftedStim(
            connectivity=conn,
            temporal=equations.PulseTrain(
                parameters={"onset": 5.2, "tau": 0.2, "T": 10.0, "amp": 3.0}
            ),
            weight=np.array([1.0, 0.5, 0.0]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_1.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=6 * dt,
            backend=backend_name,
        ).configure()

    sim_st_auto = _build_shifted_stim_sim("auto")
    ok, reasons = check_classic_cpp_support(sim_st_auto)
    assert ok is False and reasons
    [(t_st_auto, y_st_auto)] = sim_st_auto.run(n_steps=6)
    [(t_st_py, y_st_py)] = _build_shifted_stim_sim("python").run(n_steps=6)
    assert sim_st_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(t_st_auto, t_st_py)
    np.testing.assert_array_equal(y_st_auto, y_st_py)

    # 8c. Simulator subclass overriding integrate_next_step.
    class _CustomStepSim(ClassicSimulator):
        def integrate_next_step(self, state, model, node_coupling, local_coupling, stimulus):
            return self.integrator.integrate(
                state, model, node_coupling, local_coupling, stimulus
            )

    sim_sub = _CustomStepSim(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="auto",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_sub)
    assert ok is False and reasons
    sim_sub.run(n_steps=4)
    assert sim_sub.last_run_diagnostics["executor"] == "python"

    # 8d. Shared RandomState identity between integrator noise and monitor obsnoise.
    def _build_shared_rs_sim(backend_name: str):
        shared_rs = np.random.RandomState(42)
        nz_int = noise.Additive(nsig=np.array([0.05]), random_stream=shared_rs)
        nz_obs = noise.Additive(nsig=np.array([0.05]), random_stream=shared_rs)
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(dt=dt, noise=nz_int),
            initial_conditions=ic_2.copy(),
            monitors=[_make_meg_monitor(period=0.2, obsnoise=nz_obs)],
            simulation_length=6 * dt,
            backend=backend_name,
        ).configure()

    sim_rs_auto = _build_shared_rs_sim("auto")
    ok, reasons = check_classic_cpp_support(sim_rs_auto)
    assert ok is False and reasons
    [(t_rs_auto, y_rs_auto)] = sim_rs_auto.run(n_steps=6)
    [(t_rs_py, y_rs_py)] = _build_shared_rs_sim("python").run(n_steps=6)
    assert sim_rs_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(t_rs_auto, t_rs_py)
    np.testing.assert_array_equal(y_rs_auto, y_rs_py)

    # 8e. Post-configure() model.cvar mutation rejected cleanly without crashing backend="auto".
    sim_cvar = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_2.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="auto",
    ).configure()
    sim_cvar.model.cvar = np.array([1], dtype=np.int32)
    ok, reasons = check_classic_cpp_support(sim_cvar)
    assert ok is False and reasons
    sim_cvar.run(n_steps=4)
    assert sim_cvar.last_run_diagnostics["executor"] == "python"

    # 8f. Unconfigured Raw monitor (dt=None), bad 2D Zerlaut P_e shape (2, 10),
    #     and incompatible coupling broadcast shape.
    sim_unconf_raw = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="cpp",
    ).configure()
    sim_unconf_raw.monitors[0].dt = None
    ok, reasons = check_classic_cpp_support(sim_unconf_raw)
    assert ok is False and reasons

    m_z_bad = models.ZerlautAdaptationFirstOrder()
    m_z_bad.configure()
    sim_z_bad = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=m_z_bad,
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=_make_interior_ic(m_z_bad, n_nodes=3, horizon=horizon, seed=81),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="cpp",
    ).configure()
    sim_z_bad.model.P_e = np.zeros((2, 10), dtype=np.float64)
    ok, reasons = check_classic_cpp_support(sim_z_bad)
    assert ok is False and reasons

    sim_bad_bcast = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(
            a=np.full((4,), 0.05, dtype=np.float64), b=np.array([0.0])
        ),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_bad_bcast)
    assert ok is False and reasons

    # 8g. Monkeypatching cpp_executor_supported() -> False rejects & falls back to Python.
    sim_isa = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="auto",
    ).configure()
    with monkeypatch.context() as mp:
        mp.setattr(_cpp_hybrid, "cpp_executor_supported", lambda: False, raising=False)
        mp.setattr(ir, "cpp_executor_supported", lambda: False, raising=False)
        ok_isa, reasons_isa = check_classic_cpp_support(sim_isa)
        assert ok_isa is False and reasons_isa
        sim_isa.run(n_steps=4)
        assert sim_isa.last_run_diagnostics["executor"] == "python"
        assert sim_isa.last_run_diagnostics["cpp_executor_supported"] is False


# ---------------------------------------------------------------------------
# 9. Sol-B8: Classic history.buffer parity with zero-weight long-delay edges
# ---------------------------------------------------------------------------


def test_sol_b8_classic_history_buffer_min_horizon_zero_weight_edges():
    """Verify all 9 slots of sim.history.buffer match Python when zero-weight edges set horizon=9."""
    dt = 0.1
    weights = np.array(
        [
            [0.0, 0.30, 0.0],
            [0.25, 0.0, 0.0],
            [0.0, 0.20, 0.0],
        ],
        dtype=np.float64,
    )
    # Zero-weight edge (0, 2) has delay = 8 steps -> horizon = 9 slots.
    delays = np.array(
        [
            [0.0, 1.0, 8.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    ic = np.zeros((9, 1, 3, 1), dtype=np.float64)
    for t in range(9):
        ic[t, 0, :, 0] = np.array([0.8, -0.6, 0.5]) + 0.07 * t

    def _build_sim(backend_name: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(weights=weights, delay_steps=delays, dt=dt),
            model=models.Linear(gamma=np.array([-0.4])),
            coupling=coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=9 * dt,
            backend=backend_name,
        ).configure()

    sim_py = _build_sim("python")
    sim_cpp = _build_sim("cpp")
    assert sim_py.history.buffer.shape[0] == 9
    assert sim_cpp.history.buffer.shape[0] == 9

    sim_py.run(n_steps=9)
    sim_cpp.run(n_steps=9)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"

    np.testing.assert_allclose(
        sim_cpp.history.buffer, sim_py.history.buffer, rtol=1e-3, atol=1e-4
    )
    # Every slot must have been updated beyond the untouched IC.
    for slot in range(9):
        assert float(np.max(np.abs(sim_cpp.history.buffer[slot] - ic[slot]))) > 1e-3


# ---------------------------------------------------------------------------
# 10. Sol-B4 / R1-B10: BusyGuard, owning SweepResult & terminal-error rollback
# ---------------------------------------------------------------------------


def test_sol_b4_r1_b10_busy_guard_owning_sweep_result_and_terminal_error():
    """Verify removed custom_generic_fn, cross-thread BusyGuard, owning SweepResult & BwMon rollback."""
    # 10a. Dead ABI field removed from SubnetSpec.
    assert not hasattr(ir.SubnetSpec(), "custom_generic_fn")

    # 10b. Concurrent read from a second Python thread during advance() triggers BusyGuard.
    sn_bg = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=0.1,
        params=np.array([-0.5], dtype=np.float32),
    )
    net_bg = ir.compile_network(ir.NetworkSpec(subnets=[sn_bg], projections=[]))
    plan_bg = ir.plan_monitors(
        net_bg,
        [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)],
    )
    runner_bg = ir.IrRunner(net_bg, plan_bg)
    runner_bg.set_initial_state(0, np.array([[[0.5], [-0.2]]], dtype=np.float32))

    in_advance = threading.Event()
    probe_done = threading.Event()
    caught_errors: list[Exception] = []

    def _blocking_progress_cb(_done, _total, _t_abs):
        in_advance.set()
        probe_done.wait(timeout=5.0)
        return False

    def _second_thread_reader():
        assert in_advance.wait(timeout=5.0)
        try:
            _ = runner_bg.state(0)
        except Exception as exc:  # noqa: BLE001
            caught_errors.append(exc)
        finally:
            probe_done.set()

    t2 = threading.Thread(target=_second_thread_reader)
    t2.start()
    try:
        runner_bg.advance(10, progress_cb=_blocking_progress_cb)
    finally:
        probe_done.set()
        t2.join(timeout=5.0)

    assert len(caught_errors) == 1 and isinstance(caught_errors[0], RuntimeError)

    # 10c. SweepRunner.result() returns an owning snapshot independent of subsequent runs/reset.
    cfg_own = ir.SweepConfig(
        n_sweep=2,
        width=1,
        n_threads=1,
        n_steps=6,
        retain_traces=True,
        initial_states=[np.array([[[0.4], [-0.3]]], dtype=np.float32)],
    )
    sw = ir.SweepRunner(net_bg, plan_bg, cfg_own)
    assert sw.run_groups(1) == 1
    snap_res = sw.result()
    assert snap_res.n_completed == 1
    d_before = snap_res.monitor_outputs[0][1].copy()

    assert sw.run_groups(1) == 1
    sw.reset()
    assert snap_res.n_completed == 1
    np.testing.assert_array_equal(snap_res.monitor_outputs[0][1], d_before)

    # 10d. BwMon failure on tick N after Raw already ran rolls back Raw, latches terminal error,
    #      keeps t_abs == N - 1, blocks further advance(), and clears on restore().
    sn_bw = ir.SubnetSpec(
        name="lin_bw",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=5.0,  # bw_drive_steps = 2 (10 ms / 5 ms)
        params=np.array([-0.01], dtype=np.float32),
    )
    net_bw = ir.compile_network(ir.NetworkSpec(subnets=[sn_bw], projections=[]))
    plan_bw = ir.plan_monitors(
        net_bw,
        [
            ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global),
            ir.MonitorSpec(
                kind=ir.MonitorKind.BalloonWindkessel,
                scope=ir.MonitorScope.Global,
                period=10.0,
                bw_drive_baseline=0.0,
                bw_drive_scale=1e308,  # finite at plan time; drive = 10 * 1e308 = inf on tick 2
            ),
        ],
    )
    runner_bw = ir.IrRunner(net_bw, plan_bw)
    runner_bw.set_initial_state(0, np.array([[[10.0], [10.0]]], dtype=np.float32))
    ckpt_clean = runner_bw.snapshot()

    with pytest.raises(RuntimeError):
        runner_bw.advance(4)

    assert runner_bw.has_terminal_error() is True
    assert runner_bw.t_abs == 1  # tick 1 committed, tick 2 aborted
    with pytest.raises(RuntimeError):
        runner_bw.advance(1)

    drained = runner_bw.drain()
    # Raw (monitor 0) must only contain tick 1; tick 2 was rolled back!
    assert len(drained[0][0]) == 1
    assert drained[0][1].shape[0] == 1

    # Restoring a clean checkpoint clears terminal error and permits execution again.
    runner_bw.restore(ckpt_clean)
    assert runner_bw.has_terminal_error() is False
    assert runner_bw.t_abs == 0
    assert runner_bw.advance(1) == 1


# ---------------------------------------------------------------------------
# 11. Sol-B5 / R1-B11: Checkpoint identity & discrete stimulus offset
# ---------------------------------------------------------------------------


def test_sol_b5_r1_b11_checkpoints_identity_and_discrete_stim_offset():
    """Verify SweepCheckpoint rejects mismatched drive/OU/seed & IrCheckpoint discrete stim offset."""
    # 11a. SweepCheckpoint rejects same-shape sweep with different discrete drive, init_eta, or seed.
    def _make_drive_sweep_net(drive_val: float):
        st = ir.StimSpec(
            target=ir.StimTarget.StateDerivative,
            target_indices=[0],
            spatial_weights=np.array([1.0, 0.5], dtype=np.float32),
            discrete_temporal=np.full(8, drive_val, dtype=np.float32),
            stim_dt=0.1,
            stim_t0=0.0,
            discrete_step_offset=0,
        )
        sn = ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.1,
            params=np.array([-0.5], dtype=np.float32),
            stimuli=[st],
        )
        return ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))

    net_a = _make_drive_sweep_net(1.0)
    net_b = _make_drive_sweep_net(2.0)
    plan_a = ir.plan_monitors(
        net_a, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    plan_b = ir.plan_monitors(
        net_b, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    cfg_sw = ir.SweepConfig(
        n_sweep=2,
        width=1,
        n_threads=1,
        n_steps=8,
        retain_traces=True,
        initial_states=[np.array([[[0.2], [-0.1]]], dtype=np.float32)],
    )
    sw_a = ir.SweepRunner(net_a, plan_a, cfg_sw)
    assert sw_a.run_groups(1) == 1
    snap_a = sw_a.snapshot()

    sw_b = ir.SweepRunner(net_b, plan_b, cfg_sw)
    assert sw_a.sweep_experiment_hash != sw_b.sweep_experiment_hash
    with pytest.raises(ValueError):
        sw_b.restore(snap_a)
    assert sw_b.result().n_completed == 0

    # Also verify rejection when initial OU eta or noise seed differs.
    def _make_ou_sweep_net(eta0: list[float], seed: int):
        nz = ir.NoiseSpec(
            kind=ir.NoiseKind.Additive,
            rng_kind=ir.RngKind.Philox4x32,
            seed=seed,
            ntau=0.5,
            nsig=np.array([0.1], dtype=np.float32),
            init_eta=np.array(eta0, dtype=np.float64),
        )
        sn = ir.SubnetSpec(
            name="lin_ou",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.1,
            integrator=ir.IntegratorKind.HeunStochastic,
            params=np.array([-0.5], dtype=np.float32),
            noise=nz,
        )
        return ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))

    net_ou_c = _make_ou_sweep_net([0.1, -0.1], seed=42)
    net_ou_d1 = _make_ou_sweep_net([0.5, -0.5], seed=42)
    net_ou_d2 = _make_ou_sweep_net([0.1, -0.1], seed=99)
    plan_ou_c = ir.plan_monitors(
        net_ou_c, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    plan_ou_d1 = ir.plan_monitors(
        net_ou_d1, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    plan_ou_d2 = ir.plan_monitors(
        net_ou_d2, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    sw_c = ir.SweepRunner(net_ou_c, plan_ou_c, cfg_sw)
    assert sw_c.run_groups(1) == 1
    snap_c = sw_c.snapshot()
    for net_other, plan_other in ((net_ou_d1, plan_ou_d1), (net_ou_d2, plan_ou_d2)):
        sw_other = ir.SweepRunner(net_other, plan_other, cfg_sw)
        with pytest.raises(ValueError):
            sw_other.restore(snap_c)

    # 11b. IrCheckpoint split+restore with discrete stimulus continuation (stim_t0=0.0 + offset).
    full_temp = np.linspace(0.5, 2.7, 12, dtype=np.float32)

    def _make_disc_runner(temp_slice: np.ndarray, offset: int):
        st = ir.StimSpec(
            target=ir.StimTarget.StateDerivative,
            target_indices=[0],
            spatial_weights=np.array([1.0, -0.5], dtype=np.float32),
            discrete_temporal=temp_slice,
            stim_dt=0.1,
            stim_t0=0.0,
            discrete_step_offset=offset,
        )
        sn = ir.SubnetSpec(
            name="lin_disc",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.1,
            integrator=ir.IntegratorKind.Heun,
            params=np.array([-0.5], dtype=np.float32),
            stimuli=[st],
        )
        net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        plan = ir.plan_monitors(
            net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
        )
        return ir.IrRunner(net, plan)

    x0 = np.array([[[0.25], [-0.35]]], dtype=np.float32)
    r_ref = _make_disc_runner(full_temp, 0)
    r_ref.set_initial_state(0, x0)
    [(t_ref, y_ref)] = r_ref.run(12)

    r_p1 = _make_disc_runner(full_temp[:5], 0)
    r_p1.set_initial_state(0, x0)
    r_p1.advance(5)
    [(t1, y1)] = r_p1.drain()
    ckpt = ir.IrCheckpoint.from_bytes(r_p1.snapshot().to_bytes())

    r_p2 = _make_disc_runner(full_temp[5:], 5)
    r_p2.restore(ckpt)
    r_p2.advance(7)
    [(t2, y2)] = r_p2.drain()

    np.testing.assert_array_equal(np.concatenate([t1, t2]), t_ref)
    np.testing.assert_array_equal(np.concatenate([y1, y2], axis=0), y_ref)


# ---------------------------------------------------------------------------
# 12. R1-T1 / R1-T3 / R1-B12: Stiff models, 4 surfaces, equations, order stats
# ---------------------------------------------------------------------------


def test_r1_t1_t3_b12_stiff_models_missing_surfaces_equations_and_order_stats():
    """Verify multi-second stiff models, 4 non-LC surface models, equations & extreme order_stats."""
    # 12a. Multi-second (2.5 s) regime invariants on 7 stiff / precision-island models.
    w2 = np.array([[0.0, 0.35], [0.25, 0.0]], dtype=np.float64)
    d2 = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float64)
    sim_len_ms = 2500.0
    mon_period_ms = 5.0  # 500 samples @ fs = 200 Hz
    fs_hz = 1000.0 / mon_period_ms
    drop_n = 100  # drop initial 0.5 s transient

    stiff_specs = [
        ("KIonEx", lambda: models.KIonEx(), 0.1, 0.01),
        ("ZerlautAdaptationFirstOrder", lambda: models.ZerlautAdaptationFirstOrder(), 0.5, 0.05),
        ("ZerlautAdaptationSecondOrder", lambda: models.ZerlautAdaptationSecondOrder(), 0.5, 0.05),
        (
            "CerebellarMF",
            lambda: models.CerebellarMF(
                external_input_ex_ex=np.array([0.05]),
                use_legacy_goc_e_e=np.array([False]),
            ),
            0.5,
            1e-4,
        ),
        ("JansenRit", lambda: models.JansenRit(), 0.5, 0.05),
        ("ReducedWongWangExcInh", lambda: models.ReducedWongWangExcInh(), 0.5, 0.05),
        ("Epileptor", lambda: models.Epileptor(), 0.05, 0.05),
    ]

    for idx, (mname, mfactory, dt_m, coup_a) in enumerate(stiff_specs):
        conn_p = _make_connectivity(weights=w2, delay_steps=d2, dt=dt_m)
        conn_p.set_idelays(dt_m)
        horizon = int(conn_p.horizon)
        m_probe = mfactory()
        m_probe.configure()
        ic_m = _make_interior_ic(m_probe, n_nodes=2, horizon=horizon, seed=1200 + idx)
        sv_lo, sv_hi = _extract_sv_bounds(m_probe, int(m_probe.nvar))

        def _build_stiff(backend_name: str, _mf=mfactory, _dt=dt_m, _ca=coup_a, _ic=ic_m):
            return ClassicSimulator(
                connectivity=_make_connectivity(weights=w2, delay_steps=d2, dt=_dt),
                model=_mf(),
                coupling=coupling.Linear(a=np.array([_ca]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=_dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.TemporalAverage(period=mon_period_ms)],
                simulation_length=sim_len_ms,
                backend=backend_name,
            ).configure()

        sim_py = _build_stiff("python")
        sim_cpp = _build_stiff("cpp")
        [(_, y_py)] = sim_py.run()
        [(_, y_cpp)] = sim_cpp.run()

        assert sim_cpp.last_run_diagnostics["executor"] == "cpp", mname
        assert np.all(np.isfinite(y_py)), f"{mname}: Python non-finite"
        assert np.all(np.isfinite(y_cpp)), f"{mname}: C++ non-finite"
        assert np.all(np.isfinite(sim_cpp.current_state)), f"{mname}: final state non-finite"

        # State-variable boundaries respected on final state.
        if sv_lo is not None:
            for si in range(int(m_probe.nvar)):
                if np.isfinite(sv_lo[si]):
                    assert np.all(sim_cpp.current_state[si] >= sv_lo[si] - 1e-5), mname
        if sv_hi is not None:
            for si in range(int(m_probe.nvar)):
                if np.isfinite(sv_hi[si]):
                    assert np.all(sim_cpp.current_state[si] <= sv_hi[si] + 1e-5), mname

        seg_py = y_py[drop_n:, 0, :, 0]
        seg_cpp = y_cpp[drop_n:, 0, :, 0]
        scale = max(1.0, float(np.max(np.abs(seg_py))))
        np.testing.assert_allclose(
            seg_cpp.mean(axis=0),
            seg_py.mean(axis=0),
            rtol=0.05,
            atol=0.05 * scale,
            err_msg=f"{mname}: mean mismatch",
        )
        np.testing.assert_allclose(
            seg_cpp.std(axis=0),
            seg_py.std(axis=0),
            rtol=0.10,
            atol=0.05 * scale,
            err_msg=f"{mname}: std mismatch",
        )

        # Welch spectral stats parity (and peak frequency parity when oscillatory).
        st_py = np.asarray(
            cph_features.compute_feature(seg_py, "spectrum_stats", fs=fs_hz),
            dtype=np.float64,
        )
        st_cpp = np.asarray(
            cph_features.compute_feature(seg_cpp, "spectrum_stats", fs=fs_hz),
            dtype=np.float64,
        )
        assert np.all(np.isfinite(st_cpp)), f"{mname}: non-finite spectrum_stats"
        for node_i in range(2):
            if float(seg_py[:, node_i].std()) > 1e-3 and float(st_py[1, node_i]) > 1e-6:
                f_py = float(st_py[0, node_i])
                f_cpp = float(st_cpp[0, node_i])
                assert abs(f_cpp - f_py) <= max(2.0, 0.15 * f_py), (
                    f"{mname} node {node_i}: Welch peak {f_cpp} Hz vs {f_py} Hz"
                )

    # 12b. Missing 4 non-LC cortical surface models parity vs Python.
    dt_s = 0.05
    n_steps_s = 10
    conn_sp = _make_connectivity(dt=dt_s)
    conn_sp.set_idelays(dt_s)
    horizon_s = int(conn_sp.horizon)
    surface_factories = [
        ("EpileptorCodim3", lambda: models.EpileptorCodim3()),
        ("EpileptorCodim3SlowMod", lambda: models.EpileptorCodim3SlowMod()),
        ("GastSchmidtKnosche_SD", lambda: models.GastSchmidtKnosche_SD()),
        ("GastSchmidtKnosche_SF", lambda: models.GastSchmidtKnosche_SF()),
    ]
    for idx, (sname, sfactory) in enumerate(surface_factories):
        m_p = sfactory()
        m_p.configure()
        ic_s = _make_interior_ic(m_p, n_nodes=6, horizon=horizon_s, seed=1300 + idx)

        def _build_surf_sim(backend_name: str, _sf=sfactory, _ic=ic_s):
            conn = _make_connectivity(dt=dt_s)
            ctx = _make_synthetic_cortex(conn, coupling_strength=0.5)
            return ClassicSimulator(
                connectivity=conn,
                surface=ctx,
                model=_sf(),
                coupling=coupling.Linear(a=np.array([0.01]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt_s),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps_s * dt_s,
                backend=backend_name,
            ).configure()

        [(t_py, y_py)] = _build_surf_sim("python").run(n_steps=n_steps_s)
        sim_cpp = _build_surf_sim("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps_s)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp", sname
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py, rtol=2e-3, atol=1e-4, err_msg=sname)

    # 12c. MixtureOfGammas(a=200) + FirstOrderVolterra all 3 discriminant branches + x < 0 guard.
    def _eval_cpp_equation(eq_spec: ir.EquationSpec, x_val: float) -> float:
        st = ir.StimSpec(
            target=ir.StimTarget.StateDerivative,
            target_indices=[0],
            spatial_weights=np.array([1.0], dtype=np.float32),
            use_analytic_temporal=True,
            temporal_eq=eq_spec,
            stim_dt=1.0,
            stim_t0=float(x_val),
        )
        sn = ir.SubnetSpec(
            name="eq_probe",
            model_name="Linear",
            n_nodes=1,
            n_modes=1,
            dt=1.0,
            integrator=ir.IntegratorKind.Euler,
            params=np.array([0.0], dtype=np.float32),
            stimuli=[st],
        )
        net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        plan = ir.plan_monitors(
            net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
        )
        runner = ir.IrRunner(net, plan)
        runner.set_initial_state(0, np.zeros((1, 1, 1), dtype=np.float32))
        [(_, y)] = runner.run(1)
        return float(y[0, 0, 0, 0])

    # MixtureOfGammas with large a1=200, a2=210 (finite via lgamma, no tgamma overflow).
    eq_mg = ir.EquationSpec(
        kind=ir.EquationKind.MixtureOfGammas,
        params=[200.0, 210.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0],
    )
    val_mg = _eval_cpp_equation(eq_mg, 200.0)
    ref_mg = math.exp(199.0 * math.log(200.0) - 200.0 - math.lgamma(200.0)) - 0.4 * math.exp(
        209.0 * math.log(200.0) - 200.0 - math.lgamma(210.0)
    )
    assert math.isfinite(val_mg) and val_mg > 0.0
    assert abs(val_mg - ref_mg) <= 1e-5

    # FirstOrderVolterra: disc > 0, disc == 0, disc < 0, and x < 0 guard.
    eq_fov_pos = ir.EquationSpec(
        kind=ir.EquationKind.FirstOrderVolterra,
        params=[0.8, 0.4, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0],
    )
    disc_pos = 1.0 / 0.4 - 1.0 / (4.0 * 0.8 * 0.8)
    omega_pos = math.sqrt(disc_pos)
    ref_pos = (1.0 / 3.0) * math.exp(-0.5 / 0.8) * (math.sin(omega_pos) / omega_pos)
    assert abs(_eval_cpp_equation(eq_fov_pos, 1.0) - ref_pos) <= 1e-5
    assert _eval_cpp_equation(eq_fov_pos, -1.5) == 0.0

    eq_fov_zero = ir.EquationSpec(
        kind=ir.EquationKind.FirstOrderVolterra,
        params=[1.0, 4.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0],
    )
    ref_zero = (1.0 / 3.0) * math.exp(-1.0) * 2.0
    assert abs(_eval_cpp_equation(eq_fov_zero, 2.0) - ref_zero) <= 1e-5

    eq_fov_neg = ir.EquationSpec(
        kind=ir.EquationKind.FirstOrderVolterra,
        params=[0.5, 2.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0],
    )
    beta_neg = math.sqrt(0.5)
    ref_neg = (1.0 / (6.0 * beta_neg)) * (
        math.exp((beta_neg - 1.0) * 2.0) - math.exp((-beta_neg - 1.0) * 2.0)
    )
    assert abs(_eval_cpp_equation(eq_fov_neg, 2.0) - ref_neg) <= 1e-5

    # 12d. compute_order_stats on [-1e308, 1e308] alongside normal [1, 2, 3, 4] series.
    ts_extreme = np.array(
        [
            [-1e308, 1.0],
            [1e308, 2.0],
            [-1e308, 3.0],
            [1e308, 4.0],
        ],
        dtype=np.float64,
    )
    ord_dict = dict(
        cph_features.compute_features(
            ts_extreme, ["median", "mad", "median_abs_dev", "iqr", "entropy"]
        )
    )
    assert np.isfinite(ord_dict["entropy"][0])
    assert ord_dict["median"][1] == pytest.approx(2.5, abs=1e-12)
    assert ord_dict["mad"][1] == pytest.approx(1.0, abs=1e-12)
    assert ord_dict["median_abs_dev"][1] == pytest.approx(1.0, abs=1e-12)
    assert ord_dict["iqr"][1] == pytest.approx(1.5, abs=1e-12)
    assert np.isfinite(ord_dict["entropy"][1]) and ord_dict["entropy"][1] > 0.0
