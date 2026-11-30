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

"""Regression test suite for ``review_r0_carbon.md`` Blockers, Gaps & Blind Spots.

Fast, deterministic, self-contained verification covering:
  - B1: ``Bold`` & ``BoldRegionROI`` HRF buffer (``_stock`` / ``_interim_stock``)
    continuation parity and HDF5 ``SimulationHistory`` round-trip.
  - B2: ``Projection`` / ``EEG`` / ``MEG`` mid-period continuation & ``obsnoise``
    RNG / OU state sync, plus ``run_hybrid_slice`` stochastic RNG writeback.
  - B3: Single-run ``EEG`` parity with unusable sensors and active ``obsnoise``.
  - B4: Spatialized per-node ``Coupling`` parameter rejection & ``backend="auto"`` fallback.
  - B5: ``Integrator``-level ``state_variable_boundaries`` parity.
  - B6: ``non_integrated_variables`` / ``update_state_variables_after_integration``
    rejection & ``backend="auto"`` fallback.
  - B7 & Blind Spot 2: Surface ``Simulator`` across non-local-coupling stock models
    plus ``WilsonCowan(shift_sigmoid=True)`` regional & surface parity.
  - B8: ``EpileptorCodim3`` & ``EpileptorCodim3SlowMod`` Cardano branches ``N in {1, 2, 3}``.
  - B9: ``ReducedSetFitzHughNagumo`` & ``ReducedSetHindmarshRose`` dynamic
    ``number_of_modes in {1, 2, 3, 5}`` parity & empty ``derived_data`` rejection.
  - B10 & B23: ``check_classic_cpp_support`` edge-case rejection matrix.
  - B11 & B12: Public ``hybrid.Simulator`` M5 surfaces, non-default ``ReducedSet*``
    in ``CppHybridBackend`` & ``notebook.sweep``, ``available_sweep_params()`` keys,
    and ``retain_traces=False`` for ``bold`` and ``raw`` monitors.
  - B13: Stock ``Hopfield(dynamic=1)`` C++ execution & mixed spatialized rejection.
  - B14: ``ZerlautAdaptationFirstOrder`` / ``SecondOrder`` on 10-node connectomes.
  - B18–B22, B26, G5–G7, Nit 1: Python binding safety, re-entrancy guard, pure-Python
    ``features`` fallback, analytic ``StimSpec``, zero-step preservation, ``dfungen``.
  - Blind Spot 1: 10-second long-run regime invariants (mean, std, dominant FFT freq).
  - Blind Spot 4: Restored v2 regressions (Heun clamps, scalar ``nsig`` vs ``stvar``,
    hybrid second-slot ``Stim(target_cvar=[1])``, 3-mode non-identity ``mode_map``).
"""

from __future__ import annotations

import json
import sys

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.projections import (
    ProjectionSurfaceEEG,
    ProjectionSurfaceMEG,
)
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsMEG
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.hybrid import (
    InterProjection,
    IntraProjection,
    LocalConnectivityProjection,
    NetworkSet,
    Simulator as HybridSimulator,
    Stim,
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
    notebook as cph_notebook,
)
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    check_classic_cpp_support,
    lower_classic_simulator,
    run_hybrid_slice,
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


def _run_hybrid_sim(nets, mons, sim_length, backend, ics):
    sim = HybridSimulator(
        nets=nets,
        monitors=mons,
        simulation_length=sim_length,
        backend=backend,
    )
    sim.configure()
    return sim.run(initial_conditions=ics)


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


def _deterministic_ic_for_model(
    model,
    n_nodes: int,
    horizon: int = 1,
    seed: int = 123,
) -> np.ndarray:
    """Build deterministic in-range initial conditions ``(horizon, nvar, n_nodes, n_modes)``."""
    rng = np.random.RandomState(seed)
    n_modes = int(getattr(model, "number_of_modes", 1))
    ic = np.empty((horizon, model.nvar, n_nodes, n_modes), dtype=np.float64)
    svr = model.state_variable_range
    for vi, sv in enumerate(model.state_variables):
        lo, hi = svr[sv]
        span = float(hi) - float(lo)
        # Keep comfortably inside the interior of state_variable_range.
        low = float(lo) + 0.15 * span
        high = float(hi) - 0.15 * span
        ic[:, vi, :, :] = rng.uniform(low, high, size=(horizon, n_nodes, n_modes))
    return ic


# ---------------------------------------------------------------------------
# 1. B1: Bold & BoldRegionROI continuation and HDF5 round-trip
# ---------------------------------------------------------------------------


def test_b1_bold_and_bold_region_roi_continuation_and_h5_round_trip(tmp_path):
    """Verify Bold & BoldRegionROI sync _stock/_interim_stock across continuations & H5."""
    dt = 1.0  # _interim_istep = 4, period = 20.0 -> istep = 20
    n_part1 = 22  # emits at step 20 and leaves 2 samples in _interim_stock
    n_part2 = 18  # completes interim window and emits at step 40
    n_total = n_part1 + n_part2

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    ic = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.35, -0.25, 0.55]) + 0.04 * t

    def _build_bold_sim(ic_arr, backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.05])),
            coupling=coupling.Linear(a=np.array([0.08]), b=np.array([0.02])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Bold(period=20.0, hrf_length=200.0)],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    # 1a. Regional Bold 2-part mid-interim continuation vs uninterrupted Python.
    sim_py = _build_bold_sim(ic, "python")
    [(t_py, y_py)] = sim_py.run(n_steps=n_total)

    sim_cpp = _build_bold_sim(ic, "cpp")
    [(t1, y1)] = sim_cpp.run(n_steps=n_part1)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    bold_mon = sim_cpp.monitors[0]
    assert np.any(bold_mon._stock != 0.0), "Bold._stock must be non-zero after part 1"
    assert np.any(
        bold_mon._interim_stock != 0.0
    ), "Bold._interim_stock must be non-zero after part 1"

    [(t2, y2)] = sim_cpp.run(n_steps=n_part2)
    t_cpp = np.concatenate([t1, t2])
    y_cpp = np.concatenate([y1, y2], axis=0)
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=2e-4, atol=1e-5)

    # 1b. Surface BoldRegionROI 2-part continuation on 6-vertex synthetic Cortex.
    ic_surf = np.zeros((horizon, 2, 6, 1), dtype=np.float64)
    for t in range(horizon):
        ic_surf[t, 0, :, 0] = np.linspace(0.2, 0.7, 6) + 0.02 * t
        ic_surf[t, 1, :, 0] = np.linspace(-0.3, 0.2, 6) - 0.01 * t

    def _build_bold_roi_sim(backend: str):
        conn = _make_connectivity(dt=dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=0.4)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V",)),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_surf.copy(),
            monitors=[monitors.BoldRegionROI(period=20.0, hrf_length=200.0)],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    sim_roi_py = _build_bold_roi_sim("python")
    [(t_roi_py, y_roi_py)] = sim_roi_py.run(n_steps=n_total)

    sim_roi_cpp = _build_bold_roi_sim("cpp")
    [(tr1, yr1)] = sim_roi_cpp.run(n_steps=n_part1)
    assert sim_roi_cpp.last_run_diagnostics["executor"] == "cpp"
    assert np.any(sim_roi_cpp.monitors[0]._stock != 0.0)
    assert np.any(sim_roi_cpp.monitors[0]._interim_stock != 0.0)
    [(tr2, yr2)] = sim_roi_cpp.run(n_steps=n_part2)

    t_roi_cpp = np.concatenate([tr1, tr2])
    y_roi_cpp = np.concatenate([yr1, yr2], axis=0)
    assert y_roi_cpp.shape[2] == 3  # 3 ROIs pooled from 6 vertices
    np.testing.assert_array_equal(t_roi_cpp, t_roi_py)
    np.testing.assert_allclose(y_roi_cpp, y_roi_py, rtol=3e-4, atol=2e-5)

    # 1c. HDF5 SimulationHistory write -> fresh reload -> continue with Bold.
    n_h5_1 = 20
    n_h5_2 = 20
    sim_a = _build_bold_sim(ic, "cpp")
    [(th1, yh1)] = sim_a.run(n_steps=n_h5_1)
    assert np.any(sim_a.monitors[0]._stock != 0.0)

    h5_path = tmp_path / "b1_bold_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        h5f.create_dataset(
            "monitor_stock_1", data=np.asarray(sim_a.monitors[0]._stock)
        )
        h5f.create_dataset(
            "monitor_interim_stock_1",
            data=np.asarray(sim_a.monitors[0]._interim_stock),
        )
        h5f.attrs["monitor_names"] = json.dumps(["Bold"])

    ic_decoy = np.full_like(ic, -7.5)
    sim_b = _build_bold_sim(ic_decoy, "cpp")
    with h5py.File(h5_path, "r") as h5f:
        sim_b.history.initialize(np.asarray(h5f["history"][()]))
        sim_b.current_step = int(h5f.attrs["current_step"])
        sim_b.current_state = np.asarray(h5f["current_state"][()]).copy()
        sim_b.monitors[0]._stock = np.asarray(h5f["monitor_stock_1"][()]).copy()
        sim_b.monitors[0]._interim_stock = np.asarray(
            h5f["monitor_interim_stock_1"][()]
        ).copy()

    [(th2, yh2)] = sim_b.run(n_steps=n_h5_2)
    t_h5 = np.concatenate([th1, th2])
    y_h5 = np.concatenate([yh1, yh2], axis=0)
    np.testing.assert_array_equal(t_h5, t_py)
    np.testing.assert_allclose(y_h5, y_py, rtol=2e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. B2: Projection / EEG / MEG mid-period continuation & obsnoise RNG sync
# ---------------------------------------------------------------------------


def test_b2_projection_eeg_meg_continuation_and_obsnoise_rng_sync():
    """Verify mid-period EEG/MEG continuation, obsnoise RNG/OU sync, and run_hybrid_slice writeback."""
    dt = 0.05
    period = 0.5  # istep = 10
    # With horizon=4, current_step starts at 3, so 5 steps advances to step 8 (< 10)
    # strictly mid-period before step 10 emits the first sample.
    splits = (5, 15, 10)
    n_total = sum(splits)

    gain_eeg = np.array(
        [
            [1.0, -0.4, 0.7],
            [0.3, 0.8, -0.5],
            [-0.6, 0.5, 0.9],
            [0.2, -0.7, 0.4],
        ],
        dtype=np.float64,
    )
    gain_meg = np.array(
        [
            [0.6, -0.2, 0.8],
            [-0.5, 0.9, 0.1],
            [0.3, 0.4, -0.7],
        ],
        dtype=np.float64,
    )

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.4, -0.25, 0.6]) + 0.02 * t
        ic[t, 1, :, 0] = np.array([-0.15, 0.35, -0.2]) - 0.01 * t

    def _build_proj_sim(backend: str):
        conn = _make_connectivity(dt=dt)
        rm = RegionMapping(array_data=np.array([0, 1, 2], dtype=np.int32))
        sens_eeg = SensorsEEG(
            labels=np.array(["e0", "e1", "e2", "e3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, True, True, True]),
        )
        mon_eeg = monitors.EEG(
            period=period,
            sensors=sens_eeg,
            projection=ProjectionSurfaceEEG(projection_data=gain_eeg.copy()),
            region_mapping=rm,
            reference="average",
            obsnoise=noise.Additive(nsig=np.array([0.05]), noise_seed=101),
            variables_of_interest=np.array([0]),
        )

        sens_meg = SensorsMEG(
            labels=np.array(["m0", "m1", "m2"]),
            locations=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            orientations=np.eye(3, dtype=np.float64),
        )
        mon_meg = monitors.MEG(
            period=period,
            sensors=sens_meg,
            projection=ProjectionSurfaceMEG(projection_data=gain_meg.copy()),
            region_mapping=rm,
            obsnoise=noise.Additive(
                nsig=np.array([0.04]), ntau=0.5, noise_seed=202
            ),
            variables_of_interest=np.array([0]),
        )

        return ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[mon_eeg, mon_meg],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    sim_py = _build_proj_sim("python")
    py_outs = sim_py.run(n_steps=n_total)

    sim_cpp = _build_proj_sim("cpp")
    eeg_rng_before = sim_cpp.monitors[0].obsnoise.random_stream.get_state()
    meg_rng_before = sim_cpp.monitors[1].obsnoise.random_stream.get_state()

    part_outs = []
    for k, n_s in enumerate(splits):
        out_k = sim_cpp.run(n_steps=n_s)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        part_outs.append(out_k)
        if k == 0:
            # Mid-period (7 < 10): zero emissions, non-zero partial accumulator _state.
            assert out_k[0][0].size == 0
            assert np.any(sim_cpp.monitors[0]._state != 0.0)
            assert np.any(sim_cpp.monitors[1]._state != 0.0)

    # Confirm RNG streams actually advanced and were written back.
    eeg_rng_after = sim_cpp.monitors[0].obsnoise.random_stream.get_state()
    meg_rng_after = sim_cpp.monitors[1].obsnoise.random_stream.get_state()
    assert not np.array_equal(eeg_rng_before[1], eeg_rng_after[1]) or (
        eeg_rng_before[2] != eeg_rng_after[2]
    )
    assert not np.array_equal(meg_rng_before[1], meg_rng_after[1]) or (
        meg_rng_before[2] != meg_rng_after[2]
    )

    for mi in range(2):
        t_cpp = np.concatenate([po[mi][0] for po in part_outs if po[mi][0].size > 0])
        y_cpp = np.concatenate([po[mi][1] for po in part_outs if po[mi][0].size > 0], axis=0)
        t_py, y_py = py_outs[mi]
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py, rtol=3e-4, atol=2e-5)

    # Verify run_hybrid_slice writes back stochastic sn.scheme.noise.random_stream & _eta.
    stoch_noise = noise.Additive(nsig=np.array([0.05]), ntau=0.5, noise_seed=303)
    sn = Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.4])),
        scheme=integrators.HeunStochastic(dt=0.1, noise=stoch_noise),
        nnodes=2,
        projections=[],
    ).configure()
    nets = NetworkSet(subnets=[sn], projections=[]).configure()
    sn.scheme.noise.configure_coloured(dt=0.1, shape=(1, 2, 1))
    rng_before = sn.scheme.noise.random_stream.get_state()
    eta_before = sn.scheme.noise._eta.copy()

    run_hybrid_slice(
        nets,
        10,
        initial_states=[np.array([[[0.5], [-0.3]]], dtype=np.float64)],
        monitors=[monitors.Raw()],
        rng_mode="numpy",
    )
    rng_after = sn.scheme.noise.random_stream.get_state()
    assert not np.array_equal(rng_before[1], rng_after[1]) or (
        rng_before[2] != rng_after[2]
    )
    assert not np.array_equal(sn.scheme.noise._eta, eta_before)


# ---------------------------------------------------------------------------
# 3. B3: EEG unusable sensors with active obsnoise parity
# ---------------------------------------------------------------------------


def test_b3_eeg_unusable_sensors_with_active_obsnoise_parity():
    """Verify ClassicCompat EEG includes unusable sensor obsnoise in average reference."""
    dt = 0.05
    n_steps = 20
    gain = np.array(
        [
            [1.0, -0.5, 0.8],
            [0.9, 0.7, -0.2],  # unusable sensor row (zeroed gain, active obsnoise!)
            [-0.4, 0.6, 0.5],
            [0.3, -0.8, 1.1],
        ],
        dtype=np.float64,
    )
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 2, 3, 1), 0.3, dtype=np.float64)

    def _build(backend: str):
        conn = _make_connectivity(dt=dt)
        rm = RegionMapping(array_data=np.array([0, 1, 2], dtype=np.int32))
        sens = SensorsEEG(
            labels=np.array(["s0", "s1", "s2", "s3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, False, True, True]),
        )
        mon = monitors.EEG(
            period=4 * dt,
            sensors=sens,
            projection=ProjectionSurfaceEEG(projection_data=gain.copy()),
            region_mapping=rm,
            reference="average",
            obsnoise=noise.Additive(nsig=np.array([0.05]), noise_seed=123),
            variables_of_interest=np.array([0]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[mon],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")
    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    # Confirm unusable sensor (index 1) has non-zero obsnoise.
    assert np.max(np.abs(y_py[:, 0, 1, 0])) > 1e-3
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=3e-4, atol=2e-5)


# ---------------------------------------------------------------------------
# 4. B4: Spatialized coupling parameters rejected & backend="auto" fallback
# ---------------------------------------------------------------------------


def test_b4_spatialized_coupling_params_rejected_and_auto_fallback():
    """Verify heterogeneous per-node coupling params fail fast on cpp and fall back on auto."""
    dt = 0.1
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 1, 3, 1), 0.5, dtype=np.float64)

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(
                a=np.array([[0.1], [0.2], [0.3]]), b=np.array([0.0])
            ),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    supported, reasons = check_classic_cpp_support(sim_py)
    assert supported is False
    assert reasons

    sim_cpp = _build("cpp")
    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=10)

    sim_auto = _build("auto")
    [(t_py, y_py)] = sim_py.run(n_steps=10)
    [(t_auto, y_auto)] = sim_auto.run(n_steps=10)
    assert sim_auto.last_run_diagnostics["executor"] == "python"
    assert sim_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(t_auto, t_py)
    np.testing.assert_array_equal(y_auto, y_py)


# ---------------------------------------------------------------------------
# 5. B5: Integrator-level state_variable_boundaries parity
# ---------------------------------------------------------------------------


def test_b5_integrator_level_state_variable_boundaries_parity():
    """Verify bounds set solely on Integrator (not Model) clamp identically in C++ and Python."""
    dt = 0.05
    n_steps = 25
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 1, 3, 1), 0.45, dtype=np.float64)

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([0.5])),
            coupling=coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(
                dt=dt,
                bounded_state_variable_indices=np.array([0]),
                state_variable_boundaries=np.array([[0.0, 0.5]]),
            ),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")
    assert sim_cpp.model.state_variable_boundaries is None

    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    # Verify upper bound 0.5 was actually hit and enforced!
    assert float(np.max(y_cpp)) <= 0.5 + 1e-6
    assert float(np.max(y_cpp)) >= 0.5 - 1e-5
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. B6: non_integrated_variables & update hooks rejected + auto fallback
# ---------------------------------------------------------------------------


def test_b6_non_integrated_variables_rejected_and_auto_fallback():
    """Verify has_nonint_vars and update_state_variables_after_integration fall back cleanly."""
    dt = 0.1
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    # 6a. Model with non_integrated_variables (has_nonint_vars == True).
    class _NonIntModel(models.Generic2dOscillator):
        non_integrated_variables = ["W"]

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return -0.5 * state_variables + coupling[0:1]

        def update_state_variables_after_integration(self, state_variables):
            state_variables[1] = state_variables[0] * 0.5
            return state_variables

    ic_ni = np.full((horizon, 2, 3, 1), 0.4, dtype=np.float64)

    def _build_ni(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=_NonIntModel(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_ni.copy(),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend=backend,
        ).configure()

    sim_ni_py = _build_ni("python")
    assert bool(sim_ni_py.model.has_nonint_vars) is True
    supported_ni, reasons_ni = check_classic_cpp_support(sim_ni_py)
    assert supported_ni is False
    assert reasons_ni

    with pytest.raises(NotImplementedError):
        _build_ni("cpp").run(n_steps=10)

    sim_ni_auto = _build_ni("auto")
    [(t_py, y_py)] = sim_ni_py.run(n_steps=10)
    [(t_auto, y_auto)] = sim_ni_auto.run(n_steps=10)
    assert sim_ni_auto.last_run_diagnostics["executor"] == "python"
    assert sim_ni_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(y_auto, y_py)

    # 6b. Stock Linear subclass overriding ONLY update_state_variables_after_integration.
    class _PostUpdateLinear(models.Linear):
        def update_state_variables_after_integration(self, state_variables):
            return state_variables + 0.01

    ic_pu = np.full((horizon, 1, 3, 1), 0.25, dtype=np.float64)

    def _build_pu(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=_PostUpdateLinear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_pu.copy(),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend=backend,
        ).configure()

    sim_pu_py = _build_pu("python")
    supported_pu, reasons_pu = check_classic_cpp_support(sim_pu_py)
    assert supported_pu is False
    assert reasons_pu

    with pytest.raises(NotImplementedError):
        _build_pu("cpp").run(n_steps=10)

    sim_pu_auto = _build_pu("auto")
    [(_, y_pu_py)] = sim_pu_py.run(n_steps=10)
    [(_, y_pu_auto)] = sim_pu_auto.run(n_steps=10)
    assert sim_pu_auto.last_run_diagnostics["executor"] == "python"
    assert sim_pu_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(y_pu_auto, y_pu_py)


# ---------------------------------------------------------------------------
# 7. B7 & Blind Spot 2: Surface Simulator on non-LC models & WilsonCowan shift_sigmoid
# ---------------------------------------------------------------------------


def test_b7_surface_simulator_all_11_non_lc_models_and_wilson_cowan_shift_sigmoid():
    """Verify non-local-coupling models run cleanly on surfaces & WilsonCowan(shift_sigmoid=True) parity."""
    dt = 0.05
    n_steps = 10
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    non_lc_factories = [
        ("MontbrioPazoRoxin", lambda: models.MontbrioPazoRoxin()),
        ("Hopfield", lambda: models.Hopfield()),
        ("CoombesByrne", lambda: models.CoombesByrne()),
        ("CoombesByrne2D", lambda: models.CoombesByrne2D()),
        ("DumontGutkin", lambda: models.DumontGutkin()),
        ("GastSollaKennedy", lambda: models.GastSollaKennedy()),
        ("CerebellarMF", lambda: models.CerebellarMF()),
    ]

    for idx, (name, factory) in enumerate(non_lc_factories):
        m_probe = factory()
        m_probe.configure()
        ic = _deterministic_ic_for_model(m_probe, n_nodes=6, horizon=horizon, seed=500 + idx)

        def _build_surf(backend: str, _factory=factory, _ic=ic):
            conn = _make_connectivity(dt=dt)
            ctx = _make_synthetic_cortex(conn, coupling_strength=0.5)
            return ClassicSimulator(
                connectivity=conn,
                surface=ctx,
                model=_factory(),
                coupling=coupling.Linear(a=np.array([0.01]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        sim_py = _build_surf("python")
        sim_cpp = _build_surf("cpp")
        sim_auto = _build_surf("auto")

        [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        [(t_auto, y_auto)] = sim_auto.run(n_steps=n_steps)

        assert sim_cpp.last_run_diagnostics["executor"] == "cpp", name
        assert sim_auto.last_run_diagnostics["executor"] == "cpp", name
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py, rtol=2e-3, atol=1e-4, err_msg=name)
        np.testing.assert_array_equal(y_auto, y_cpp)

    # Blind Spot 2: WilsonCowan(shift_sigmoid=True) on regional AND surface Simulator.
    for is_surface in (False, True):
        n_nodes = 6 if is_surface else 3
        wc_probe = models.WilsonCowan(
            shift_sigmoid=np.array([True]), variables_of_interest=("E", "I")
        )
        wc_probe.configure()
        ic_wc = _deterministic_ic_for_model(
            wc_probe, n_nodes=n_nodes, horizon=horizon, seed=610 + int(is_surface)
        )

        def _build_wc(backend: str, _surf=is_surface, _ic=ic_wc):
            conn = _make_connectivity(dt=dt)
            ctx = _make_synthetic_cortex(conn, coupling_strength=0.6) if _surf else None
            return ClassicSimulator(
                connectivity=conn,
                surface=ctx,
                model=models.WilsonCowan(
                    shift_sigmoid=np.array([True]),
                    variables_of_interest=("E", "I"),
                ),
                coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_py, y_py)] = _build_wc("python").run(n_steps=n_steps)
        sim_cpp = _build_wc("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=1e-3, atol=1e-4, err_msg=f"WC shift_sigmoid surf={is_surface}"
        )


# ---------------------------------------------------------------------------
# 8. B8: EpileptorCodim3 & EpileptorCodim3SlowMod Cardano branches N in {1, 2, 3}
# ---------------------------------------------------------------------------


def test_b8_epileptor_codim3_all_cardano_branches_N1_N2_N3():
    """Verify EpileptorCodim3 & EpileptorCodim3SlowMod match Python across N=1,2,3 (disc>0)."""
    dt = 0.05
    n_steps = 15
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    for branch_n in (1, 2, 3):
        # 8a. EpileptorCodim3 with negative mu2 so disc = mu1^2/4 - mu2^3/27 > 0.
        m_c3 = models.EpileptorCodim3(
            N=np.array([branch_n]),
            mu2_start=np.array([-0.05]),
            mu2_stop=np.array([-0.05]),
            variables_of_interest=("x", "y", "z"),
        )
        m_c3.configure()
        ic_c3 = _deterministic_ic_for_model(m_c3, n_nodes=3, horizon=horizon, seed=700 + branch_n)

        def _build_c3(backend: str, _n=branch_n, _ic=ic_c3):
            return ClassicSimulator(
                connectivity=_make_connectivity(dt=dt),
                model=models.EpileptorCodim3(
                    N=np.array([_n]),
                    mu2_start=np.array([-0.05]),
                    mu2_stop=np.array([-0.05]),
                    variables_of_interest=("x", "y", "z"),
                ),
                coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_py, y_py)] = _build_c3("python").run(n_steps=n_steps)
        sim_cpp = _build_c3("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=2e-3, atol=1e-3, err_msg=f"EpileptorCodim3 N={branch_n}"
        )

        # 8b. EpileptorCodim3SlowMod (mu2_Bend = -0.02792 -> disc > 0).
        m_sm = models.EpileptorCodim3SlowMod(
            N=np.array([branch_n]),
            mu2_Bend=np.array([-0.02792]),
            variables_of_interest=("x", "y", "z"),
        )
        m_sm.configure()
        ic_sm = _deterministic_ic_for_model(m_sm, n_nodes=3, horizon=horizon, seed=750 + branch_n)

        def _build_sm(backend: str, _n=branch_n, _ic=ic_sm):
            return ClassicSimulator(
                connectivity=_make_connectivity(dt=dt),
                model=models.EpileptorCodim3SlowMod(
                    N=np.array([_n]),
                    mu2_Bend=np.array([-0.02792]),
                    variables_of_interest=("x", "y", "z"),
                ),
                coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_sm_py, y_sm_py)] = _build_sm("python").run(n_steps=n_steps)
        sim_sm_cpp = _build_sm("cpp")
        [(t_sm_cpp, y_sm_cpp)] = sim_sm_cpp.run(n_steps=n_steps)
        assert sim_sm_cpp.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_array_equal(t_sm_cpp, t_sm_py)
        np.testing.assert_allclose(
            y_sm_cpp,
            y_sm_py,
            rtol=2e-3,
            atol=1e-3,
            err_msg=f"EpileptorCodim3SlowMod N={branch_n}",
        )


# ---------------------------------------------------------------------------
# 9. B9: ReducedSet* dynamic number_of_modes in {1, 2, 3, 5}
# ---------------------------------------------------------------------------


def test_b9_reducedset_dynamic_n_modes_1_2_3_5():
    """Verify ReducedSetFitzHughNagumo & ReducedSetHindmarshRose for n_modes in {1,2,3,5}."""
    dt = 0.01
    n_steps = 12
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    for cls in (models.ReducedSetFitzHughNagumo, models.ReducedSetHindmarshRose):
        for n_modes in (1, 2, 3, 5):
            m_probe = cls()
            m_probe.number_of_modes = n_modes
            m_probe.configure()
            ic = _deterministic_ic_for_model(
                m_probe, n_nodes=3, horizon=horizon, seed=800 + n_modes
            )

            def _build(backend: str, _cls=cls, _nm=n_modes, _ic=ic):
                m = _cls()
                m.number_of_modes = _nm
                return ClassicSimulator(
                    connectivity=_make_connectivity(dt=dt),
                    model=m,
                    coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.0])),
                    integrator=integrators.HeunDeterministic(dt=dt),
                    initial_conditions=_ic.copy(),
                    monitors=[monitors.Raw()],
                    simulation_length=n_steps * dt,
                    backend=backend,
                ).configure()

            [(t_py, y_py)] = _build("python").run(n_steps=n_steps)
            sim_cpp = _build("cpp")
            [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
            assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
            assert y_cpp.shape[-1] == n_modes
            np.testing.assert_array_equal(t_cpp, t_py)
            np.testing.assert_allclose(
                y_cpp,
                y_py,
                rtol=2e-3,
                atol=1e-4,
                err_msg=f"{cls.__name__} n_modes={n_modes}",
            )

    # ir.compile_network must reject empty derived_data when n_modes == 5.
    fhn_info = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    assert fhn_info is not None
    sn = ir.SubnetSpec(
        name="fhn5",
        model_name="ReducedSetFitzHughNagumo",
        n_nodes=2,
        n_modes=5,
        dt=0.05,
        params=np.ones(int(fhn_info.n_parm), dtype=np.float32),
        derived_data=np.zeros(0, dtype=np.float32),
    )
    ns = ir.NetworkSpec(subnets=[sn], projections=[])
    with pytest.raises(ValueError):
        ir.compile_network(ns)


# ---------------------------------------------------------------------------
# 10. B10 & B23: check_classic_cpp_support edge cases
# ---------------------------------------------------------------------------


def test_b10_b23_check_classic_cpp_support_edge_cases():
    """Verify check_classic_cpp_support rejects unconfigured & invalid classic configs."""
    dt = 0.1
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic_1 = np.full((int(conn_probe.horizon), 1, 3, 1), 0.3, dtype=np.float64)

    # 10a. Unconfigured Simulator (before .configure()).
    sim_unconf = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=[monitors.Raw()],
        backend="cpp",
    )
    ok, reasons = check_classic_cpp_support(sim_unconf)
    assert ok is False and reasons

    # 10b. Out-of-range model.cvar.
    sim_bad_cvar = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    sim_bad_cvar.model.cvar = np.array([99], dtype=np.int32)
    ok, reasons = check_classic_cpp_support(sim_bad_cvar)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_bad_cvar.run(n_steps=2)

    # 10c. PreSigmoidal(dynamic=True) with len(cvar) < 2.
    sim_ps_1cvar = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.PreSigmoidal(dynamic=True),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_ps_1cvar)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_ps_1cvar.run(n_steps=2)

    # 10d. PreSigmoidal(dynamic=True) with n_modes > 1.
    fhn_2cvar = models.ReducedSetFitzHughNagumo()
    fhn_2cvar.cvar = np.array([0, 2], dtype=np.int32)
    ic_fhn = np.full((int(conn_probe.horizon), 4, 3, 3), 0.1, dtype=np.float64)
    sim_ps_modes = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=fhn_2cvar,
        coupling=coupling.PreSigmoidal(dynamic=True),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_fhn.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_ps_modes)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_ps_modes.run(n_steps=2)

    # 10e. SigmoidalJansenRit with len(cvar) != 2.
    sim_sjr = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.SigmoidalJansenRit(),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_sjr)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_sjr.run(n_steps=2)

    # 10f. Bold with dt = 5.0 > 4.0 (_interim_istep == 0).
    sim_bold_dt5 = ClassicSimulator(
        connectivity=_make_connectivity(dt=5.0),
        model=models.Linear(gamma=np.array([-0.05])),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=5.0),
        monitors=[monitors.Bold(period=20.0, hrf_length=200.0)],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_bold_dt5)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_bold_dt5.run(n_steps=2)

    # 10g. Multiplicative(b=Gamma()) and Multiplicative(b=DoubleExponential()) (B23).
    for hrf_eq in (equations.Gamma(), equations.DoubleExponential()):
        nz_mul = noise.Multiplicative(nsig=np.array([0.01]))
        nz_mul.__dict__["b"] = hrf_eq
        sim_mul = ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunStochastic(dt=dt, noise=nz_mul),
            initial_conditions=ic_1.copy(),
            monitors=[monitors.Raw()],
            backend="cpp",
        ).configure()
        ok, reasons = check_classic_cpp_support(sim_mul)
        assert ok is False and reasons
        with pytest.raises(NotImplementedError):
            sim_mul.run(n_steps=2)


# ---------------------------------------------------------------------------
# 11. B11 & B12: Public hybrid surfaces, ReducedSet* sweeps & notebook.sweep keys
# ---------------------------------------------------------------------------


def test_b11_b12_public_hybrid_surfaces_reducedset_and_notebook_sweep_keys():
    """Verify public hybrid.Simulator surfaces, ReducedSet* sweeps, available_sweep_params & retain_traces=False."""
    dt = 0.05
    n_steps = 15

    # 11a. Public hybrid.Simulator(backend="cpp") on M5 surface Subnetwork matches Python
    #      and genuinely applies local_connectivity (differs from coupling_strength=0).
    def _build_surface_nets(strength: float) -> NetworkSet:
        conn = _make_connectivity(dt=dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=strength)
        lcp = LocalConnectivityProjection.from_cortex(ctx)
        wc = models.WilsonCowan(variables_of_interest=("E", "I"))
        intra = IntraProjection(
            weights=sp.csr_matrix(ASYM_WEIGHTS_3.copy()),
            lengths=sp.csr_matrix(conn.tract_lengths.copy()),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="cortex",
            model=wc,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=6,
            projections=[intra],
            local_connectivity=lcp,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    x0_surf = np.array(
        [
            [0.15, 0.45, 0.25, 0.60, 0.30, 0.50],
            [0.20, 0.10, 0.35, 0.25, 0.40, 0.15],
        ],
        dtype=np.float64,
    )[..., None]

    [(t_py, y_py)] = _run_hybrid_sim(
        _build_surface_nets(0.9), [monitors.Raw()], n_steps * dt, "python", [x0_surf.copy()]
    )

    [(t_cpp, y_cpp)] = _run_hybrid_sim(
        _build_surface_nets(0.9), [monitors.Raw()], n_steps * dt, "cpp", [x0_surf.copy()]
    )

    [(_, y_nolc)] = _run_hybrid_sim(
        _build_surface_nets(0.0), [monitors.Raw()], n_steps * dt, "cpp", [x0_surf.copy()]
    )

    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_cpp, y_py, rtol=2e-3, atol=1e-4)
    assert float(np.max(np.abs(y_cpp - y_nolc))) > 1e-3, (
        "local_connectivity was silently dropped in hybrid.Simulator(backend='cpp')"
    )

    # 11b. Non-default ReducedSetFitzHughNagumo(mu=1.8) in CppHybridBackend.run_network
    #      and notebook.sweep(nets, ..., **{"fhn.mu": [1.5, 2.0]}).
    def _build_fhn_nets(mu_val: float) -> NetworkSet:
        w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
        l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
        m = models.ReducedSetFitzHughNagumo(mu=np.array([mu_val]))
        intra = IntraProjection(
            weights=sp.csr_matrix(w2),
            lengths=sp.csr_matrix(l2),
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

    m_fhn_probe = models.ReducedSetFitzHughNagumo(mu=np.array([1.8]))
    m_fhn_probe.configure()
    x0_fhn = _deterministic_ic_for_model(m_fhn_probe, n_nodes=2, horizon=1, seed=901)[0]

    nets_fhn_cpp = _build_fhn_nets(1.8)
    raw_be = CppHybridBackend().run_network(
        nets_fhn_cpp,
        nstep=n_steps,
        initial_states=[x0_fhn.copy()],
        monitors=[monitors.Raw()],
    )
    _, y_be = raw_be[0][0]
    [(_, y_fhn_py)] = _run_hybrid_sim(
        _build_fhn_nets(1.8), [monitors.Raw()], n_steps * dt, "python", [x0_fhn.copy()]
    )
    # Hybrid C++ sums modes into axis -1 (size 1); Python HybridSimulator keeps
    # the summed VOI in slot 0 and zero-pads slots 1..n_modes-1.
    np.testing.assert_allclose(y_be[..., 0], y_fhn_py[..., 0], rtol=3e-3, atol=1e-3)

    sw_fhn = cph_notebook.sweep(
        _build_fhn_nets(1.8),
        n_steps,
        width=1,
        workers=1,
        monitor="raw",
        initial_states=[x0_fhn.copy()],
        **{"fhn.mu": [1.5, 2.0]},
    )
    for row_idx, mu_v in enumerate((1.5, 2.0)):
        [(_, y_ref_row)] = _run_hybrid_sim(
            _build_fhn_nets(mu_v), [monitors.Raw()], n_steps * dt, "python", [x0_fhn.copy()]
        )
        np.testing.assert_allclose(
            sw_fhn.raw["fhn"][row_idx][..., 0],
            y_ref_row[..., 0],
            rtol=3e-3,
            atol=1e-3,
            err_msg=f"notebook.sweep fhn.mu={mu_v}",
        )

    # 11c. available_sweep_params() keys ({proj}.scale, {subnet}.stim.0.scale, {subnet}.{param}).
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    conn2 = _make_connectivity(weights=w2, delay_steps=np.array([[0.0, 1.0], [1.0, 0.0]]), dt=0.1)
    sn_a = Subnetwork(
        name="a",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
        projections=[],
    ).configure()
    sn_b = Subnetwork(
        name="b",
        model=models.Linear(gamma=np.array([-0.4])),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
        projections=[],
    ).configure()
    stim_pat = patterns.StimuliRegion(
        connectivity=conn2,
        temporal=equations.Sinusoid(parameters={"amp": 1.0, "frequency": 0.1}),
        weight=np.array([1.0, 0.5]),
    )
    st_a = Stim(
        stimulus=stim_pat,
        target=sn_a,
        target_cvar=np.array([0], dtype=int),
        projection_scale=1.0,
    )
    st_a.configure(simulation_length=2.0)
    sn_a.stimuli = [st_a]
    inter = InterProjection(
        source=sn_a,
        target=sn_b,
        weights=sp.csr_matrix(w2),
        lengths=sp.csr_matrix(l2),
        cv=1.0,
        dt=0.1,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Linear(a=np.array([0.5]), b=np.array([0.0])),
    )
    nets_2 = NetworkSet(subnets=[sn_a, sn_b], projections=[inter]).configure()
    x0_2 = [
        np.array([[[0.5], [-0.3]]], dtype=np.float64),
        np.array([[[0.2], [0.4]]], dtype=np.float64),
    ]

    opts = nets_2.available_sweep_params()
    proj_scale_keys = [k for k in opts["projection"] if k.endswith(".scale")]
    stim_scale_keys = [k for k in opts["stimulus"] if k.endswith(".scale")]
    model_keys = [k for k in opts["model"] if k == "a.gamma"]
    assert proj_scale_keys, f"Expected {{proj}}.scale in {opts}"
    assert stim_scale_keys, f"Expected {{subnet}}.stim.0.scale in {opts}"
    assert model_keys, f"Expected a.gamma in {opts}"

    for key, vals in (
        (proj_scale_keys[0], [0.2, 2.5]),
        (stim_scale_keys[0], [0.1, 3.0]),
        (model_keys[0], [-0.2, -2.0]),
    ):
        sw_res = cph_notebook.sweep(
            nets_2,
            20,
            width=1,
            workers=1,
            initial_states=[x.copy() for x in x0_2],
            **{key: vals},
        )
        assert sw_res.sweep_values.shape == (2, 1)
        merged = sw_res.merged_tavg
        assert merged is not None and np.all(np.isfinite(merged))
        assert float(np.max(np.abs(merged[0] - merged[1]))) > 1e-4, (
            f"Sweeping advertised key {key!r} did not vary trajectories"
        )

    # 11d. notebook.sweep(..., retain_traces=False) drops traces for bold & raw monitors.
    sn_1 = Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=2,
        projections=[],
    ).configure()
    nets_1 = NetworkSet(subnets=[sn_1], projections=[]).configure()
    x0_1 = [np.array([[[0.5], [-0.3]]], dtype=np.float64)]

    res_bold = cph_notebook.sweep(
        nets_1,
        40,
        width=1,
        workers=1,
        monitor="bold",
        bold_period=20.0,
        retain_traces=False,
        features=["mean"],
        initial_states=[x0_1[0].copy()],
        **{"lin.gamma": [-0.1, -0.5]},
    )
    assert not res_bold.bold
    assert not res_bold.tavg
    assert res_bold.online_features is not None

    res_raw = cph_notebook.sweep(
        nets_1,
        20,
        width=1,
        workers=1,
        monitor="raw",
        retain_traces=False,
        features=["mean"],
        initial_states=[x0_1[0].copy()],
        **{"lin.gamma": [-0.1, -0.5]},
    )
    assert not res_raw.raw
    assert not res_raw.tavg
    assert res_raw.online_features is not None


# ---------------------------------------------------------------------------
# 12. B13: Hopfield(dynamic=1) classic Simulator & mixed spatialized rejection
# ---------------------------------------------------------------------------


def test_b13_hopfield_dynamic_classic_simulator_and_mixed_rejection():
    """Verify Hopfield(dynamic=1) runs on C++ and mixed spatialized dynamic falls back."""
    dt = 0.05
    n_steps = 15
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.3, -0.4, 0.5]) + 0.01 * t
        ic[t, 1, :, 0] = np.array([0.1, 0.2, -0.1]) - 0.01 * t

    def _build_dyn(backend: str, dyn_arr: np.ndarray):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Hopfield(
                dynamic=dyn_arr.copy(),
                variables_of_interest=("x", "theta"),
            ),
            coupling=coupling.PreSigmoidal(dynamic=True),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    # 12a. Uniform Hopfield(dynamic=1) executes on C++ and matches Python.
    sim_py = _build_dyn("python", np.array([1]))
    sim_cpp = _build_dyn("cpp", np.array([1]))
    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=1e-3, atol=1e-4)

    # 12b. Mixed spatialized Hopfield(dynamic=[0, 1, 0]) rejected under ClassicCompat.
    sim_mix_py = _build_dyn("python", np.array([0, 1, 0]))
    ok, reasons = check_classic_cpp_support(sim_mix_py)
    assert ok is False and reasons

    with pytest.raises(NotImplementedError):
        _build_dyn("cpp", np.array([0, 1, 0])).run(n_steps=n_steps)

    sim_mix_auto = _build_dyn("auto", np.array([0, 1, 0]))
    [(t_m_py, y_m_py)] = sim_mix_py.run(n_steps=n_steps)
    [(t_m_auto, y_m_auto)] = sim_mix_auto.run(n_steps=n_steps)
    assert sim_mix_auto.last_run_diagnostics["executor"] == "python"
    assert sim_mix_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(t_m_auto, t_m_py)
    np.testing.assert_array_equal(y_m_auto, y_m_py)


# ---------------------------------------------------------------------------
# 13. B14: Zerlaut 10-node connectome parity
# ---------------------------------------------------------------------------


def test_b14_zerlaut_10_node_connectome_parity():
    """Verify ZerlautAdaptationFirstOrder & SecondOrder run cleanly when n_nodes == 10."""
    dt = 0.2
    n_steps = 15
    rng = np.random.RandomState(1414)
    w10 = rng.uniform(0.0, 0.3, size=(10, 10))
    np.fill_diagonal(w10, 0.0)
    d10 = rng.randint(1, 4, size=(10, 10)).astype(np.float64)
    np.fill_diagonal(d10, 0.0)

    conn_probe = _make_connectivity(weights=w10, delay_steps=d10, dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    for idx, cls in enumerate(
        (models.ZerlautAdaptationFirstOrder, models.ZerlautAdaptationSecondOrder)
    ):
        m_probe = cls()
        m_probe.configure()
        ic = _deterministic_ic_for_model(m_probe, n_nodes=10, horizon=horizon, seed=1420 + idx)

        def _build(backend: str, _cls=cls, _ic=ic):
            return ClassicSimulator(
                connectivity=_make_connectivity(weights=w10, delay_steps=d10, dt=dt),
                model=_cls(),
                coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_py, y_py)] = _build("python").run(n_steps=n_steps)
        sim_cpp = _build("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        assert y_cpp.shape[2] == 10
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=2e-3, atol=1e-4, err_msg=cls.__name__
        )


# ---------------------------------------------------------------------------
# 14. B21, B22, B26, G6, G7, Nit 1 Python bindings & adapter regressions
# ---------------------------------------------------------------------------


def test_b18_b19_b20_b21_b22_b26_g5_g6_g7_python_bindings(monkeypatch):
    """Verify nanobind range/recursion checks, re-entrancy guard, features fallback, G6/G7 & dfungen."""
    # B21: to_integer_vec narrowing overflow & cyclic sequence rejection.
    ps = ir.ProjectionSpec()
    with pytest.raises((OverflowError, ValueError, IndexError)):
        ps.idelays = np.array([1 << 32], dtype=np.int64)

    ms = ir.MonitorSpec()
    with pytest.raises((OverflowError, ValueError, IndexError)):
        ms.usable_sensors = np.array([256], dtype=np.int64)

    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises((ValueError, RecursionError)):
        ps.weights = cyclic

    # B22: Re-entrant runner.drain() inside progress_cb raises RuntimeError.
    sn = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=0.1,
        params=np.array([-0.5], dtype=np.float32),
    )
    net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
    plan = ir.plan_monitors(
        net,
        [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)],
    )
    runner = ir.IrRunner(net, plan)
    runner.set_initial_state(0, np.array([[[0.5], [-0.2]]], dtype=np.float32))

    def _reentrant_cb(step_done, total_steps, cur_t_abs):
        runner.drain()
        return True

    with pytest.raises(RuntimeError):
        runner.advance(5, progress_cb=_reentrant_cb)

    # B26: Blocking _cpp_hybrid in sys.modules still allows pure-Python features.compute_features.
    import tvb.simulator.backend.cpp_hybrid as cph_pkg
    rng = np.random.RandomState(26)
    ts_sample = rng.randn(64, 3).astype(np.float64)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "tvb.simulator.backend.cpp_hybrid._cpp_hybrid", None)
        mp.delattr(cph_pkg, "_cpp_hybrid", raising=False)
        assert cph_features._get_cpp_compute_features() is None
        feats = dict(
            cph_features.compute_features(
                ts_sample, ["mean", "std", "spectrum_stats"], fs=10.0
            )
        )
        assert set(feats.keys()) == {"mean", "std", "spectrum_stats"}
        for arr in feats.values():
            assert np.all(np.isfinite(arr))

    # G6: Separable analytic stimulus (Sinusoid) sets use_analytic_temporal=True & empty discrete_temporal.
    dt = 0.1
    n_steps = 20
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 1, 3, 1), 0.25, dtype=np.float64)

    def _build_stim_sim(backend: str):
        conn = _make_connectivity(dt=dt)
        stim = patterns.StimuliRegion(
            connectivity=conn,
            temporal=equations.Sinusoid(parameters={"amp": 1.5, "frequency": 0.05}),
            weight=np.array([1.0, 0.5, 0.0]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_stim_cpp = _build_stim_sim("cpp")
    ns_stim, _, _ = lower_classic_simulator(sim_stim_cpp, n_steps=n_steps)
    assert len(ns_stim.subnets[0].stimuli) == 1
    assert ns_stim.subnets[0].stimuli[0].use_analytic_temporal is True
    assert len(ns_stim.subnets[0].stimuli[0].discrete_temporal) == 0

    [(t_st_py, y_st_py)] = _build_stim_sim("python").run(n_steps=n_steps)
    [(t_st_cpp, y_st_cpp)] = sim_stim_cpp.run(n_steps=n_steps)
    assert sim_stim_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_array_equal(t_st_cpp, t_st_py)
    np.testing.assert_allclose(y_st_cpp, y_st_py, rtol=2e-4, atol=1e-5)

    # G7: sim.run(n_steps=0) preserves float64 current_state & history.buffer bit-identically.
    ic_f64 = np.full(
        (int(conn_probe.horizon), 1, 3, 1), 1.0 / 3.0, dtype=np.float64
    )
    ic_f64[:, 0, 1, 0] = np.pi / 7.0
    ic_f64[:, 0, 2, 0] = -np.e / 11.0
    sim_zero = ClassicSimulator(
        connectivity=_make_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_f64.copy(),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="cpp",
    ).configure()
    cs_before = sim_zero.current_state.copy()
    hb_before = sim_zero.history.buffer.copy()
    [(t_z, y_z)] = sim_zero.run(n_steps=0)
    assert t_z.size == 0 and y_z.shape[0] == 0
    np.testing.assert_array_equal(sim_zero.current_state, cs_before)
    np.testing.assert_array_equal(sim_zero.history.buffer, hb_before)

    # Nit 1: dfungen rejects non-zero subscripts and bitwise operators.
    with pytest.raises(ValueError):
        dfungen.translate("arr[2]", {"arr"}, {})
    with pytest.raises(ValueError):
        dfungen.translate("(a > 0) & (b < 1)", {"a", "b"}, {})


# ---------------------------------------------------------------------------
# 15. Blind Spot 1: 10-second long-run regime invariants
# ---------------------------------------------------------------------------


def test_blind_spot1_long_run_10s_regime_invariants():
    """Run 10 s (20,000 steps) on oscillatory Generic2dOscillator & Kuramoto and check invariants."""
    dt = 0.5
    sim_len = 10000.0  # 20,000 steps
    mon_period = 5.0   # 2,000 samples @ fs = 200 Hz
    fs_hz = 1000.0 / mon_period
    transient_samples = 400  # drop first 2.0 s

    def _dominant_freq_hz(sig_1d: np.ndarray) -> float:
        x = sig_1d - np.mean(sig_1d)
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)
        spec[0] = 0.0  # exclude DC
        return float(freqs[int(np.argmax(spec))])

    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    # 15a. Generic2dOscillator in limit-cycle oscillatory regime (Table 1: a=2.0, b=-10.0, d=0.02).
    ic_g2d = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    ic_g2d[:, 0, :, 0] = np.array([0.2, -0.5, 0.8])
    ic_g2d[:, 1, :, 0] = np.array([-0.1, 0.3, -0.2])

    def _build_g2d(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(
                a=np.array([2.0]),
                b=np.array([-10.0]),
                c=np.array([0.0]),
                d=np.array([0.02]),
                I=np.array([0.0]),
                variables_of_interest=("V",),
            ),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_g2d.copy(),
            monitors=[monitors.TemporalAverage(period=mon_period)],
            simulation_length=sim_len,
            backend=backend,
        ).configure()

    [(_, y_g2d_py)] = _build_g2d("python").run()
    sim_g2d_cpp = _build_g2d("cpp")
    [(_, y_g2d_cpp)] = sim_g2d_cpp.run()
    assert sim_g2d_cpp.last_run_diagnostics["executor"] == "cpp"

    seg_py = y_g2d_py[transient_samples:, 0, :, 0]
    seg_cpp = y_g2d_cpp[transient_samples:, 0, :, 0]
    np.testing.assert_allclose(seg_cpp.mean(axis=0), seg_py.mean(axis=0), atol=0.05)
    np.testing.assert_allclose(
        seg_cpp.std(axis=0), seg_py.std(axis=0), rtol=0.05, atol=0.05
    )
    assert np.all(seg_cpp.std(axis=0) > 0.2), "Expected sustained limit-cycle oscillation"
    for node in range(3):
        f_py = _dominant_freq_hz(seg_py[:, node])
        f_cpp = _dominant_freq_hz(seg_cpp[:, node])
        assert f_py > 0.5 and abs(f_cpp - f_py) <= 0.5

    # 15b. Kuramoto phase-coupled network (10 Hz natural frequency: omega = 2*pi*0.01 rad/ms).
    ic_kur = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    ic_kur[:, 0, :, 0] = np.array([0.1, 1.5, 3.2])

    def _build_kur(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Kuramoto(omega=np.array([2.0 * np.pi * 0.01])),
            coupling=coupling.Kuramoto(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_kur.copy(),
            monitors=[monitors.TemporalAverage(period=mon_period)],
            simulation_length=sim_len,
            backend=backend,
        ).configure()

    [(_, y_kur_py)] = _build_kur("python").run()
    sim_kur_cpp = _build_kur("cpp")
    [(_, y_kur_cpp)] = sim_kur_cpp.run()
    assert sim_kur_cpp.last_run_diagnostics["executor"] == "cpp"

    sin_py = np.sin(y_kur_py[transient_samples:, 0, :, 0])
    sin_cpp = np.sin(y_kur_cpp[transient_samples:, 0, :, 0])
    np.testing.assert_allclose(sin_cpp.mean(axis=0), sin_py.mean(axis=0), atol=0.05)
    np.testing.assert_allclose(
        sin_cpp.std(axis=0), sin_py.std(axis=0), rtol=0.05, atol=0.05
    )
    for node in range(3):
        f_py = _dominant_freq_hz(sin_py[:, node])
        f_cpp = _dominant_freq_hz(sin_cpp[:, node])
        assert abs(f_py - 10.0) < 1.0
        assert abs(f_cpp - f_py) <= 0.5


# ---------------------------------------------------------------------------
# 16. Blind Spot 4: Restored v2 regressions
# ---------------------------------------------------------------------------


def test_blind_spot4_restored_v2_regressions():
    """Verify Heun clamps, scalar nsig vs stvar, hybrid Stim slot-1, and 3-mode non-identity mode_map."""
    dt = 0.05
    n_steps = 15
    conn_probe = _make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    # 16a. HeunDeterministic with clamped_state_variable_indices / clamped_state_variable_values.
    clamp_vals = np.array([[[0.25], [-0.5], [0.75]]], dtype=np.float64)
    ic_clamp = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    ic_clamp[:, 0, :, 0] = np.array([0.4, -0.3, 0.2])
    ic_clamp[:, 1, :, 0] = np.array([0.25, -0.5, 0.75])

    def _build_clamp(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(
                dt=dt,
                clamped_state_variable_indices=np.array([1]),
                clamped_state_variable_values=clamp_vals.copy(),
            ),
            initial_conditions=ic_clamp.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    [(t_cl_py, y_cl_py)] = _build_clamp("python").run(n_steps=n_steps)
    sim_cl_cpp = _build_clamp("cpp")
    [(t_cl_cpp, y_cl_cpp)] = sim_cl_cpp.run(n_steps=n_steps)
    assert sim_cl_cpp.last_run_diagnostics["executor"] == "cpp"
    # State variable W (index 1) must stay clamped at clamp_vals on every step.
    np.testing.assert_allclose(
        y_cl_cpp[:, 1, :, :],
        np.broadcast_to(clamp_vals[0], y_cl_cpp[:, 1, :, :].shape),
        atol=1e-6,
    )
    np.testing.assert_array_equal(t_cl_cpp, t_cl_py)
    np.testing.assert_allclose(y_cl_cpp, y_cl_py, rtol=1e-4, atol=1e-5)

    # 16b. Scalar nsig broadcast independence from model.stvar (applies to ALL state variables).
    def _build_scalar_noise(backend: str):
        return ClassicSimulator(
            connectivity=_make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(
                dt=dt,
                noise=noise.Additive(nsig=np.array([0.05]), noise_seed=555),
            ),
            initial_conditions=ic_clamp.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_ns_py = _build_scalar_noise("python")
    sim_ns_cpp = _build_scalar_noise("cpp")
    assert list(np.atleast_1d(sim_ns_py.model.stvar)) == [0]  # only V is in stvar
    [(t_ns_py, y_ns_py)] = sim_ns_py.run(n_steps=n_steps)
    [(t_ns_cpp, y_ns_cpp)] = sim_ns_cpp.run(n_steps=n_steps)
    assert sim_ns_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_array_equal(t_ns_cpp, t_ns_py)
    np.testing.assert_allclose(y_ns_cpp, y_ns_py, rtol=3e-4, atol=2e-5)

    # 16c. Hybrid Stim(target_cvar=np.array([1])) second coupling-slot injection parity.
    w2 = np.array([[0.0, 0.2], [0.3, 0.0]], dtype=np.float64)
    conn2 = _make_connectivity(weights=w2, delay_steps=np.array([[0.0, 1.0], [1.0, 0.0]]), dt=dt)
    x0_mpr = np.array([[[0.5], [0.8]], [[-1.5], [-1.2]]], dtype=np.float64)

    def _build_mpr_stim(with_stim: bool) -> NetworkSet:
        m = models.MontbrioPazoRoxin(
            cr=np.array([1.0]),
            cv=np.array([1.0]),
            variables_of_interest=("r", "V"),
        )
        sn = Subnetwork(
            name="mpr",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[],
        ).configure()
        if with_stim:
            pat = patterns.StimuliRegion(
                connectivity=conn2,
                temporal=equations.Sinusoid(parameters={"amp": 2.0, "frequency": 0.2}),
                weight=np.array([1.0, -0.5]),
            )
            st = Stim(
                stimulus=pat,
                target=sn,
                target_cvar=np.array([1], dtype=int),
                projection_scale=1.0,
            )
            st.configure(simulation_length=n_steps * dt)
            sn.stimuli = [st]
        return NetworkSet(subnets=[sn], projections=[]).configure()

    [(t_s1_py, y_s1_py)] = _run_hybrid_sim(
        _build_mpr_stim(True), [monitors.Raw()], n_steps * dt, "python", [x0_mpr.copy()]
    )

    [(t_s1_cpp, y_s1_cpp)] = _run_hybrid_sim(
        _build_mpr_stim(True), [monitors.Raw()], n_steps * dt, "cpp", [x0_mpr.copy()]
    )

    [(_, y_s1_nostim)] = _run_hybrid_sim(
        _build_mpr_stim(False), [monitors.Raw()], n_steps * dt, "cpp", [x0_mpr.copy()]
    )

    np.testing.assert_allclose(t_s1_cpp, t_s1_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_s1_cpp, y_s1_py, rtol=2e-3, atol=1e-4)
    assert float(np.max(np.abs(y_s1_cpp - y_s1_nostim))) > 1e-3

    # 16d. 3-mode ReducedSetFitzHughNagumo across InterProjection with non-identity 3x3 mode_map.
    non_id_map = np.array([[1, 0, 2], [0, 1, 0], [3, 0, 1]], dtype=np.int_)
    id_map = np.eye(3, dtype=np.int_)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)

    m_probe = models.ReducedSetFitzHughNagumo()
    m_probe.configure()
    x0_src = _deterministic_ic_for_model(m_probe, n_nodes=2, horizon=1, seed=1601)[0]
    x0_tgt = _deterministic_ic_for_model(m_probe, n_nodes=2, horizon=1, seed=1602)[0]

    def _build_fhn_inter(mode_map_mat: np.ndarray) -> NetworkSet:
        sn_src = Subnetwork(
            name="src",
            model=models.ReducedSetFitzHughNagumo(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[],
        ).configure()
        sn_tgt = Subnetwork(
            name="tgt",
            model=models.ReducedSetFitzHughNagumo(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[],
        ).configure()
        inter = InterProjection(
            source=sn_src,
            target=sn_tgt,
            weights=sp.csr_matrix(w2),
            lengths=sp.csr_matrix(l2),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            mode_map=mode_map_mat.copy(),
        )
        return NetworkSet(subnets=[sn_src, sn_tgt], projections=[inter]).configure()

    [(t_mm_py, y_mm_py)] = _run_hybrid_sim(
        _build_fhn_inter(non_id_map),
        [monitors.Raw()],
        n_steps * dt,
        "python",
        [x0_src.copy(), x0_tgt.copy()],
    )

    [(t_mm_cpp, y_mm_cpp)] = _run_hybrid_sim(
        _build_fhn_inter(non_id_map),
        [monitors.Raw()],
        n_steps * dt,
        "cpp",
        [x0_src.copy(), x0_tgt.copy()],
    )

    [(_, y_mm_id)] = _run_hybrid_sim(
        _build_fhn_inter(id_map),
        [monitors.Raw()],
        n_steps * dt,
        "cpp",
        [x0_src.copy(), x0_tgt.copy()],
    )

    np.testing.assert_allclose(t_mm_cpp, t_mm_py, rtol=1e-6, atol=1e-6)
    # Python NetworkSet.observe places src VOIs in [:2, :2, 0] and tgt VOIs in [2:4, 2:4, 0];
    # C++ gathers both 2-VOI subnets into (T, 2, 4, 1) with summed modes.
    np.testing.assert_allclose(y_mm_cpp[:, :, :2, 0], y_mm_py[:, :2, :2, 0], rtol=3e-3, atol=1e-3)
    np.testing.assert_allclose(y_mm_cpp[:, :, 2:, 0], y_mm_py[:, 2:4, 2:4, 0], rtol=3e-3, atol=1e-3)
    assert float(np.max(np.abs(y_mm_cpp - y_mm_id))) > 1e-4
