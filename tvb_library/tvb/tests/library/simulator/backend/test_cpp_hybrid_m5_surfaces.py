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

"""Milestone M5 full-surface, mixed-space, and 16k-vertex benchmark test suite.

Covers all M5 exit gates:
  - Gate 1: Pure-Python ``LocalConnectivityProjection`` & hybrid surface oracle
    purity (zero compiled-backend imports) plus 3-way parity (C++ ``IrRunner``
    vs pure-Python ``NetworkSet`` hybrid surface oracle vs classic Python
    ``Simulator``) across all 7 nonlinear & multi-channel local-coupling models
    (``WilsonCowan``, ``JansenRit``, ``Generic2dOscillator``,
    ``LarterBreakspear``, ``Kuramoto``, ``ZerlautAdaptationFirstOrder``,
    ``ZerlautAdaptationSecondOrder``) with unmapped subcortical ROIs.
  - Gate 2: Mixed cortical-surface + regional-subcortical ``NetworkSet`` with
    bidirectional mixed-space ``InterProjection``s (``RoiPooled -> Node`` and
    ``Node -> RoiPooled -> broadcast``) and cvar-only ROI history ring sizing.
  - Gate 3: ``StimuliSurface`` (classic + hybrid, including explicit zero-padding
    of trailing unmapped subcortical ROIs), ``BoldRegionROI`` (single VOI,
    classic + hybrid), and surface ``EEG``/``MEG``/``iEEG`` (explicit vertex-space
    gain + ``ref_vec``).
  - Gate 4: Realistic 16,384-vertex / 76-ROI synthetic cortical mesh benchmark
    verifying cvar-only ROI-pooled history ring memory scaling (< 25 KB vs
    multi-MB vertex ring), finite non-zero ``TemporalAverage`` & ``BoldRegionROI``
    outputs, and wall-time / RSS budgets.
"""

from __future__ import annotations

import ast
import pathlib
import resource
import sys
import time

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsInternal, SensorsMEG
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.backend.cpp_hybrid._cpp_hybrid import ir
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    lower_classic_simulator,
    lower_hybrid_network,
    run_classic_slice,
    run_hybrid_slice,
)
from tvb.simulator.hybrid import (
    InterProjection,
    IntraProjection,
    LocalConnectivityProjection,
    NetworkSet,
    Stim,
    Subnetwork,
    broadcast_rois_to_surface,
    coupling as hybrid_coupling,
    pool_surface_to_rois,
)
from tvb.simulator.simulator import Simulator as ClassicSimulator


# ---------------------------------------------------------------------------
# Deterministic synthetic surface fixtures (zero disk I/O)
# ---------------------------------------------------------------------------

SURF_WEIGHTS_5 = np.array(
    [
        [0.0, 0.40, 0.20, 0.15, 0.05],
        [0.30, 0.0, 0.35, 0.0, 0.25],
        [0.10, 0.25, 0.0, 0.45, 0.15],
        [0.20, 0.0, 0.30, 0.0, 0.35],
        [0.15, 0.35, 0.10, 0.20, 0.0],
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

SURF_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.30, 0.0, 0.35],
        [0.15, 0.40, 0.0],
    ],
    dtype=np.float64,
)

SURF_DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)

# 6-vertex nondiagonal asymmetric local connectivity (padded to 8x8 by Cortex
# when 2 unmapped subcortical ROIs are present).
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
SURF_FULL_RM_5 = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)


def _make_connectivity(weights, delay_steps, dt, speed=1.0) -> Connectivity:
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
        cortical=np.ones(n, dtype=bool),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _make_manifold_surface_6() -> CorticalSurface:
    """Build a valid 6-vertex 2-manifold triangle mesh (compatible with gdist)."""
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
    try:
        import gdist as _gdist  # noqa: F401
    except ImportError:
        # Pure-NumPy Euclidean distance fallback when optional tvb-gdist is absent.
        def _euclid_geodesic(sources, max_distance=None, targets=None):
            src_pts = surf.vertices[np.asarray(sources, dtype=np.intp)]
            dists = np.linalg.norm(
                surf.vertices[:, None, :] - src_pts[None, :, :], axis=2
            ).min(axis=1)
            if targets is not None:
                dists = dists[np.asarray(targets, dtype=np.intp)]
            return dists.astype(np.float64)

        surf.geodesic_distance = _euclid_geodesic
    return surf


def _make_synthetic_cortex(
    conn: Connectivity,
    coupling_strength: float = 1.0,
    vertex_rm: np.ndarray = SURF_VERTEX_RM,
) -> Cortex:
    """Build a 6-vertex synthetic Cortex on ``conn`` (zero disk I/O)."""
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


def _run_hybrid_python_oracle(
    nets: NetworkSet,
    initial_states: list[np.ndarray],
    n_steps: int,
) -> list[np.ndarray]:
    """Execute pure-Python ``NetworkSet.step`` oracle and record per-subnet Raw VOIs."""
    nets.configure()
    xs = nets.zero_states([x.copy() for x in initial_states])
    nets.init_projection_buffers(xs)

    traces = [[] for _ in nets.subnets]
    for step in range(1, int(n_steps) + 1):
        xs = nets.step(step, xs)
        for si, (sn, x) in enumerate(zip(nets.subnets, xs)):
            obs = sn.model.observe(x).sum(axis=-1)[..., None]
            traces[si].append(obs.copy())

    return [np.asarray(tr, dtype=np.float64) for tr in traces]


# ---------------------------------------------------------------------------
# Gate 1: Pure-Python LocalConnectivityProjection & Hybrid Surface Oracle Parity
# ---------------------------------------------------------------------------


def test_gate1_hybrid_package_zero_compiled_backend_imports():
    """Verify ``tvb.simulator.hybrid`` has zero top-level compiled-backend imports
    and core surface oracle modules never import ``_cpp_hybrid``, ``numba``, or ``cuda``."""
    import tvb.simulator.hybrid as hybrid_pkg

    pkg_dir = pathlib.Path(hybrid_pkg.__file__).resolve().parent
    forbidden = ("_cpp_hybrid", "numba", "cuda")
    core_pure_files = {
        "__init__.py",
        "local_projection.py",
        "subnetwork.py",
        "network.py",
        "intra_projection.py",
        "inter_projection.py",
        "base_projection.py",
        "coupling.py",
        "cvar_utils.py",
        "projection_utils.py",
        "recorder.py",
        "stimulus.py",
        "stimulus_utils.py",
    }

    def _imported_names(node):
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            return [mod] + [f"{mod}.{alias.name}" for alias in node.names]
        return []

    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files, "Expected Python modules in tvb.simulator.hybrid"

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        # No module in tvb/simulator/hybrid may have top-level compiled-backend imports.
        for stmt in tree.body:
            for name in _imported_names(stmt):
                for bad in forbidden:
                    assert bad not in name, (
                        f"Forbidden top-level import {name!r} in {py_path.name}"
                    )
        # Core surface oracle modules must never import compiled backends at any scope.
        if py_path.name in core_pure_files:
            for node in ast.walk(tree):
                for name in _imported_names(node):
                    for bad in forbidden:
                        assert bad not in name, (
                            f"Forbidden import {name!r} in pure-Python {py_path.name}"
                        )

    # Smoke-check pool/broadcast and LocalConnectivityProjection pure-Python helpers.
    conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt=0.1)
    ctx = _make_synthetic_cortex(conn, coupling_strength=0.75)
    lcp = LocalConnectivityProjection.from_cortex(ctx)
    eff = lcp.effective_matrix
    assert sp.isspmatrix_csr(eff)
    assert eff.shape == (8, 8)
    np.testing.assert_allclose(eff.toarray()[:6, :6], 0.75 * SURF_LOCAL_DENSE_6)
    np.testing.assert_array_equal(eff.toarray()[6:, :], 0.0)
    np.testing.assert_array_equal(eff.toarray()[:, 6:], 0.0)

    state = np.arange(16, dtype=np.float64).reshape((2, 8, 1))
    pooled = pool_surface_to_rois(state, SURF_FULL_RM_5, n_rois=5)
    assert pooled.shape == (2, 5, 1)
    bcast = broadcast_rois_to_surface(pooled, SURF_FULL_RM_5)
    assert bcast.shape == (2, 8, 1)
    np.testing.assert_allclose(bcast[:, 0, :], 0.5 * (state[:, 0, :] + state[:, 1, :]))
    np.testing.assert_allclose(bcast[:, 6, :], state[:, 6, :])


def _gate1_model_cases():
    """Return 7 nonlinear & multi-channel local-coupling model test fixtures."""

    def _wilson_cowan():
        m = models.WilsonCowan(
            variables_of_interest=("E", "I"),
        )
        x0 = np.array(
            [
                [0.12, 0.42, 0.25, 0.58, 0.18, 0.47, 0.31, 0.22],
                [0.35, 0.15, 0.48, 0.21, 0.52, 0.19, 0.28, 0.40],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.35, 0.8, 20

    def _jansen_rit():
        m = models.JansenRit(
            variables_of_interest=("y0", "y1", "y2", "y3", "y4", "y5"),
        )
        x0 = np.array(
            [
                [0.05, -0.04, 0.08, -0.02, 0.06, -0.05, 0.03, -0.01],
                [12.0, 18.5, 9.2, 22.1, 14.8, 7.5, 16.0, 11.4],
                [6.5, 11.0, 4.2, 13.5, 8.1, 3.9, 9.4, 5.8],
                [0.10, -0.15, 0.22, -0.08, 0.14, -0.18, 0.06, -0.05],
                [0.40, -0.35, 0.55, -0.20, 0.30, -0.45, 0.15, -0.10],
                [-0.25, 0.30, -0.18, 0.42, -0.12, 0.28, -0.20, 0.15],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.02, 0.015, 0.6, 20

    def _generic2d():
        # Non-unit gamma=3.5 exposes any bug scaling local_coupling*V by gamma.
        m = models.Generic2dOscillator(
            gamma=np.array([3.5]),
            d=np.array([0.25]),
            tau=np.array([1.2]),
            variables_of_interest=("V", "W"),
        )
        x0 = np.array(
            [
                [-0.75, 0.60, -0.30, 0.85, 0.15, -0.55, 0.40, -0.20],
                [0.25, -0.40, 0.55, -0.15, 0.35, -0.50, 0.10, 0.30],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.25, 0.9, 20

    def _larter_breakspear():
        m = models.LarterBreakspear(
            C=np.array([0.25]),
            aee=np.array([0.5]),
            variables_of_interest=("V", "W", "Z"),
        )
        x0 = np.array(
            [
                [-0.42, 0.31, -0.18, 0.44, 0.09, -0.35, 0.22, -0.27],
                [0.12, 0.45, 0.28, 0.09, 0.51, 0.19, 0.33, 0.41],
                [-0.15, 0.18, -0.04, 0.24, -0.21, 0.11, 0.08, -0.13],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.35, 1.2, 20

    def _kuramoto():
        m = models.Kuramoto(
            omega=np.array([0.65]),
            variables_of_interest=("theta",),
        )
        x0 = np.array(
            [[0.25, 1.85, 0.70, 2.90, 1.35, 4.10, 2.20, 5.05]],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.30, 0.9, 20

    def _zerlaut1():
        # Non-zero K_ext_i ensures BOTH lc_E (ch 0) and lc_I (ch 1) enter dfun.
        m = models.ZerlautAdaptationFirstOrder(
            K_ext_e=np.array([400]),
            K_ext_i=np.array([150]),
            weight_noise=np.array([0.04]),
            external_input_ex_ex=np.array([0.015]),
            external_input_ex_in=np.array([0.005]),
            external_input_in_ex=np.array([0.012]),
            external_input_in_in=np.array([0.006]),
            variables_of_interest=("E", "I", "W_e", "W_i", "ou_drift"),
        )
        x0 = np.array(
            [
                [0.015, 0.045, 0.022, 0.058, 0.018, 0.050, 0.030, 0.025],  # E
                [0.028, 0.062, 0.035, 0.018, 0.054, 0.024, 0.040, 0.032],  # I
                [18.0, 32.0, 24.0, 40.0, 15.0, 36.0, 22.0, 28.0],          # W_e
                [3.0, 7.0, 5.0, 9.0, 4.0, 8.0, 6.0, 4.5],                  # W_i
                [-0.5, 0.3, 0.1, -0.2, 0.4, -0.3, 0.2, 0.05],              # ou_drift
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.2, 0.20, 0.8, 15

    def _zerlaut2():
        # Non-zero K_ext_i and S_i=0.65 verify both lc_E/lc_I and S_i*c_0 + lc_E.
        m = models.ZerlautAdaptationSecondOrder(
            K_ext_e=np.array([400]),
            K_ext_i=np.array([150]),
            S_i=np.array([0.65]),
            weight_noise=np.array([0.04]),
            external_input_ex_ex=np.array([0.015]),
            external_input_ex_in=np.array([0.005]),
            external_input_in_ex=np.array([0.012]),
            external_input_in_in=np.array([0.006]),
            variables_of_interest=("E", "I", "C_ee", "C_ei", "C_ii", "W_e", "W_i", "ou_drift"),
        )
        x0 = np.array(
            [
                [0.015, 0.045, 0.022, 0.058, 0.018, 0.050, 0.030, 0.025],   # E
                [0.028, 0.062, 0.035, 0.018, 0.054, 0.024, 0.040, 0.032],   # I
                [1.2e-4, 2.0e-4, 1.5e-4, 2.4e-4, 1.1e-4, 1.9e-4, 1.6e-4, 1.4e-4],
                [3.0e-5, -2.5e-5, 4.5e-5, -1.5e-5, 2.0e-5, -3.0e-5, 1.0e-5, -1.0e-5],
                [1.3e-4, 1.8e-4, 1.4e-4, 2.1e-4, 1.2e-4, 1.7e-4, 1.5e-4, 1.3e-4],
                [18.0, 32.0, 24.0, 40.0, 15.0, 36.0, 22.0, 28.0],           # W_e
                [3.0, 7.0, 5.0, 9.0, 4.0, 8.0, 6.0, 4.5],                   # W_i
                [-0.5, 0.3, 0.1, -0.2, 0.4, -0.3, 0.2, 0.05],               # ou_drift
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.2, 0.20, 0.8, 15

    return [
        pytest.param(_wilson_cowan, id="WilsonCowan"),
        pytest.param(_jansen_rit, id="JansenRit"),
        pytest.param(_generic2d, id="Generic2dOscillator"),
        pytest.param(_larter_breakspear, id="LarterBreakspear"),
        pytest.param(_kuramoto, id="Kuramoto"),
        pytest.param(_zerlaut1, id="ZerlautAdaptationFirstOrder"),
        pytest.param(_zerlaut2, id="ZerlautAdaptationSecondOrder"),
    ]


@pytest.mark.parametrize("case_fn", _gate1_model_cases())
def test_gate1_local_coupling_models_3way_surface_parity(case_fn):
    """Gate 1: Verify C++ ``IrRunner`` matches BOTH pure-Python ``NetworkSet``
    hybrid surface oracle AND classic Python ``Simulator`` across all 7
    nonlinear / multi-channel local-coupling models on a synthetic surface
    with nondiagonal CSR, unequal vertex values, and unmapped subcortical ROIs."""
    model_probe, x0, dt, c_a, lc_strength, n_steps = case_fn()
    model_name = type(model_probe).__name__

    # Build classic surface simulators (with active LC, IR, and zero-LC control).
    conn_probe = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    # Tile constant x0 across horizon so classic and hybrid start from identical prehistory.
    ic_classic = np.broadcast_to(x0[None, ...], (horizon,) + x0.shape).copy()

    def _build_classic(strength: float):
        m, _, _, _, _, _ = case_fn()
        conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=strength)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=m,
            coupling=coupling.Linear(a=np.array([c_a]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_classic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
        ).configure()

    def _build_hybrid(strength: float):
        m, _, _, _, _, _ = case_fn()
        conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=strength)
        lcp = LocalConnectivityProjection.from_cortex(ctx)
        cvar_idx = np.asarray(m.cvar, dtype=int).ravel()
        intra = IntraProjection(
            weights=sp.csr_matrix(SURF_WEIGHTS_5.copy()),
            lengths=sp.csr_matrix(conn.tract_lengths.copy()),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=cvar_idx.copy(),
            target_cvar=np.arange(cvar_idx.size, dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([c_a]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="cortex",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=8,
            projections=[intra],
            local_connectivity=lcp,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    sim_py = _build_classic(lc_strength)
    sim_ir = _build_classic(lc_strength)
    sim_nolc = _build_classic(0.0)

    nets_py = _build_hybrid(lc_strength)
    nets_ir = _build_hybrid(lc_strength)

    # Verify compiled IR has ROI-pooled history ring and active local coupling.
    net_spec, _ = lower_hybrid_network(nets_ir, nstep=n_steps)
    compiled = ir.compile_network(net_spec)
    assert compiled.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled.subnets[0].hist_n_nodes == 5
    assert compiled.subnets[0].has_local_coupling is True

    # Run all four executions: classic Python, classic C++ IR, hybrid Python oracle, hybrid C++ IR.
    [(_, y_classic_py)] = sim_py.run(n_steps=n_steps)
    [(_, y_classic_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)
    [(_, y_classic_nolc)] = run_classic_slice(sim_nolc, n_steps=n_steps)
    [y_hybrid_py] = _run_hybrid_python_oracle(nets_py, [x0], n_steps)
    [(_, y_hybrid_ir)] = run_hybrid_slice(nets_ir, nstep=n_steps, initial_states=[x0])

    assert y_classic_ir.shape == y_classic_py.shape == y_hybrid_py.shape == y_hybrid_ir.shape
    assert np.all(np.isfinite(y_classic_ir))
    assert np.all(np.isfinite(y_hybrid_ir))

    # Tolerances account for float32 C++ runner vs float64 Python oracles (especially
    # finite-difference 2nd-order Zerlaut sensitivities).
    rtol = 1e-3 if "Zerlaut" in model_name else 3e-4
    atol = 5e-4 if "Zerlaut" in model_name else 2e-4

    # 1. Pure-Python hybrid surface oracle (float64 history) matches classic Python
    # Simulator (float32 SparseHistory buffer) to float32 history precision.
    np.testing.assert_allclose(
        y_hybrid_py,
        y_classic_py,
        rtol=1e-6,
        atol=1e-6,
        err_msg=f"{model_name}: pure-Python hybrid oracle vs classic Python mismatch",
    )
    # 2. C++ classic IrRunner matches classic Python Simulator.
    np.testing.assert_allclose(
        y_classic_ir,
        y_classic_py,
        rtol=rtol,
        atol=atol,
        err_msg=f"{model_name}: classic C++ IrRunner vs classic Python mismatch",
    )
    # 3. C++ hybrid IrRunner matches pure-Python hybrid surface oracle.
    np.testing.assert_allclose(
        y_hybrid_ir,
        y_hybrid_py,
        rtol=rtol,
        atol=atol,
        err_msg=f"{model_name}: hybrid C++ IrRunner vs hybrid Python oracle mismatch",
    )
    # 4. C++ hybrid IrRunner matches C++ classic IrRunner tightly.
    np.testing.assert_allclose(
        y_hybrid_ir,
        y_classic_ir,
        rtol=1e-6,
        atol=1e-6,
        err_msg=f"{model_name}: hybrid C++ vs classic C++ mismatch",
    )

    # 5. Active local coupling must visibly change the trajectory (non-vacuous test).
    lc_delta = float(np.max(np.abs(y_classic_ir - y_classic_nolc)))
    assert lc_delta > 1e-4, (
        f"{model_name}: local coupling appears inactive (max delta={lc_delta})"
    )


def test_gate1_zerlaut_lc_i_channel_active():
    """Verify Zerlaut 1st & 2nd order genuinely couple BOTH ch 0 (L @ E) and ch 1 (L @ I)."""
    dt = 0.2
    n_steps = 10
    conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    conn.set_idelays(dt)
    horizon = int(conn.horizon)

    for cls in (models.ZerlautAdaptationFirstOrder, models.ZerlautAdaptationSecondOrder):
        is_z2 = cls is models.ZerlautAdaptationSecondOrder
        n_svar = 8 if is_z2 else 5
        x0 = np.zeros((n_svar, 8, 1), dtype=np.float64)
        x0[0, :, 0] = [0.02, 0.04, 0.015, 0.05, 0.025, 0.045, 0.03, 0.02]
        x0[1, :, 0] = [0.06, 0.01, 0.08, 0.02, 0.07, 0.015, 0.04, 0.03]
        if is_z2:
            x0[2, :, 0] = 1.5e-4
            x0[3, :, 0] = 2.0e-5
            x0[4, :, 0] = 1.5e-4
            x0[5, :, 0] = 20.0
            x0[6, :, 0] = 5.0
        else:
            x0[2, :, 0] = 20.0
            x0[3, :, 0] = 5.0
        ic = np.broadcast_to(x0[None, ...], (horizon,) + x0.shape).copy()

        def _run_with_ki(k_ext_i_val: int):
            c = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
            ctx = _make_synthetic_cortex(c, coupling_strength=1.0)
            m = cls(
                K_ext_e=np.array([400]),
                K_ext_i=np.array([k_ext_i_val]),
                external_input_ex_ex=np.array([0.01]),
                external_input_in_ex=np.array([0.01]),
                variables_of_interest=("E", "I"),
            )
            sim = ClassicSimulator(
                connectivity=c,
                surface=ctx,
                model=m,
                coupling=coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
            ).configure()
            return run_classic_slice(sim, n_steps=n_steps)[0][1]

        y_ki0 = _run_with_ki(0)
        y_ki200 = _run_with_ki(200)
        assert float(np.max(np.abs(y_ki200 - y_ki0))) > 1e-4, (
            f"{cls.__name__}: inhibitory local coupling channel lc_I did not affect trajectory"
        )


# ---------------------------------------------------------------------------
# Gate 2: Mixed Cortical-Surface + Regional-Subcortical NetworkSet
# ---------------------------------------------------------------------------


def test_gate2_mixed_cortical_surface_and_regional_subcortical_networkset():
    """Gate 2: 2-subnet mixed-space NetworkSet (6-vertex/3-ROI cortical surface
    subnet coupled bidirectionally to a 2-node regional subcortical subnet)."""
    dt = 0.05
    n_steps = 25

    w_ctx_intra = SURF_WEIGHTS_3.copy()
    d_ctx_intra = SURF_DELAY_STEPS_3.copy() * dt

    w_sub_intra = np.array([[0.0, 0.35], [0.25, 0.0]], dtype=np.float64)
    d_sub_intra = np.array([[0.0, 2.0], [1.0, 0.0]], dtype=np.float64) * dt

    # cortex (RoiPooled 3) -> subcortex (Node 2): shape (2, 3)
    w_ctx_to_sub = np.array(
        [[0.40, 0.15, 0.30], [0.10, 0.45, 0.25]], dtype=np.float64
    )
    d_ctx_to_sub = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0]], dtype=np.float64) * dt

    # subcortex (Node 2) -> cortex (RoiPooled 3 -> broadcast to 6 vertices): shape (3, 2)
    w_sub_to_ctx = np.array(
        [[0.35, 0.20], [0.15, 0.40], [0.25, 0.30]], dtype=np.float64
    )
    d_sub_to_ctx = np.array([[2.0, 1.0], [1.0, 3.0], [3.0, 2.0]], dtype=np.float64) * dt

    x0_ctx = np.array(
        [
            [-0.60, 0.45, -0.25, 0.70, 0.10, -0.50],
            [0.30, -0.35, 0.50, -0.20, 0.25, -0.40],
        ],
        dtype=np.float64,
    )[..., None]
    x0_sub = np.array(
        [
            [0.55, -0.45],
            [-0.25, 0.35],
        ],
        dtype=np.float64,
    )[..., None]

    def _build_mixed_network(inter_scale: float = 1.0, lc_strength: float = 0.7):
        lcp = LocalConnectivityProjection(
            matrix=sp.csr_matrix(SURF_LOCAL_DENSE_6.copy()),
            coupling_strength=np.array([lc_strength], dtype=np.float64),
            n_vertices=6,
            region_mapping=SURF_VERTEX_RM.copy(),
            n_rois=3,
        ).configure(n_nodes=6)

        ctx_intra = IntraProjection(
            weights=sp.csr_matrix(w_ctx_intra),
            lengths=sp.csr_matrix(d_ctx_intra),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.25]), b=np.array([0.0])),
        )
        sn_ctx = Subnetwork(
            name="cortex",
            model=models.Generic2dOscillator(
                gamma=np.array([2.5]),
                variables_of_interest=("V", "W"),
            ),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=6,
            projections=[ctx_intra],
            local_connectivity=lcp,
            surface_region_mapping=SURF_VERTEX_RM.copy(),
            n_rois=3,
            n_vertices=6,
        ).configure()

        sub_intra = IntraProjection(
            weights=sp.csr_matrix(w_sub_intra),
            lengths=sp.csr_matrix(d_sub_intra),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.20]), b=np.array([0.0])),
        )
        sn_sub = Subnetwork(
            name="subcortex",
            model=models.Generic2dOscillator(
                gamma=np.array([1.5]),
                variables_of_interest=("V", "W"),
            ),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[sub_intra],
        ).configure()

        p_ctx_to_sub = InterProjection(
            source=sn_ctx,
            target=sn_sub,
            weights=sp.csr_matrix(w_ctx_to_sub),
            lengths=sp.csr_matrix(d_ctx_to_sub),
            cv=1.0,
            dt=dt,
            scale=inter_scale,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.45]), b=np.array([0.0])),
        )
        p_sub_to_ctx = InterProjection(
            source=sn_sub,
            target=sn_ctx,
            weights=sp.csr_matrix(w_sub_to_ctx),
            lengths=sp.csr_matrix(d_sub_to_ctx),
            cv=1.0,
            dt=dt,
            scale=inter_scale,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=hybrid_coupling.Linear(a=np.array([0.40]), b=np.array([0.0])),
        )
        return NetworkSet(
            subnets=[sn_ctx, sn_sub],
            projections=[p_ctx_to_sub, p_sub_to_ctx],
        ).configure()

    nets_py = _build_mixed_network(inter_scale=1.0, lc_strength=0.7)
    nets_ir = _build_mixed_network(inter_scale=1.0, lc_strength=0.7)
    nets_no_inter = _build_mixed_network(inter_scale=0.0, lc_strength=0.7)

    net_spec, mon_specs = lower_hybrid_network(nets_ir, nstep=n_steps)
    compiled = ir.compile_network(net_spec)

    # Verify cvar-only ROI-sized history ring on cortex (hist_n_nodes == 3 < 6)
    # and Node-space history ring on subcortex (hist_n_nodes == 2).
    assert compiled.subnets[0].name == "cortex"
    assert compiled.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled.subnets[0].hist_n_nodes == 3
    assert compiled.subnets[0].n_nodes == 6
    assert list(compiled.subnets[0].hist_cvars) == [0]
    assert compiled.subnets[0].has_local_coupling is True

    assert compiled.subnets[1].name == "subcortex"
    assert compiled.subnets[1].hist_space == ir.SpaceKind.Node
    assert compiled.subnets[1].hist_n_nodes == 2

    # Verify explicit mixed projection spaces in NetworkSpec.
    inter_projs = [p for p in net_spec.projections if p.src_subnet != p.tgt_subnet]
    assert len(inter_projs) == 2
    p0, p1 = inter_projs
    # cortex -> subcortex: RoiPooled -> Node
    assert p0.src_history_space == ir.SpaceKind.RoiPooled
    assert p0.csr_col_space == ir.SpaceKind.RoiPooled
    assert p0.tgt_state_space == ir.SpaceKind.Node
    assert p0.csr_row_space == ir.SpaceKind.Node
    # subcortex -> cortex: Node -> RoiPooled -> broadcast to Node
    assert p1.src_history_space == ir.SpaceKind.Node
    assert p1.csr_col_space == ir.SpaceKind.Node
    assert p1.tgt_state_space == ir.SpaceKind.RoiPooled
    assert p1.csr_row_space == ir.SpaceKind.RoiPooled
    assert p1.broadcast_space == ir.SpaceKind.Node

    # Execute pure-Python oracle vs C++ IrRunner via run_hybrid_slice.
    y_ctx_py, y_sub_py = _run_hybrid_python_oracle(nets_py, [x0_ctx, x0_sub], n_steps)
    (_, y_ctx_ir), (_, y_sub_ir) = run_hybrid_slice(
        nets_ir, nstep=n_steps, initial_states=[x0_ctx, x0_sub]
    )
    (_, y_ctx_nointer), (_, y_sub_nointer) = run_hybrid_slice(
        nets_no_inter, nstep=n_steps, initial_states=[x0_ctx, x0_sub]
    )

    assert y_ctx_ir.shape == (n_steps, 2, 6, 1)
    assert y_sub_ir.shape == (n_steps, 2, 2, 1)
    np.testing.assert_allclose(y_ctx_ir, y_ctx_py, rtol=3e-4, atol=2e-4)
    np.testing.assert_allclose(y_sub_ir, y_sub_py, rtol=3e-4, atol=2e-4)

    # Bidirectional inter-projections must genuinely couple both subnets.
    assert float(np.max(np.abs(y_ctx_ir - y_ctx_nointer))) > 1e-3
    assert float(np.max(np.abs(y_sub_ir - y_sub_nointer))) > 5e-4


# ---------------------------------------------------------------------------
# Gate 3: StimuliSurface, BoldRegionROI (Single VOI), and Surface EEG/MEG/iEEG
# ---------------------------------------------------------------------------


def test_gate3_stimuli_surface_classic_and_hybrid_unmapped_padding():
    """Gate 3a: ``StimuliSurface`` parity on all-mapped classic surface AND explicit
    zero-padding of trailing unmapped subcortical ROIs on classic & hybrid."""
    dt = 0.05
    n_steps = 20

    def _make_surf_stim(surface: CorticalSurface):
        return patterns.StimuliSurface(
            surface=surface,
            focal_points_triangles=np.array([0], dtype=np.int32),
            spatial=equations.Gaussian(
                parameters={"amp": 1.5, "sigma": 1.2, "midpoint": 0.0, "offset": 0.0}
            ),
            temporal=equations.PulseTrain(
                parameters={"onset": 0.1, "T": 0.5, "tau": 0.25, "amp": 1.2}
            ),
        )

    # Part A: All-mapped 6-vertex / 3-ROI surface -> direct parity vs classic Python Simulator.
    ic_6 = np.zeros((4, 2, 6, 1), dtype=np.float64)
    ic_6[:, 0, :, 0] = np.linspace(-0.4, 0.5, 6)
    ic_6[:, 1, :, 0] = np.linspace(0.3, -0.2, 6)

    def _build_all_mapped_classic():
        conn = _make_connectivity(SURF_WEIGHTS_3, SURF_DELAY_STEPS_3, dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=0.4, vertex_rm=SURF_VERTEX_RM)
        stim = _make_surf_stim(ctx.surface)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            stimulus=stim,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_6.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
        ).configure()

    sim_py = _build_all_mapped_classic()
    sim_ir = _build_all_mapped_classic()
    sim_nostim = _build_all_mapped_classic()
    sim_nostim.stimulus = None

    [(_, y_py)] = sim_py.run(n_steps=n_steps)
    [(_, y_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)
    [(_, y_nostim)] = run_classic_slice(sim_nostim, n_steps=n_steps)

    np.testing.assert_allclose(y_ir, y_py, rtol=3e-4, atol=2e-4)
    assert float(np.max(np.abs(y_ir - y_nostim))) > 1e-2

    # Part B: Unmapped subcortical ROIs (n_vertices=6, n_rois=5, n_nodes=8):
    # verify lower_classic_simulator & lower_hybrid_network explicitly zero-pad [6:8].
    conn5 = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    ctx5 = _make_synthetic_cortex(conn5, coupling_strength=0.35, vertex_rm=SURF_VERTEX_RM)
    stim5 = _make_surf_stim(ctx5.surface)
    ic_8 = np.zeros((5, 2, 8, 1), dtype=np.float64)
    ic_8[:, 0, :, 0] = np.linspace(-0.4, 0.5, 8)
    ic_8[:, 1, :, 0] = np.linspace(0.3, -0.2, 8)

    sim_unmapped = ClassicSimulator(
        connectivity=conn5,
        surface=ctx5,
        stimulus=stim5,
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_8.copy(),
        monitors=[monitors.Raw()],
        simulation_length=n_steps * dt,
    ).configure()

    net_spec_c, _, _ = lower_classic_simulator(sim_unmapped, n_steps=n_steps)
    assert len(net_spec_c.subnets[0].stimuli) == 1
    sp_w_c = np.asarray(net_spec_c.subnets[0].stimuli[0].spatial_weights)
    assert sp_w_c.shape == (8,)
    assert np.any(sp_w_c[:6] > 0.0)
    np.testing.assert_array_equal(sp_w_c[6:], np.zeros(2, dtype=np.float32))

    [(_, y_unmapped_ir)] = run_classic_slice(sim_unmapped, n_steps=n_steps)
    assert y_unmapped_ir.shape == (n_steps, 2, 8, 1)
    assert np.all(np.isfinite(y_unmapped_ir))

    # Hybrid surface subnet with StimuliSurface + unmapped subcortical ROIs.
    lcp5 = LocalConnectivityProjection.from_cortex(ctx5)
    intra5 = IntraProjection(
        weights=sp.csr_matrix(SURF_WEIGHTS_5.copy()),
        lengths=sp.csr_matrix(conn5.tract_lengths.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
    )
    sn_h = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=8,
        projections=[intra5],
        local_connectivity=lcp5,
    ).configure()
    stim_pat_h = _make_surf_stim(ctx5.surface)
    sn_h.stimuli = [
        Stim(
            stimulus=stim_pat_h,
            target=sn_h,
            target_cvar=np.array([0], dtype=int),
            projection_scale=1.0,
        )
    ]
    nets_h = NetworkSet(subnets=[sn_h], projections=[]).configure()

    net_spec_h, _ = lower_hybrid_network(nets_h, nstep=n_steps)
    sp_w_h = np.asarray(net_spec_h.subnets[0].stimuli[0].spatial_weights)
    assert sp_w_h.shape == (8,)
    np.testing.assert_allclose(sp_w_h[:6], sp_w_c[:6], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sp_w_h[6:], np.zeros(2, dtype=np.float32))

    [(_, y_hyb_stim)] = run_hybrid_slice(
        nets_h, nstep=n_steps, initial_states=[ic_8[0]]
    )
    assert y_hyb_stim.shape == (n_steps, 2, 8, 1)
    assert np.all(np.isfinite(y_hyb_stim))


def test_gate3_surface_bold_region_roi_classic_and_hybrid():
    """Gate 3b: ``BoldRegionROI`` (single VOI) parity on classic surface AND
    automatic ROI-mapping lowering on a hybrid surface ``NetworkSet``."""
    dt = 0.5
    period = 20.0
    hrf_len = 80.0
    n_steps = 80  # 40 ms -> 2 BOLD samples

    x0 = np.zeros((2, 8, 1), dtype=np.float64)
    x0[0, :, 0] = np.linspace(-0.4, 0.6, 8)
    x0[1, :, 0] = np.linspace(0.5, -0.3, 8)

    conn_probe = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    conn_probe.set_idelays(dt)
    ic = np.broadcast_to(x0[None, ...], (int(conn_probe.horizon),) + x0.shape).copy()

    def _build_classic_bold(voi_idx: int):
        conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=0.15)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[
                monitors.BoldRegionROI(
                    period=period,
                    hrf_length=hrf_len,
                    hrf_kernel=equations.FirstOrderVolterra(),
                    variables_of_interest=np.array([voi_idx]),
                )
            ],
            simulation_length=n_steps * dt,
        ).configure()

    # Classic VOI [0]: direct parity vs classic Python Simulator.
    sim_py = _build_classic_bold(voi_idx=0)
    sim_ir = _build_classic_bold(voi_idx=0)
    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_ir, y_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)

    np.testing.assert_array_equal(t_ir, t_py)
    assert y_ir.shape == (2, 1, 5, 1)
    np.testing.assert_allclose(y_ir, y_py, rtol=2e-4, atol=1e-5)

    # Hybrid surface NetworkSet: BoldRegionROI automatically inherits surface_region_mapping & n_rois.
    conn_h = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    ctx_h = _make_synthetic_cortex(conn_h, coupling_strength=0.15)
    lcp_h = LocalConnectivityProjection.from_cortex(ctx_h)
    intra_h = IntraProjection(
        weights=sp.csr_matrix(SURF_WEIGHTS_5.copy()),
        lengths=sp.csr_matrix(conn_h.tract_lengths.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
    )
    sn_h = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=8,
        projections=[intra_h],
        local_connectivity=lcp_h,
    ).configure()
    nets_h = NetworkSet(subnets=[sn_h], projections=[]).configure()

    # Lower both global BoldRegionROI (VOI [0]) and local subnet BoldRegionROI (VOI [1]).
    mon_global = monitors.BoldRegionROI(
        period=period,
        hrf_length=hrf_len,
        hrf_kernel=equations.FirstOrderVolterra(),
        variables_of_interest=np.array([0]),
    )
    mon_local_v1 = monitors.BoldRegionROI(
        period=period,
        hrf_length=hrf_len,
        hrf_kernel=equations.FirstOrderVolterra(),
        variables_of_interest=np.array([1]),
    )
    mon_local_vert_v1 = monitors.Bold(
        period=period,
        hrf_length=hrf_len,
        hrf_kernel=equations.FirstOrderVolterra(),
        variables_of_interest=np.array([1]),
    )
    (t_hg, y_hg), (t_hl1, y_hl1), (_, y_hv1) = run_hybrid_slice(
        nets_h,
        nstep=n_steps,
        initial_states=[x0],
        monitors=[mon_global],
        subnet_monitors={"cortex": [mon_local_v1, mon_local_vert_v1]},
    )

    np.testing.assert_array_equal(t_hg, t_py)
    assert y_hg.shape == (2, 1, 5, 1)
    np.testing.assert_allclose(y_hg, y_py, rtol=1e-3, atol=2e-4)

    # Non-zero VOI [1] ROI average must match vertex-space Bold averaged by region_mapping.
    np.testing.assert_array_equal(t_hl1, t_py)
    assert y_hl1.shape == (2, 1, 5, 1)
    expected_roi1 = np.stack(
        [y_hv1[:, :, SURF_FULL_RM_5 == r, :].mean(axis=2) for r in range(5)],
        axis=2,
    )
    np.testing.assert_allclose(y_hl1, expected_roi1, rtol=1e-5, atol=1e-6)


def test_gate3_surface_eeg_meg_ieeg_explicit_gain_and_ref_vec():
    """Gate 3c: Surface ``EEG`` (explicit vertex-space gain + ``ref_vec``),
    ``MEG``, and ``iEEG`` parity against classic Python ``Simulator``, plus
    explicit ``(n_sensors, n_nodes)`` gain on unmapped-subcortical hybrid surface."""
    dt = 0.05
    period = 0.25
    n_steps = 25

    rng = np.random.RandomState(303)
    n_sensors = 4
    gain_6 = rng.randn(n_sensors, 6).astype(np.float64)
    sensor_locs = np.array(
        [[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    sensor_labels = np.array(["S0", "S1", "S2", "S3"])

    ic_6 = np.zeros((4, 2, 6, 1), dtype=np.float64)
    ic_6[:, 0, :, 0] = np.linspace(-0.5, 0.6, 6)
    ic_6[:, 1, :, 0] = np.linspace(0.4, -0.3, 6)

    def _build_surface_proj_sim(mon_kind: str, reference: str | None = None):
        conn = _make_connectivity(SURF_WEIGHTS_3, SURF_DELAY_STEPS_3, dt)
        ctx = _make_synthetic_cortex(conn, coupling_strength=0.35, vertex_rm=SURF_VERTEX_RM)
        if mon_kind == "EEG":
            sens = SensorsEEG(
                labels=sensor_labels.copy(),
                locations=sensor_locs.copy(),
                usable=np.array([True, True, True, True]),
            )
            mon = monitors.EEG(
                sensors=sens,
                region_mapping=ctx.region_mapping_data,
                period=period,
                reference=reference,
                variables_of_interest=np.array([0]),
            )
        elif mon_kind == "MEG":
            sens = SensorsMEG(
                labels=sensor_labels.copy(),
                locations=sensor_locs.copy(),
                orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (n_sensors, 1)),
                usable=np.array([True, True, True, True]),
            )
            mon = monitors.MEG(
                sensors=sens,
                region_mapping=ctx.region_mapping_data,
                period=period,
                variables_of_interest=np.array([0]),
            )
        else:
            sens = SensorsInternal(
                labels=sensor_labels.copy(),
                locations=sensor_locs.copy(),
                usable=np.array([True, True, True, True]),
            )
            mon = monitors.iEEG(
                sensors=sens,
                region_mapping=ctx.region_mapping_data,
                period=period,
                variables_of_interest=np.array([0]),
            )
        mon.gain = gain_6.copy()
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_6.copy(),
            monitors=[mon],
            simulation_length=n_steps * dt,
        ).configure()

    for mon_kind, ref in (("EEG", "average"), ("EEG", "S1"), ("MEG", None), ("iEEG", None)):
        sim_py = _build_surface_proj_sim(mon_kind, reference=ref)
        sim_ir = _build_surface_proj_sim(mon_kind, reference=ref)

        [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
        [(t_ir, y_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)

        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape == (5, 1, n_sensors, 1)
        np.testing.assert_allclose(
            y_ir,
            y_py,
            rtol=3e-4,
            atol=2e-4,
            err_msg=f"Surface {mon_kind}(reference={ref!r}) mismatch",
        )
        if mon_kind == "EEG" and ref == "average":
            # Average-referenced EEG sums to ~0 across sensors at every sample.
            np.testing.assert_allclose(
                y_ir.sum(axis=2), 0.0, atol=1e-5
            )
        if mon_kind == "EEG" and ref == "S1":
            # Reference channel S1 (index 1) must be ~0 at every sample.
            np.testing.assert_allclose(y_ir[:, :, 1, :], 0.0, atol=1e-5)

    # Verify explicit (n_sensors, n_nodes=8) gain on unmapped-subcortical hybrid surface
    # is used directly without guessing ROI vs vertex space from matrix shape.
    conn5 = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, dt)
    ctx5 = _make_synthetic_cortex(conn5, coupling_strength=0.3)
    lcp5 = LocalConnectivityProjection.from_cortex(ctx5)
    intra5 = IntraProjection(
        weights=sp.csr_matrix(SURF_WEIGHTS_5.copy()),
        lengths=sp.csr_matrix(conn5.tract_lengths.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
    )
    sn5 = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=8,
        projections=[intra5],
        local_connectivity=lcp5,
    ).configure()
    nets5 = NetworkSet(subnets=[sn5], projections=[]).configure()

    gain_8 = rng.randn(n_sensors, 8).astype(np.float64)
    sens_eeg8 = SensorsEEG(
        labels=sensor_labels.copy(),
        locations=sensor_locs.copy(),
        usable=np.array([True, True, True, True]),
    )
    eeg8 = monitors.EEG(
        sensors=sens_eeg8,
        period=period,
        reference="average",
        obsnoise=None,
        variables_of_interest=np.array([0]),
    )
    eeg8.configure()
    eeg8.gain = gain_8.copy()

    x0_8 = np.zeros((2, 8, 1), dtype=np.float64)
    x0_8[0, :, 0] = np.linspace(-0.5, 0.6, 8)
    x0_8[1, :, 0] = np.linspace(0.4, -0.3, 8)

    (t_eeg8, y_eeg8), (_, y_tavg8) = run_hybrid_slice(
        nets5,
        nstep=n_steps,
        initial_states=[x0_8],
        monitors=[eeg8, monitors.TemporalAverage(period=period, variables_of_interest=np.array([0]))],
    )
    assert y_eeg8.shape == (5, 1, n_sensors, 1)
    raw_proj = np.einsum("sn,tvnm->tvsm", gain_8, y_tavg8)
    expected_eeg8 = raw_proj - raw_proj.mean(axis=2, keepdims=True)
    np.testing.assert_allclose(y_eeg8, expected_eeg8, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# Gate 4: Realistic 16k-Vertex Surface Mesh Benchmark & Memory Budget
# ---------------------------------------------------------------------------


def _rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


def test_gate4_16k_vertex_surface_mesh_benchmark_and_memory_budget():
    """Gate 4: Realistic 16,384-vertex / 76-ROI cortical surface mesh benchmark.

    Verifies:
      1. ``compiled_net.subnets[0].hist_space == SpaceKind.RoiPooled`` and
         ``hist_n_nodes == 76`` (NOT 16,384!).
      2. Actual ``hist_ring`` bytes == ``n_hist_cvars * 76 * H_cap * 4`` (< 25 KB,
         compared to multi-MB if vertex-space).
      3. 20 integration steps with ~196k-nnz local connectivity CSR, delayed
         76x76 long-range connectivity (horizon=15), ``TemporalAverage``, and
         ``BoldRegionROI`` run cleanly with finite non-zero outputs well under
         wall-time (< 5 s) and RSS memory budgets.
    """
    n_vertices = 16384
    n_rois = 76
    dt = 1.0
    n_steps = 20

    # Deterministic 16,384-vertex -> 76-ROI contiguous mapping.
    rm_16k = ((np.arange(n_vertices, dtype=np.int32) * n_rois) // n_vertices).astype(
        np.int32
    )
    assert rm_16k.min() == 0 and rm_16k.max() == n_rois - 1

    # Vectorized sparse local connectivity: 12 neighbors/vertex -> 196,608 nonzeros.
    offsets = np.array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], dtype=np.int32)
    per_offset_w = np.array(
        [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01],
        dtype=np.float32,
    )
    rows = np.repeat(np.arange(n_vertices, dtype=np.int32), offsets.size)
    cols = (rows + np.tile(offsets, n_vertices)) % n_vertices
    data = np.tile(per_offset_w, n_vertices)
    lc_csr = sp.csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))
    lc_csr.sort_indices()
    assert lc_csr.nnz == n_vertices * 12

    # Delayed 76x76 long-range connectivity with horizon == 15 (max_idelay == 14).
    rng = np.random.RandomState(16384)
    w_76 = rng.uniform(0.0, 0.05, size=(n_rois, n_rois)).astype(np.float64)
    w_76 *= rng.rand(n_rois, n_rois) < 0.25
    np.fill_diagonal(w_76, 0.0)
    d_76 = rng.randint(1, 15, size=(n_rois, n_rois)).astype(np.float64)
    np.fill_diagonal(d_76, 0.0)
    # Guarantee max_idelay == 14 on a non-zero edge.
    w_76[0, 1] = 0.04
    d_76[0, 1] = 14.0

    lcp_16k = LocalConnectivityProjection(
        matrix=lc_csr,
        coupling_strength=np.array([0.8], dtype=np.float64),
        n_vertices=n_vertices,
        region_mapping=rm_16k,
        n_rois=n_rois,
    ).configure(n_nodes=n_vertices)

    intra_76 = IntraProjection(
        weights=sp.csr_matrix(w_76),
        lengths=sp.csr_matrix(d_76 * dt),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=hybrid_coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
    )
    sn_16k = Subnetwork(
        name="cortex16k",
        model=models.Generic2dOscillator(variables_of_interest=("V",)),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=n_vertices,
        projections=[intra_76],
        local_connectivity=lcp_16k,
        surface_region_mapping=rm_16k,
        n_rois=n_rois,
        n_vertices=n_vertices,
    ).configure()
    nets_16k = NetworkSet(subnets=[sn_16k], projections=[]).configure()

    mons_16k = [
        monitors.TemporalAverage(period=5.0),
        monitors.BoldRegionROI(
            period=10.0,
            hrf_length=40.0,
            hrf_kernel=equations.FirstOrderVolterra(),
            variables_of_interest=np.array([0]),
        ),
    ]

    rss_before = _rss_bytes()
    t_start = time.perf_counter()

    net_spec, mon_specs = lower_hybrid_network(
        nets_16k, monitors=mons_16k, nstep=n_steps
    )
    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    runner = ir.IrRunner(compiled_net, mon_plan)

    # 1. Verify cvar-only ROI-pooled history ring geometry.
    csn = compiled_net.subnets[0]
    assert csn.hist_space == ir.SpaceKind.RoiPooled
    assert csn.hist_n_nodes == n_rois
    assert csn.n_nodes == n_vertices
    assert csn.horizon == 15
    assert csn.H_cap == 32
    assert csn.has_local_coupling is True

    # 2. Verify exact hist_ring memory footprint (< 25 KB vs multi-MB vertex ring).
    ring = np.asarray(runner.hist_ring(0))
    expected_ring_bytes = len(csn.hist_cvars) * n_rois * int(csn.H_cap) * 4
    assert ring.nbytes == expected_ring_bytes
    assert ring.nbytes < 25 * 1024, f"hist_ring too large: {ring.nbytes} bytes"
    vertex_full_f64_bytes = int(csn.n_svar) * n_vertices * int(csn.H_cap) * 8
    assert vertex_full_f64_bytes >= 8 * 1024 * 1024

    # 3. Execute 20 steps and verify outputs + wall-time + RSS delta budgets.
    x0_16k = np.zeros((2, n_vertices, 1), dtype=np.float32)
    x0_16k[0, :, 0] = np.linspace(-0.5, 0.6, n_vertices, dtype=np.float32)
    x0_16k[1, :, 0] = np.linspace(0.3, -0.2, n_vertices, dtype=np.float32)
    runner.set_initial_state(0, x0_16k)

    (t_tavg, y_tavg), (t_bold, y_bold) = runner.run(n_steps)
    elapsed = time.perf_counter() - t_start
    rss_delta_mb = max(0, _rss_bytes() - rss_before) / (1024.0 * 1024.0)

    assert t_tavg.shape == (4,)
    assert y_tavg.shape == (4, 1, n_vertices, 1)
    assert np.all(np.isfinite(y_tavg))
    assert float(np.max(np.abs(y_tavg))) > 1e-3

    assert t_bold.shape == (2,)
    assert y_bold.shape == (2, 1, n_rois, 1)
    assert np.all(np.isfinite(y_bold))
    assert float(np.max(np.abs(y_bold))) > 1e-6

    assert elapsed < 5.0, f"16k-vertex benchmark too slow: {elapsed:.3f}s"
    assert rss_delta_mb < 512.0, f"16k-vertex RSS delta too high: {rss_delta_mb:.1f} MB"
