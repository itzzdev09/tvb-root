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

"""Milestone M4 public hybrid adapter & multi-dt contract verification suite.

Covers all M4 exit gates:
1. Unified public APIs & architecture hygiene:
   - Single ``SweepResult`` class across ``hybrid_common``, ``backend``,
     ``notebook``, and ``cpp_hybrid``.
   - ``NetworkSet.available_sweep_params()`` concrete ``coupling``,
     ``projection``, ``model``, and ``stimulus`` keys matching
     ``notebook.available_sweep_params()``.
   - ``tvb.simulator.hybrid`` modules free of module-level ``_cpp_hybrid``,
     ``numba``, or ``cuda`` imports.
   - ``hybrid.Simulator(..., backend="cpp", rng_mode="philox"|"numpy")``
     acceptance, rejection of ``backend="python", rng_mode="philox"``, and
     ``notebook.sweep`` forwarding of ``grid``, ``rng_mode``, ``seed``,
     ``shared_noise``, ``node_indices``, ``features``, and ``bw``.
2. ``StimuliRegion`` ``node_indices`` slicing in both ``CppHybridBackend`` and
   ``ir_adapters`` (plus strict ``ValueError`` rejection on unmapped or
   out-of-bounds sizes).
3. Complete pinned multi-dt rules (1-15) on typed IR (``IrRunner`` &
   ``SweepRunner``):
   - Slow->fast (``K_src=4, K_tgt=1``) delayed linear-ramp interpolation
     (``alpha = ((t1 - 1) % K) / K`` for ``d > 0``) and zero-delay ZOH
     (``alpha = 0`` for ``d == 0``).
   - Fast->slow (``K_src=1, K_tgt=3``) read-time parity, intra-before-inter
     projection ordering, and canonical global gather over non-contiguous
     ``node_indices`` (``[3, 0, 4]`` and ``[1, 2]``).
   - Complete-window ``TemporalAverage`` suppressing trailing partial windows
     and unequal-dt ``SweepResult`` merge guard (Rule 12).
   - Mid-slow-period (``t_abs % K_slow != 0``) ``IrCheckpoint`` byte
     round-trip bitwise continuation (Rule 14) and cadence-aware
     ``network_hash`` rejection (Rule 15).
4. Local & global ``BalloonWindkessel`` continuation via IR with canonical
   ``node_indices`` gather, bitwise mid-BOLD-window ``IrCheckpoint`` resume,
   and parity against ``CppHybridBackend``.
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import hybrid_common
from tvb.simulator.hybrid import NetworkSet, Subnetwork
from tvb.simulator.hybrid import coupling as hybrid_coupling
from tvb.simulator.hybrid.inter_projection import InterProjection
from tvb.simulator.hybrid.intra_projection import IntraProjection
from tvb.simulator.hybrid.simulator import Simulator as HybridSimulator
from tvb.simulator.hybrid.stimulus import Stim

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip(
        "_cpp_hybrid.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp_hybrid.ir
if not hasattr(ir, "SweepRunner") or not hasattr(ir, "IrCheckpoint"):
    pytest.skip(
        "_cpp_hybrid.ir M3a/M3b bindings not available in this build",
        allow_module_level=True,
    )

import tvb.simulator.backend.cpp_hybrid as cpp_hybrid_pkg
from tvb.simulator.backend.cpp_hybrid import backend as cpp_backend_mod
from tvb.simulator.backend.cpp_hybrid import ir_adapters, notebook
from tvb.simulator.backend.cpp_hybrid.backend import CppHybridBackend


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_minimal_connectivity(n_regions: int) -> Connectivity:
    conn = Connectivity(
        centres=np.zeros((n_regions, 3), dtype=np.float64),
        weights=np.zeros((n_regions, n_regions), dtype=np.float64),
        tract_lengths=np.zeros((n_regions, n_regions), dtype=np.float64),
        region_labels=np.array([f"r{i}" for i in range(n_regions)]),
        speed=np.array([1.0], dtype=np.float64),
    )
    conn.configure()
    return conn


def _make_linear_subnet(
    name: str,
    *,
    dt: float,
    nnodes: int,
    gamma: float = -0.2,
    node_indices=None,
    integrator_cls=integrators.HeunDeterministic,
    stochastic_seed: int | None = None,
    nsig: float = 0.02,
    intra_weights: np.ndarray | None = None,
    intra_delay_steps: np.ndarray | None = None,
    intra_a: float = 0.05,
) -> Subnetwork:
    model = models.Linear(gamma=np.array([float(gamma)]))
    model.configure()
    if stochastic_seed is not None:
        nz = noise.Additive(nsig=np.array([float(nsig)]), noise_seed=int(stochastic_seed))
        scheme = integrators.HeunStochastic(dt=float(dt), noise=nz)
    else:
        scheme = integrator_cls(dt=float(dt))
    sn = Subnetwork(
        name=name,
        model=model,
        scheme=scheme,
        nnodes=int(nnodes),
        node_indices=(
            np.asarray(node_indices, dtype=np.int64)
            if node_indices is not None
            else None
        ),
    )
    if intra_weights is not None:
        w = np.asarray(intra_weights, dtype=np.float32)
        if intra_delay_steps is not None:
            l = np.asarray(intra_delay_steps, dtype=np.float32) * float(dt)
        else:
            l = (w != 0).astype(np.float32) * float(dt)
        sn.projections = [
            IntraProjection(
                source_cvar=np.array([0], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=sp.csr_matrix(w),
                lengths=sp.csr_matrix(l),
                cfun=hybrid_coupling.Linear(a=np.array([float(intra_a)]), b=np.array([0.0])),
                scale=1.0,
                cv=1.0,
                dt=float(dt),
            )
        ]
    sn.configure()
    return sn


def _make_inter_proj(
    src: Subnetwork,
    tgt: Subnetwork,
    weights: np.ndarray,
    delay_steps: np.ndarray,
    *,
    a: float = 0.2,
    b: float = 0.0,
    scale: float = 1.0,
) -> InterProjection:
    src_dt = float(src.scheme.dt)
    w = np.asarray(weights, dtype=np.float32)
    l = np.asarray(delay_steps, dtype=np.float32) * src_dt
    return InterProjection(
        source=src,
        target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(l),
        cfun=hybrid_coupling.Linear(a=np.array([float(a)]), b=np.array([float(b)])),
        scale=float(scale),
        cv=1.0,
        dt=src_dt,
    )


def _iter_module_level_imports(tree: ast.Module):
    """Yield (lineno, module_name) for module-level imports (excluding defs/classes)."""
    def _walk_stmts(stmts):
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    yield stmt.lineno, alias.name
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                yield stmt.lineno, mod
                for alias in stmt.names:
                    yield stmt.lineno, f"{mod}.{alias.name}" if mod else alias.name
            elif isinstance(stmt, (ast.If, ast.With, ast.For, ast.While)):
                yield from _walk_stmts(stmt.body)
                yield from _walk_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                yield from _walk_stmts(stmt.body)
                yield from _walk_stmts(stmt.orelse)
                yield from _walk_stmts(stmt.finalbody)
                for handler in stmt.handlers:
                    yield from _walk_stmts(handler.body)
            # Deliberately skip FunctionDef / AsyncFunctionDef / ClassDef bodies.

    yield from _walk_stmts(tree.body)


# ---------------------------------------------------------------------------
# Gate 1: Unified Public APIs & Architecture Hygiene
# ---------------------------------------------------------------------------


def test_unified_sweep_result_and_available_sweep_params():
    """Verify single unified SweepResult, concrete available_sweep_params, and
    backend-neutral module-level imports in tvb.simulator.hybrid."""
    # 1. Single unified SweepResult identity across public entry points.
    assert hybrid_common.SweepResult is cpp_backend_mod.SweepResult
    assert hybrid_common.SweepResult is notebook.SweepResult
    assert hybrid_common.SweepResult is cpp_hybrid_pkg.SweepResult

    # 2. Concrete available_sweep_params() on NetworkSet matching notebook helper.
    sn_a = _make_linear_subnet(
        "A",
        dt=0.1,
        nnodes=2,
        node_indices=[0, 1],
        intra_weights=np.array([[0.0, 0.2], [0.3, 0.0]], dtype=np.float32),
    )
    sn_b = _make_linear_subnet("B", dt=0.1, nnodes=2, node_indices=[2, 3])
    pat = patterns.StimuliRegion.from_weights(
        weight=np.array([1.0, 0.5], dtype=np.float64),
        temporal=equations.Sinusoid(parameters={"amp": 0.5, "frequency": 0.1}),
    )
    stim = Stim(target=sn_a, stimulus=pat, target_cvar=np.array([0], dtype=np.int_))
    sn_a.stimuli = [stim]
    sn_a.configure(simulation_length=1.0)

    proj = _make_inter_proj(
        sn_a,
        sn_b,
        weights=np.array([[0.4, 0.1], [0.2, 0.3]], dtype=np.float32),
        delay_steps=np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
    )
    ns = NetworkSet(subnets=[sn_a, sn_b], projections=[proj]).configure()

    params = ns.available_sweep_params()
    nb_params = notebook.available_sweep_params(ns)
    assert params == nb_params
    assert set(params.keys()) == {"coupling", "projection", "model", "stimulus"}
    assert "coupling_scale" in params["coupling"]
    assert "A.gamma" in params["model"]
    assert "B.gamma" in params["model"]
    assert len(params["projection"]) >= 1
    assert all("<" not in k and ">" not in k for k in params["projection"])
    assert any(k.startswith("A_to_B.") for k in params["projection"])
    assert len(params["stimulus"]) >= 1
    assert any(k.startswith("A.stim") for k in params["stimulus"])

    # 3. tvb.simulator.hybrid must NOT import _cpp_hybrid, numba, or cuda at module level.
    import tvb.simulator.hybrid as hybrid_pkg

    hybrid_dir = pathlib.Path(hybrid_pkg.__file__).resolve().parent
    py_files = sorted(hybrid_dir.glob("*.py"))
    assert len(py_files) >= 5
    forbidden = ("_cpp_hybrid", "numba", "cuda")
    violations = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, mod_name in _iter_module_level_imports(tree):
            lower = mod_name.lower()
            if any(tok in lower for tok in forbidden):
                violations.append(f"{path.name}:{lineno}: {mod_name}")
    assert not violations, f"Forbidden module-level imports in tvb.simulator.hybrid: {violations}"


def test_hybrid_simulator_rng_mode_and_notebook_kwargs():
    """Verify hybrid.Simulator rng_mode handling and notebook.sweep kwarg forwarding."""
    def _build_two_subnet(*, dt: float = 0.1, stochastic: bool = False, with_indices: bool = True):
        sn_a = _make_linear_subnet(
            "A",
            dt=dt,
            nnodes=2,
            gamma=-0.25,
            node_indices=[0, 1] if with_indices else None,
            stochastic_seed=123 if stochastic else None,
            nsig=0.03,
        )
        sn_b = _make_linear_subnet(
            "B",
            dt=dt,
            nnodes=1,
            gamma=-0.15,
            node_indices=[2] if with_indices else None,
            stochastic_seed=456 if stochastic else None,
            nsig=0.03,
        )
        proj = _make_inter_proj(
            sn_a,
            sn_b,
            weights=np.array([[0.3, 0.2]], dtype=np.float32),
            delay_steps=np.array([[1.0, 2.0]], dtype=np.float32),
            a=0.4,
        )
        return NetworkSet(subnets=[sn_a, sn_b], projections=[proj]).configure()

    x0s = [
        np.array([[[0.5], [-0.25]]], dtype=np.float32),
        np.array([[[0.2]]], dtype=np.float32),
    ]

    # 1. hybrid.Simulator with backend="cpp" accepts rng_mode="philox" and "numpy".
    sim_ph = HybridSimulator(
        nets=_build_two_subnet(stochastic=True),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="cpp",
        rng_mode="philox",
    )
    assert sim_ph.rng_mode == "philox"
    sim_ph.configure()
    [(t_ph, y_ph)] = sim_ph.run(initial_conditions=[a.copy() for a in x0s])
    assert y_ph.shape == (10, 1, 3, 1)
    assert np.isfinite(y_ph).all()

    sim_np = HybridSimulator(
        nets=_build_two_subnet(stochastic=True),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="cpp",
        rng_mode="numpy",
    )
    assert sim_np.rng_mode == "numpy"
    sim_np.configure()
    [(t_np, y_np)] = sim_np.run(initial_conditions=[a.copy() for a in x0s])
    assert y_np.shape == (10, 1, 3, 1)
    assert np.isfinite(y_np).all()
    assert not np.allclose(y_ph, y_np)

    # 2. backend="python" rejects rng_mode="philox".
    with pytest.raises(ValueError):
        HybridSimulator(
            nets=_build_two_subnet(stochastic=True),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend="python",
            rng_mode="philox",
        )

    # 3. notebook.sweep forwards grid=True, rng_mode, seed, shared_noise, features,
    #    node_indices, and bw cleanly.
    res_grid = notebook.sweep(
        _build_two_subnet(stochastic=False),
        12,
        grid=True,
        width=4,
        workers=1,
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.2, 0.8],
        **{"A.gamma": [-0.2, -0.5]},
    )
    assert isinstance(res_grid, hybrid_common.SweepResult)
    assert res_grid.sweep_values.shape == (4, 2)
    assert res_grid.merged_tavg.shape == (4, 12, 1, 3, 1)

    res_shared = notebook.sweep(
        _build_two_subnet(stochastic=True),
        16,
        width=4,
        workers=1,
        rng_mode="philox",
        seed=77,
        shared_noise=True,
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.4, 0.4, 0.4],
    )
    np.testing.assert_array_equal(res_shared.tavg["A"][0], res_shared.tavg["A"][1])
    np.testing.assert_array_equal(res_shared.tavg["A"][0], res_shared.tavg["A"][2])

    res_distinct = notebook.sweep(
        _build_two_subnet(stochastic=True),
        16,
        width=4,
        workers=1,
        rng_mode="philox",
        seed=77,
        shared_noise=False,
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.4, 0.4, 0.4],
    )
    assert not np.allclose(res_distinct.tavg["A"][0], res_distinct.tavg["A"][1])

    res_feat = notebook.sweep(
        _build_two_subnet(stochastic=False),
        20,
        width=4,
        workers=1,
        features=["mean", "std"],
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.2, 0.6],
    )
    assert res_feat.online_features is not None
    assert "mean" in res_feat.online_features["A"]
    feat_tbl = res_feat.features(["mean", "std"], subnet="A")
    assert feat_tbl["mean"].shape == (2, 2)
    assert np.isfinite(feat_tbl["std"]).all()

    res_ni = notebook.sweep(
        _build_two_subnet(stochastic=False, with_indices=False),
        10,
        width=4,
        workers=1,
        node_indices={"A": [2, 0], "B": [1]},
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.2, 0.6],
    )
    assert res_ni.merged_tavg.shape == (2, 10, 1, 3, 1)
    np.testing.assert_array_equal(res_ni.merged_tavg[:, :, :, [2, 0], :], res_ni.tavg["A"])
    np.testing.assert_array_equal(res_ni.merged_tavg[:, :, :, [1], :], res_ni.tavg["B"])

    bw_mon = monitors.BalloonWindkessel(
        period=20.0,
        variables_of_interest=np.array([0]),
        drive_baseline=0.0,
        drive_scale=0.1,
    )
    res_bw = notebook.sweep(
        _build_two_subnet(dt=2.5, stochastic=False),
        16,  # 40 ms => 2 emissions at period=20 ms
        width=4,
        workers=1,
        monitor="tavg",
        bw={"global": bw_mon},
        initial_states=[a.copy() for a in x0s],
        coupling_scale=[0.1, 0.3],
    )
    assert res_bw.bw_global is not None
    bw_t, bw_y = res_bw.bw_global
    np.testing.assert_array_equal(bw_t, np.array([10.0, 30.0]))
    assert bw_y.shape == (2, 2, 1, 3, 1)
    assert np.isfinite(bw_y).all()


# ---------------------------------------------------------------------------
# Gate 2: StimuliRegion node_indices Slicing
# ---------------------------------------------------------------------------


def test_stimuli_region_node_indices_slicing():
    """Full-connectome StimuliRegion slices cleanly via Subnetwork.node_indices
    in both CppHybridBackend and ir_adapters, rejecting unmapped/OOB sizes."""
    dt = 0.1
    nstep = 30
    full_weights = np.array([1.0, 0.0, 2.5, 0.0, 4.0], dtype=np.float64)
    sliced_weights = np.array([2.5, 4.0], dtype=np.float64)
    trunc_weights = np.array([1.0, 0.0], dtype=np.float64)
    x0 = np.array([[[0.1], [-0.2]]], dtype=np.float32)

    def _build_stim_net(conn_size: int, weights: np.ndarray, node_indices):
        sn = _make_linear_subnet(
            "sub",
            dt=dt,
            nnodes=2,
            gamma=-0.2,
            node_indices=node_indices,
        )
        conn = _make_minimal_connectivity(conn_size)
        temporal = equations.Sinusoid(parameters={"amp": 1.0, "frequency": 0.2})
        pat = patterns.StimuliRegion(connectivity=conn, weight=weights, temporal=temporal)
        stim = Stim(
            target=sn,
            stimulus=pat,
            target_cvar=np.array([0], dtype=np.int_),
            projection_scale=1.5,
        )
        sn.stimuli = [stim]
        sn.configure(simulation_length=nstep * dt)
        return NetworkSet(subnets=[sn], projections=[]).configure()

    ns_sliced = _build_stim_net(5, full_weights, [2, 4])
    ns_ref = _build_stim_net(2, sliced_weights, [2, 4])
    ns_decoy = _build_stim_net(2, trunc_weights, [2, 4])

    be = CppHybridBackend()
    cpp_sliced = be.compile(ns_sliced).run(nstep, initial_states=[x0.copy()])[0]
    cpp_ref = be.compile(ns_ref).run(nstep, initial_states=[x0.copy()])[0]
    cpp_decoy = be.compile(ns_decoy).run(nstep, initial_states=[x0.copy()])[0]

    np.testing.assert_array_equal(cpp_sliced[0], cpp_ref[0])
    np.testing.assert_allclose(cpp_sliced[1], cpp_ref[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cpp_sliced[2], cpp_ref[2], rtol=1e-6, atol=1e-6)
    assert not np.allclose(cpp_sliced[1], cpp_decoy[1], rtol=1e-2, atol=1e-2)

    ir_sliced = ir_adapters.run_hybrid_slice(ns_sliced, nstep, initial_states=[x0.copy()])[0]
    ir_ref = ir_adapters.run_hybrid_slice(ns_ref, nstep, initial_states=[x0.copy()])[0]
    ir_hook = be.run_ir(ns_sliced, nstep, initial_states=[x0.copy()])[0]

    np.testing.assert_array_equal(ir_sliced[0], ir_ref[0])
    np.testing.assert_array_equal(ir_sliced[1], ir_ref[1])
    np.testing.assert_array_equal(ir_hook[1], ir_sliced[1])
    np.testing.assert_allclose(ir_sliced[1], cpp_ref[1], rtol=1e-5, atol=1e-5)

    # Without node_indices or with out-of-bounds node_indices, both paths raise ValueError.
    ns_no_idx = _build_stim_net(5, full_weights, None)
    ns_oob = _build_stim_net(5, full_weights, [2, 9])
    for bad_ns in (ns_no_idx, ns_oob):
        with pytest.raises(ValueError, match="spatial size"):
            be.compile(bad_ns).run(nstep, initial_states=[x0.copy()])
        with pytest.raises(ValueError, match="spatial size"):
            ir_adapters.run_hybrid_slice(bad_ns, nstep, initial_states=[x0.copy()])


# ---------------------------------------------------------------------------
# Gate 3: Complete Pinned Multi-dt Rules (1-15) on Typed IR
# ---------------------------------------------------------------------------


def test_multirate_rules_linear_ramp_interp_and_zoh():
    """Verify Rules 1, 3, 4, 7, 8: slow->fast (K_src=4, K_tgt=1) delayed
    linear-ramp interpolation (alpha=((t1-1)%K)/K for d>0) and zero-delay ZOH
    (alpha=0 for d==0) analytically, on IrRunner, SweepRunner, and CppHybridBackend."""
    dt0 = 0.25
    k_slow = 4
    dt_slow = k_slow * dt0  # 1.0 ms
    nstep = 20

    # Slow source S: Linear(gamma=0) + constant stimulus 1.0 -> exact integer ramp
    # x_S = 1, 2, 3, 4, 5 at ticks t1 = 4, 8, 12, 16, 20.
    sn_s = _make_linear_subnet(
        "S",
        dt=dt_slow,
        nnodes=1,
        gamma=0.0,
        integrator_cls=integrators.EulerDeterministic,
    )
    pat_const = patterns.StimuliRegion.from_weights(
        weight=np.array([1.0], dtype=np.float64),
        temporal=equations.Linear(parameters={"a": 0.0, "b": 1.0}),
    )
    sn_s.stimuli = [
        Stim(
            target=sn_s,
            stimulus=pat_const,
            target_cvar=np.array([0], dtype=np.int_),
            projection_scale=1.0,
        )
    ]
    sn_s.configure(simulation_length=nstep * dt0)

    # Fast target F: 2 nodes. Node 0 gets delayed edge (d=1), node 1 gets ZOH edge (d=0).
    sn_f = _make_linear_subnet(
        "F",
        dt=dt0,
        nnodes=2,
        gamma=0.0,
        integrator_cls=integrators.EulerDeterministic,
    )
    proj_sf = _make_inter_proj(
        sn_s,
        sn_f,
        weights=np.array([[1.0], [1.0]], dtype=np.float32),
        delay_steps=np.array([[1.0], [0.0]], dtype=np.float32),
        a=1.0,
        b=0.0,
        scale=1.0,
    )
    ns = NetworkSet(subnets=[sn_s, sn_f], projections=[proj_sf]).configure()

    x0s = [
        np.zeros((1, 1, 1), dtype=np.float32),
        np.zeros((1, 2, 1), dtype=np.float32),
    ]

    # Exact analytical coupling on F for master ticks t1 = 1..nstep.
    t1 = np.arange(1, nstep + 1, dtype=np.int64)
    m = (t1 - 1) // k_slow
    alpha = ((t1 - 1) % k_slow).astype(np.float32) / np.float32(k_slow)
    b0_del = np.maximum(0, m - 1).astype(np.float32)
    b1_del = m.astype(np.float32)
    expected_c_delayed = b0_del + alpha * (b1_del - b0_del)
    expected_c_zoh = m.astype(np.float32)
    expected_c = np.stack([expected_c_delayed, expected_c_zoh], axis=1)  # (nstep, 2)
    expected_x_f = np.cumsum(expected_c, axis=0, dtype=np.float64) * dt0

    ir_out = ir_adapters.run_hybrid_slice(
        ns,
        nstep,
        initial_states=x0s,
        monitors=[],
        subnet_monitors={"F": [monitors.AfferentCoupling(), monitors.Raw()]},
    )
    _, ir_c_f = ir_out[0]
    _, ir_x_f = ir_out[1]

    np.testing.assert_allclose(ir_c_f[:, 0, :, 0], expected_c, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(ir_x_f[:, 0, :, 0], expected_x_f, rtol=0.0, atol=1e-6)

    # Verify parity against CppHybridBackend (both tavg state and ctavg coupling).
    cpp_out = CppHybridBackend().compile(ns).run(nstep, initial_states=x0s)
    _, cpp_x_f, cpp_c_f = cpp_out[1]
    np.testing.assert_allclose(cpp_c_f[:, 0, :, 0], expected_c, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(cpp_x_f[:, 0, :, 0], expected_x_f, rtol=0.0, atol=1e-6)

    # Verify SweepRunner produces identical interpolation scaled across SIMD lanes.
    sw_res = CppHybridBackend().sweep_ir(
        ns,
        nstep,
        {"S_to_F.scale": np.array([1.0, 2.0, 0.5], dtype=np.float32)},
        initial_states=x0s,
        width=4,
        n_threads=1,
    )
    _, sw_x_f = sw_res.monitor_outputs[1]
    np.testing.assert_allclose(sw_x_f[0, :, 0, :, 0], expected_x_f, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(sw_x_f[1, :, 0, :, 0], 2.0 * expected_x_f, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(sw_x_f[2, :, 0, :, 0], 0.5 * expected_x_f, rtol=0.0, atol=1e-6)


def test_multirate_fast_to_slow_and_intra_then_inter_order():
    """Verify Rules 2, 5, 6, 9: fast->slow (K_src=1, K_tgt=3) read-time parity,
    intra-before-inter projection ordering, and canonical global gather over
    non-contiguous node_indices ([3, 0, 4] and [1, 2])."""
    dt_fast = 0.125
    k_slow = 3
    dt_slow = k_slow * dt_fast  # 0.375 ms (exact binary float)
    nstep = 30  # 10 slow steps

    sn_f = _make_linear_subnet(
        "F",
        dt=dt_fast,
        nnodes=3,
        gamma=-0.15,
        node_indices=[3, 0, 4],
        intra_weights=np.array(
            [[0.0, 0.25, 0.10], [0.15, 0.0, 0.30], [0.20, 0.05, 0.0]],
            dtype=np.float32,
        ),
        intra_delay_steps=np.array(
            [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0], [1.0, 3.0, 0.0]],
            dtype=np.float32,
        ),
        intra_a=0.12,
    )
    sn_s = _make_linear_subnet(
        "S",
        dt=dt_slow,
        nnodes=2,
        gamma=-0.10,
        node_indices=[1, 2],
        intra_weights=np.array([[0.0, 0.35], [0.20, 0.0]], dtype=np.float32),
        intra_delay_steps=np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float32),
        intra_a=0.15,
    )
    p_fs = _make_inter_proj(
        sn_f,
        sn_s,
        weights=np.array([[0.4, 0.2, 0.1], [0.15, 0.3, 0.25]], dtype=np.float32),
        delay_steps=np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 3.0]], dtype=np.float32),
        a=0.25,
    )
    p_sf = _make_inter_proj(
        sn_s,
        sn_f,
        weights=np.array([[0.2, 0.1], [0.1, 0.3], [0.25, 0.15]], dtype=np.float32),
        delay_steps=np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 1.0]], dtype=np.float32),
        a=0.18,
    )
    ns = NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    x0_f = np.array([[[0.4], [-0.3], [0.6]]], dtype=np.float32)
    x0_s = np.array([[[-0.5], [0.7]]], dtype=np.float32)
    x0s = [x0_f, x0_s]

    # Rule 2: CompiledNetwork preserves all 4 projections (2 intra + 2 inter) in deterministic order.
    net_spec, _ = ir_adapters.lower_hybrid_network(ns)
    cnet = ir.compile_network(net_spec)
    assert cnet.n_projections == 4

    # Local IR runs vs CppHybridBackend (fast->slow Rule 5 + intra/inter parity).
    ir_local = ir_adapters.run_hybrid_slice(ns, nstep, initial_states=x0s, monitors=None)
    t_f, y_f = ir_local[0]
    t_s, y_s = ir_local[1]
    assert y_f.shape == (nstep, 1, 3, 1)
    assert y_s.shape == (nstep // k_slow, 1, 2, 1)

    cpp_raw = CppHybridBackend().compile(ns).run(nstep, initial_states=x0s)
    _, cpp_y_f, _ = cpp_raw[0]
    _, cpp_y_s, _ = cpp_raw[1]
    np.testing.assert_allclose(y_f, cpp_y_f, rtol=1e-5, atol=1e-6)
    # Slow subnet commits on active ticks t1 = 3, 6, ..., 30 (0-based indices 2, 5, ..., 29).
    np.testing.assert_allclose(y_s, cpp_y_s[k_slow - 1 :: k_slow], rtol=1e-5, atol=1e-6)

    # Global gather over non-contiguous node_indices [3, 0, 4] and [1, 2].
    ir_global = ir_adapters.run_hybrid_slice(
        ns,
        nstep,
        initial_states=x0s,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=dt_slow)],
    )
    _, g_raw = ir_global[0]
    t_gtavg, g_tavg = ir_global[1]
    assert g_raw.shape == (nstep, 1, 5, 1)
    np.testing.assert_array_equal(g_raw[:, :, [3, 0, 4], :], y_f)
    np.testing.assert_array_equal(g_raw[k_slow - 1 :: k_slow, :, [1, 2], :], y_s)
    # Rule 9: slow nodes hold previous committed value on off-ticks.
    np.testing.assert_array_equal(g_raw[0][:, [1, 2], :], x0_s)
    np.testing.assert_array_equal(g_raw[1][:, [1, 2], :], x0_s)
    np.testing.assert_array_equal(g_raw[3][:, [1, 2], :], y_s[0])

    # Global TemporalAverage matches exact 3-tick window mean and CppHybridBackend.
    assert g_tavg.shape == (nstep // k_slow, 1, 5, 1)
    expected_tavg = g_raw.reshape(nstep // k_slow, k_slow, 1, 5, 1).mean(axis=1)
    np.testing.assert_allclose(g_tavg, expected_tavg, rtol=1e-6, atol=1e-6)
    cpp_tavg = CppHybridBackend().compile(ns).run(
        nstep,
        initial_states=x0s,
        monitors=[monitors.TemporalAverage(period=dt_slow)],
    )[0][0]
    np.testing.assert_allclose(t_gtavg, cpp_tavg[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_tavg, cpp_tavg[1], rtol=1e-5, atol=1e-6)


def test_multirate_partial_windows_and_unequal_dt_merge_guard():
    """Verify complete-window TemporalAverage suppresses trailing partial windows
    and unequal-dt subnets enforce Rule 12 on unified SweepResult."""
    dt_fast = 0.125
    dt_slow = 0.25
    sn_f = _make_linear_subnet("fast", dt=dt_fast, nnodes=2, gamma=-0.2, node_indices=[0, 1])
    sn_s = _make_linear_subnet("slow", dt=dt_slow, nnodes=2, gamma=-0.15, node_indices=[2, 3])
    proj = _make_inter_proj(
        sn_f,
        sn_s,
        weights=np.array([[0.3, 0.1], [0.2, 0.25]], dtype=np.float32),
        delay_steps=np.array([[1.0, 2.0], [1.0, 1.0]], dtype=np.float32),
    )
    ns_unequal = NetworkSet(subnets=[sn_f, sn_s], projections=[proj]).configure()
    x0s = [
        np.array([[[0.5], [-0.4]]], dtype=np.float32),
        np.array([[[0.2], [0.6]]], dtype=np.float32),
    ]

    # 13 master ticks with period=0.5 (istep=4): 3 complete windows (4, 8, 12),
    # trailing tick 13 is a partial window and MUST NOT be emitted.
    nstep_partial = 13
    out = ir_adapters.run_hybrid_slice(
        ns_unequal,
        nstep_partial,
        initial_states=x0s,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=0.5)],
    )
    _, y_raw = out[0]
    t_tavg, y_tavg = out[1]
    assert y_raw.shape == (13, 1, 4, 1)
    assert t_tavg.shape == (3,)
    assert y_tavg.shape == (3, 1, 4, 1)
    np.testing.assert_allclose(t_tavg, np.array([0.25, 0.75, 1.25]), rtol=0.0, atol=1e-12)
    for w in range(3):
        np.testing.assert_allclose(
            y_tavg[w], y_raw[4 * w : 4 * (w + 1)].mean(axis=0), rtol=1e-6, atol=1e-6
        )

    # Rule 12: unequal-dt SweepResult keeps merged_tavg=None by default and raises
    # ValueError when merge=True is explicitly requested.
    grid = {"fast.gamma": np.array([-0.2, -0.4], dtype=np.float32)}
    res_unequal = ir_adapters.run_ir_sweep_result(
        ns_unequal,
        20,
        grid,
        initial_states=x0s,
        width=4,
        n_threads=1,
    )
    assert isinstance(res_unequal, hybrid_common.SweepResult)
    assert res_unequal.merged_tavg is None
    assert res_unequal.tavg["fast"].shape == (2, 20, 1, 2, 1)
    assert res_unequal.tavg["slow"].shape == (2, 10, 1, 2, 1)

    with pytest.raises(ValueError, match="unequal dt"):
        ir_adapters.run_ir_sweep_result(
            ns_unequal,
            20,
            grid,
            initial_states=x0s,
            width=4,
            n_threads=1,
            merge=True,
        )

    cpp_sw = CppHybridBackend().sweep(
        ns_unequal, grid, nstep=20, initial_states=x0s, width=4, n_workers=1
    )
    assert cpp_sw.merged_tavg is None

    # Equal-dt control: merge=True succeeds and places nodes at canonical node_indices.
    sn_a = _make_linear_subnet("fast", dt=0.1, nnodes=2, gamma=-0.2, node_indices=[2, 0])
    sn_b = _make_linear_subnet("slow", dt=0.1, nnodes=1, gamma=-0.15, node_indices=[1])
    p_eq = _make_inter_proj(
        sn_a,
        sn_b,
        weights=np.array([[0.3, 0.2]], dtype=np.float32),
        delay_steps=np.array([[1.0, 1.0]], dtype=np.float32),
    )
    ns_equal = NetworkSet(subnets=[sn_a, sn_b], projections=[p_eq]).configure()
    x0_eq = [
        np.array([[[0.5], [-0.4]]], dtype=np.float32),
        np.array([[[0.2]]], dtype=np.float32),
    ]
    res_equal = ir_adapters.run_ir_sweep_result(
        ns_equal,
        12,
        grid,
        initial_states=x0_eq,
        width=4,
        n_threads=1,
        merge=True,
    )
    assert res_equal.merged_tavg is not None
    assert res_equal.merged_tavg.shape == (2, 12, 1, 3, 1)
    np.testing.assert_array_equal(
        res_equal.merged_tavg[:, :, :, [2, 0], :], res_equal.tavg["fast"]
    )
    np.testing.assert_array_equal(
        res_equal.merged_tavg[:, :, :, [1], :], res_equal.tavg["slow"]
    )


def test_multirate_mid_period_checkpoint_resume():
    """Verify Rule 14 & Rule 15: mid-slow-period (t_abs % K_slow != 0)
    IrCheckpoint byte round-trip matches unsplit multi-rate stochastic run
    bitwise, and cadence changes invalidate network_hash."""
    dt_fast = 0.125
    k_slow = 4
    dt_slow = k_slow * dt_fast  # 0.5 ms (exact binary float)
    n_total = 35
    n_split = 13  # 13 % 4 == 1 (mid-slow-period AND mid-TemporalAverage-window)

    def _build_mr_net(slow_dt: float):
        sn_f = _make_linear_subnet(
            "fast",
            dt=dt_fast,
            nnodes=2,
            gamma=-0.2,
            node_indices=[0, 1],
            stochastic_seed=555,
            nsig=0.02,
        )
        sn_s = _make_linear_subnet(
            "slow",
            dt=slow_dt,
            nnodes=1,
            gamma=-0.12,
            node_indices=[2],
            stochastic_seed=777,
            nsig=0.02,
        )
        p_fs = _make_inter_proj(
            sn_f,
            sn_s,
            weights=np.array([[0.35, 0.2]], dtype=np.float32),
            delay_steps=np.array([[1.0, 2.0]], dtype=np.float32),
            a=0.25,
        )
        p_sf = _make_inter_proj(
            sn_s,
            sn_f,
            weights=np.array([[0.2], [0.3]], dtype=np.float32),
            delay_steps=np.array([[1.0], [2.0]], dtype=np.float32),
            a=0.15,
        )
        return NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    ns = _build_mr_net(dt_slow)
    x0s = [
        np.array([[[0.3], [-0.25]]], dtype=np.float32),
        np.array([[[0.45]]], dtype=np.float32),
    ]
    net_spec, mon_specs = ir_adapters.lower_hybrid_network(
        ns,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=dt_slow)],
        subnet_monitors={"slow": [monitors.Raw()]},
        rng_mode="philox",
    )
    cnet = ir.compile_network(net_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)

    # Unsplit reference.
    r_ref = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r_ref.set_initial_state(si, x0)
    ref_out = r_ref.run(n_total)
    ref_states = [r_ref.state(si).copy() for si in range(2)]

    # Split mid-slow-period via canonical checkpoint bytes.
    r1 = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r1.set_initial_state(si, x0)
    part1 = r1.run(n_split)
    assert int(r1.t_abs) == n_split
    assert (n_split % k_slow) != 0

    blob = r1.snapshot().to_bytes()
    ckpt = ir.IrCheckpoint.from_bytes(blob)

    r2 = ir.IrRunner(cnet, mplan)
    r2.restore(ckpt)
    assert int(r2.t_abs) == n_split
    part2 = r2.run(n_total - n_split)
    assert int(r2.t_abs) == n_total

    for mi, ((t_ref, y_ref), (t1, y1), (t2, y2)) in enumerate(zip(ref_out, part1, part2)):
        np.testing.assert_array_equal(
            np.concatenate([t1, t2]), t_ref, err_msg=f"monitor {mi} times"
        )
        np.testing.assert_array_equal(
            np.concatenate([y1, y2], axis=0), y_ref, err_msg=f"monitor {mi} data"
        )
    for si in range(2):
        np.testing.assert_array_equal(r2.state(si), ref_states[si])

    # Rule 15: changing slow dt alters network_hash and rejects checkpoint restore.
    ns_alt = _build_mr_net(2 * dt_fast)
    alt_spec, alt_mons = ir_adapters.lower_hybrid_network(
        ns_alt,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=dt_slow)],
        subnet_monitors={"slow": [monitors.Raw()]},
        rng_mode="philox",
    )
    cnet_alt = ir.compile_network(alt_spec)
    assert cnet_alt.network_hash != cnet.network_hash
    r_alt = ir.IrRunner(cnet_alt, ir.plan_monitors(cnet_alt, alt_mons))
    with pytest.raises(ValueError):
        r_alt.restore(ckpt)


# ---------------------------------------------------------------------------
# Gate 4: Local & Global BalloonWindkessel Continuation via IR
# ---------------------------------------------------------------------------


def test_local_and_global_balloon_windkessel_ir_continuation():
    """Multi-subnet multi-rate network with BOTH local and global
    BalloonWindkessel monitors (with non-contiguous node_indices gather):
    mid-BOLD-window IrCheckpoint split/resume matches unsplit bitwise AND
    matches CppHybridBackend BW output."""
    dt_fast = 2.5  # divides 10 ms (4 ticks per 10 ms)
    dt_slow = 5.0  # divides 10 ms (2 ticks per 10 ms; K_slow = 2)
    n_total = 43   # 107.5 ms => 5 complete 20 ms BOLD windows + 7.5 ms partial tail
    n_split = 15   # 37.5 ms => mid-10ms-drive, mid-20ms-BOLD, AND mid-slow-period

    def _build_bw_net():
        sn_f = _make_linear_subnet(
            "fast",
            dt=dt_fast,
            nnodes=2,
            gamma=-0.02,
            node_indices=[2, 0],
            integrator_cls=integrators.EulerDeterministic,
        )
        sn_s = _make_linear_subnet(
            "slow",
            dt=dt_slow,
            nnodes=1,
            gamma=-0.015,
            node_indices=[1],
            integrator_cls=integrators.EulerDeterministic,
        )
        p_fs = _make_inter_proj(
            sn_f,
            sn_s,
            weights=np.array([[0.3, 0.2]], dtype=np.float32),
            delay_steps=np.array([[1.0, 2.0]], dtype=np.float32),
            a=0.01,
        )
        p_sf = _make_inter_proj(
            sn_s,
            sn_f,
            weights=np.array([[0.25], [0.15]], dtype=np.float32),
            delay_steps=np.array([[1.0], [1.0]], dtype=np.float32),
            a=0.01,
        )
        return NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    def _mk_bw():
        return monitors.BalloonWindkessel(
            period=20.0,
            variables_of_interest=np.array([0]),
            drive_baseline=0.5,
            drive_scale=0.2,
        )

    ns = _build_bw_net()
    x0s = [
        np.array([[[1.2], [-0.8]]], dtype=np.float32),
        np.array([[[0.9]]], dtype=np.float32),
    ]

    net_spec, mon_specs = ir_adapters.lower_hybrid_network(
        ns,
        monitors=[_mk_bw()],
        subnet_monitors={"fast": [_mk_bw()], "slow": [_mk_bw()]},
    )
    cnet = ir.compile_network(net_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)

    # 1. Unsplit IR run.
    r_ref = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r_ref.set_initial_state(si, x0)
    ref_out = r_ref.run(n_total)

    expected_times = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float64)
    expected_shapes = [(5, 1, 3, 1), (5, 1, 2, 1), (5, 1, 1, 1)]
    for (t_ref, y_ref), exp_shape in zip(ref_out, expected_shapes):
        np.testing.assert_array_equal(t_ref, expected_times)
        assert y_ref.shape == exp_shape
        assert np.isfinite(y_ref).all()
        assert np.any(np.abs(y_ref) > 1e-7)

    # 2. Mid-BOLD-window split & byte round-trip resume matches unsplit bitwise.
    r1 = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r1.set_initial_state(si, x0)
    part1 = r1.run(n_split)
    assert len(part1[0][0]) == 1  # only the first 20 ms window completed by 37.5 ms

    blob = r1.snapshot().to_bytes()
    ckpt = ir.IrCheckpoint.from_bytes(blob)

    r2 = ir.IrRunner(cnet, mplan)
    r2.restore(ckpt)
    assert int(r2.t_abs) == n_split
    part2 = r2.run(n_total - n_split)

    for mi, ((t_ref, y_ref), (t1, y1), (t2, y2)) in enumerate(zip(ref_out, part1, part2)):
        np.testing.assert_array_equal(
            np.concatenate([t1, t2]), t_ref, err_msg=f"BW monitor {mi} times"
        )
        np.testing.assert_array_equal(
            np.concatenate([y1, y2], axis=0), y_ref, err_msg=f"BW monitor {mi} data"
        )

    # 3. Parity against CppHybridBackend for global BW + both local BW monitors.
    cpp_glob, cpp_local = CppHybridBackend().compile(_build_bw_net()).run(
        n_total,
        initial_states=[x.copy() for x in x0s],
        monitors=[_mk_bw()],
        subnet_monitors={"fast": [_mk_bw()], "slow": [_mk_bw()]},
    )
    cpp_t_glob, cpp_y_glob = cpp_glob[0][0]
    cpp_t_fast, cpp_y_fast = cpp_local["fast"][0]
    cpp_t_slow, cpp_y_slow = cpp_local["slow"][0]

    np.testing.assert_array_equal(ref_out[0][0], cpp_t_glob)
    np.testing.assert_allclose(ref_out[0][1], cpp_y_glob, rtol=1e-6, atol=1e-7)

    np.testing.assert_array_equal(ref_out[1][0], cpp_t_fast)
    np.testing.assert_allclose(ref_out[1][1], cpp_y_fast, rtol=1e-6, atol=1e-7)

    np.testing.assert_array_equal(ref_out[2][0], cpp_t_slow)
    np.testing.assert_allclose(ref_out[2][1], cpp_y_slow, rtol=1e-6, atol=1e-7)

    # Fast subnet shares the master clock (K=1), so global gather at [2, 0] matches local fast BW.
    np.testing.assert_allclose(ref_out[0][1][:, :, [2, 0], :], ref_out[1][1], rtol=1e-6, atol=1e-7)
