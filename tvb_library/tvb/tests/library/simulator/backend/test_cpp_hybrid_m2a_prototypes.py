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

"""Milestone M2a prototype verification for ``cpp_hybrid`` v2 typed IR.

Covers all M2a exit gates:
1. Versioned IR (``IR_VERSION == 1``, ``net.ir_version == 1``) and invalid graph
   rejections (mixed Node/RoiPooled history consumers, out-of-bounds or
   mismatched-length ``region_mapping``, invalid ``LocalCouplingSpec`` CSR,
   negative ``idelays``, NaN projection weights, non-square
   ``PreSigmoidalClassicDynamic``).
2. Nonlinear surface prototypes (``LarterBreakspear`` ``L @ QV(V)`` and
   ``Kuramoto`` ``sin(L @ theta)``) on a synthetic ``Cortex`` with unmapped
   subcortical ROIs, zero-padded nondiagonal asymmetric local CSR, unequal
   vertex initial conditions, and cvar-only ROI-pooled history rings.
3. Two-output ``PreSigmoidalClassicDynamic`` (both ``globalT=False`` and
   ``globalT=True``) against classic Python ``Simulator`` on an asymmetric
   4-node delayed graph with missing self-edges, plus divergence from
   ``PreSigmoidalHybridDynamic`` and static ``PreSigmoidal`` parity.
4. ``tvb_framework`` ``SimulationHistory`` / ``SimulationHistoryH5`` on-disk
   HDF5 write -> fresh-Simulator reload -> continue mid-window round-trip.
"""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip(
        "_cpp_hybrid.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp_hybrid.ir

if not hasattr(ir, "IR_VERSION") or not hasattr(ir, "SpaceKind"):
    pytest.skip(
        "_cpp_hybrid.ir M2a extensions not available in this build",
        allow_module_level=True,
    )

from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    lower_classic_simulator,
    run_classic_slice,
)


# ---------------------------------------------------------------------------
# Shared synthetic geometry, connectivity, and IR builders
# ---------------------------------------------------------------------------

SURF_DT = 0.05
SURF_PERIOD = 0.25  # istep = 5

# 5-ROI asymmetric delayed connectivity: ROIs 0, 1, 2 cortical; ROIs 3, 4 subcortical.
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

# 6-vertex nondiagonal asymmetric local connectivity (padded to 8x8 by Cortex).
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
SURF_FULL_RM = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)


def _make_connectivity(weights, delay_steps, dt, speed=1.0):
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
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _make_synthetic_cortex(conn, coupling_strength=1.0):
    """Build a 6-vertex synthetic Cortex with 2 unmapped subcortical ROIs (no disk I/O)."""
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
    cortex = Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([float(coupling_strength)], dtype=np.float64),
    )
    return cortex


def _make_valid_regional_spec(
    *,
    n_nodes=3,
    weights=None,
    indices=None,
    indptr=None,
    idelays=None,
    local_coupling=None,
    surface_map=None,
):
    sn = ir.SubnetSpec()
    sn.name = "lin"
    sn.model_name = "Linear"
    sn.n_nodes = n_nodes
    sn.n_modes = 1
    sn.dt = 0.05
    sn.integrator = ir.IntegratorKind.Heun
    sn.params = np.full(n_nodes, -0.5, dtype=np.float32)
    if local_coupling is not None:
        sn.local_coupling = local_coupling
    if surface_map is not None:
        sn.surface_map = surface_map

    proj = ir.ProjectionSpec()
    proj.name = "intra"
    proj.src_subnet = 0
    proj.tgt_subnet = 0
    proj.weights = (
        np.array([0.2, 0.4, 0.3], dtype=np.float32) if weights is None else weights
    )
    proj.indices = (
        np.array([1, 2, 0], dtype=np.int32) if indices is None else indices
    )
    proj.indptr = (
        np.array([0, 1, 2, 3], dtype=np.int32) if indptr is None else indptr
    )
    proj.idelays = (
        np.array([0, 1, 2], dtype=np.int32) if idelays is None else idelays
    )
    proj.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj.coupling_kind = ir.CouplingKind.Linear
    proj.coupling_params = np.array([0.25, 0.0], dtype=np.float32)
    proj.scale = 1.0

    net = ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = [proj]
    net.coupling_schedule = ir.CouplingStageMode.OncePerStep
    net.profile = ir.ScientificProfile.ClassicCompat
    return net


def _make_valid_surface_ir_spec(
    *,
    region_mapping=None,
    n_rois=5,
    n_vertices=6,
    local_coupling=None,
    extra_projections=None,
):
    n_nodes = 8
    rm_arr = SURF_FULL_RM.copy() if region_mapping is None else region_mapping

    sn = ir.SubnetSpec()
    sn.name = "surf"
    sn.model_name = "Linear"
    sn.n_nodes = n_nodes
    sn.n_modes = 1
    sn.dt = 0.05
    sn.integrator = ir.IntegratorKind.Heun
    sn.params = np.full(n_nodes, -0.5, dtype=np.float32)
    sn.surface_map = ir.SurfaceRegionMapSpec(
        n_rois=n_rois,
        n_vertices=n_vertices,
        region_mapping=rm_arr,
    )
    if local_coupling is not None:
        sn.local_coupling = local_coupling
    else:
        lc_padded = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        lc_padded[:6, :6] = SURF_LOCAL_DENSE_6.astype(np.float32)
        lc_csr = sp.csr_matrix(lc_padded)
        sn.local_coupling = ir.LocalCouplingSpec(
            weights=np.ascontiguousarray(lc_csr.data, dtype=np.float32),
            indices=np.ascontiguousarray(lc_csr.indices, dtype=np.int32),
            indptr=np.ascontiguousarray(lc_csr.indptr, dtype=np.int32),
        )

    # 5x5 ROI-space projection broadcast to 8 nodes.
    proj_roi = ir.ProjectionSpec()
    proj_roi.name = "roi_conn"
    proj_roi.src_subnet = 0
    proj_roi.tgt_subnet = 0
    proj_roi.weights = np.array([0.2, 0.3, 0.4, 0.5, 0.1], dtype=np.float32)
    proj_roi.indices = np.array([1, 2, 3, 4, 0], dtype=np.int32)
    proj_roi.indptr = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    proj_roi.idelays = np.array([1, 2, 0, 1, 3], dtype=np.int32)
    proj_roi.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj_roi.coupling_kind = ir.CouplingKind.Linear
    proj_roi.coupling_params = np.array([0.3, 0.0], dtype=np.float32)
    proj_roi.scale = 1.0
    proj_roi.src_history_space = ir.SpaceKind.RoiPooled
    proj_roi.tgt_state_space = ir.SpaceKind.RoiPooled
    proj_roi.csr_row_space = ir.SpaceKind.RoiPooled
    proj_roi.csr_col_space = ir.SpaceKind.RoiPooled
    proj_roi.broadcast_space = ir.SpaceKind.Node

    projs = [proj_roi]
    if extra_projections:
        projs.extend(extra_projections)

    net = ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = projs
    net.coupling_schedule = ir.CouplingStageMode.OncePerStep
    net.profile = ir.ScientificProfile.ClassicCompat
    return net


# ---------------------------------------------------------------------------
# Gate 1: Versioned IR & invalid graph rejections
# ---------------------------------------------------------------------------


def test_ir_version_and_invalid_graph_rejections():
    assert ir.IR_VERSION == 1

    # Valid regional network.
    net_reg = ir.compile_network(_make_valid_regional_spec())
    assert net_reg.ir_version == 1
    assert net_reg.subnets[0].hist_space == ir.SpaceKind.Node
    assert net_reg.subnets[0].hist_n_nodes == 3
    assert net_reg.subnets[0].has_local_coupling is False

    # Valid surface network.
    net_surf = ir.compile_network(_make_valid_surface_ir_spec())
    assert net_surf.ir_version == 1
    assert net_surf.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert net_surf.subnets[0].hist_n_nodes == 5
    assert net_surf.subnets[0].has_local_coupling is True

    # 1. Mixed Node + RoiPooled history consumers on the same subnet.
    proj_node = ir.ProjectionSpec()
    proj_node.name = "node_conn"
    proj_node.src_subnet = 0
    proj_node.tgt_subnet = 0
    proj_node.weights = np.ones(8, dtype=np.float32) * 0.1
    proj_node.indices = np.arange(8, dtype=np.int32)
    proj_node.indptr = np.arange(9, dtype=np.int32)
    proj_node.idelays = np.zeros(8, dtype=np.int32)
    proj_node.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj_node.coupling_kind = ir.CouplingKind.Linear
    proj_node.coupling_params = np.array([0.1, 0.0], dtype=np.float32)
    proj_node.scale = 1.0
    proj_node.src_history_space = ir.SpaceKind.Node
    proj_node.tgt_state_space = ir.SpaceKind.Node
    proj_node.csr_row_space = ir.SpaceKind.Node
    proj_node.csr_col_space = ir.SpaceKind.Node
    proj_node.broadcast_space = ir.SpaceKind.Node

    mixed_spec = _make_valid_surface_ir_spec(extra_projections=[proj_node])
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(mixed_spec)

    # 2. Out-of-bounds region_mapping entries (negative and >= n_rois).
    rm_neg = SURF_FULL_RM.copy()
    rm_neg[2] = -1
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_surface_ir_spec(region_mapping=rm_neg))

    rm_high = SURF_FULL_RM.copy()
    rm_high[5] = 5  # n_rois == 5 => max valid index is 4
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_surface_ir_spec(region_mapping=rm_high))

    # 3. Mismatched region_mapping length (6 != n_nodes 8).
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_surface_ir_spec(region_mapping=SURF_VERTEX_RM.copy())
        )

    # 4. Invalid LocalCouplingSpec CSR: bad indptr length, non-zero start,
    #    non-monotonic indptr, out-of-range col, NaN weight.
    bad_lc_indptr_len = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([1], dtype=np.int32),
        indptr=np.array([0, 1, 1], dtype=np.int32),  # len 3 != n_nodes + 1 (4)
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_indptr_len))

    bad_lc_indptr_start = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([1], dtype=np.int32),
        indptr=np.array([1, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_regional_spec(local_coupling=bad_lc_indptr_start)
        )

    bad_lc_indptr_mono = ir.LocalCouplingSpec(
        weights=np.array([0.5, 0.2], dtype=np.float32),
        indices=np.array([1, 2], dtype=np.int32),
        indptr=np.array([0, 2, 1, 2], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_indptr_mono))

    bad_lc_col_oob = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([3], dtype=np.int32),  # n_nodes == 3
        indptr=np.array([0, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_col_oob))

    bad_lc_col_neg = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([-1], dtype=np.int32),
        indptr=np.array([0, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_col_neg))

    bad_lc_nan_weight = ir.LocalCouplingSpec(
        weights=np.array([np.nan], dtype=np.float32),
        indices=np.array([1], dtype=np.int32),
        indptr=np.array([0, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_nan_weight))

    # 5. Negative idelays.
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_regional_spec(idelays=np.array([0, -1, 2], dtype=np.int32))
        )

    # 6. NaN projection weights.
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_regional_spec(
                weights=np.array([0.2, np.nan, 0.3], dtype=np.float32)
            )
        )

    # 7. Non-square PreSigmoidalClassicDynamic (src n_nodes=3 != tgt n_nodes=4).
    mpr_info = ir.find_model_by_name("MontbrioPazoRoxin")
    assert mpr_info is not None

    sn_src = ir.SubnetSpec()
    sn_src.name = "src3"
    sn_src.model_name = "MontbrioPazoRoxin"
    sn_src.n_nodes = 3
    sn_src.n_modes = 1
    sn_src.dt = 0.01
    sn_src.integrator = ir.IntegratorKind.Heun
    sn_src.params = np.array(
        [1.0, 1.0, -5.0, 15.0, 0.0, 0.8, 0.6], dtype=np.float32
    )

    sn_tgt = ir.SubnetSpec()
    sn_tgt.name = "tgt4"
    sn_tgt.model_name = "MontbrioPazoRoxin"
    sn_tgt.n_nodes = 4
    sn_tgt.n_modes = 1
    sn_tgt.dt = 0.01
    sn_tgt.integrator = ir.IntegratorKind.Heun
    sn_tgt.params = np.array(
        [1.0, 1.0, -5.0, 15.0, 0.0, 0.8, 0.6], dtype=np.float32
    )

    proj_nonsquare = ir.ProjectionSpec()
    proj_nonsquare.name = "ps_nonsq"
    proj_nonsquare.src_subnet = 0
    proj_nonsquare.tgt_subnet = 1
    proj_nonsquare.weights = np.array([0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    proj_nonsquare.indices = np.array([0, 1, 2, 0], dtype=np.int32)
    proj_nonsquare.indptr = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    proj_nonsquare.idelays = np.array([0, 1, 0, 1], dtype=np.int32)
    proj_nonsquare.channels = [ir.ChannelSpec([0, 1], 0, 1.0, 0)]
    proj_nonsquare.coupling_kind = ir.CouplingKind.PreSigmoidalClassicDynamic
    proj_nonsquare.coupling_params = np.array(
        [0.5, 1.0, 1.5, 1.0, 0.5, 0.0], dtype=np.float32
    )
    proj_nonsquare.scale = 1.0

    nonsq_net = ir.NetworkSpec()
    nonsq_net.subnets = [sn_src, sn_tgt]
    nonsq_net.projections = [proj_nonsquare]
    nonsq_net.coupling_schedule = ir.CouplingStageMode.OncePerStep
    nonsq_net.profile = ir.ScientificProfile.ClassicCompat
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(nonsq_net)


# ---------------------------------------------------------------------------
# Gate 2: Nonlinear surface prototypes (LarterBreakspear & Kuramoto)
# ---------------------------------------------------------------------------


def test_surface_larter_breakspear_nonlinear_local_coupling():
    n_steps = 40
    sim_len = n_steps * SURF_DT

    # Determine horizon from a configured 5-ROI connectivity.
    conn_probe = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, SURF_DT)
    conn_probe.set_idelays(SURF_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    # Unequal vertex initial conditions across time, across vertices within
    # each ROI, and non-zero on unmapped subcortical ROIs (indices 6, 7).
    rng = np.random.RandomState(2026)
    base_v = np.array([-0.42, 0.31, -0.18, 0.44, 0.09, -0.35, 0.22, -0.27])
    base_w = np.array([0.12, 0.45, 0.28, 0.09, 0.51, 0.19, 0.33, 0.41])
    base_z = np.array([-0.15, 0.18, -0.04, 0.24, -0.21, 0.11, 0.08, -0.13])
    ic = np.zeros((horizon, 3, 8, 1), dtype=np.float64)
    for t in range(horizon):
        drift = 0.04 * (t - horizon // 2)
        ic[t, 0, :, 0] = base_v + drift + rng.uniform(-0.03, 0.03, size=8)
        ic[t, 1, :, 0] = base_w + 0.5 * drift + rng.uniform(-0.02, 0.02, size=8)
        ic[t, 2, :, 0] = base_z - 0.3 * drift + rng.uniform(-0.02, 0.02, size=8)

    def _build_lb_surface(lc_strength):
        conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, SURF_DT)
        cortex = _make_synthetic_cortex(conn, coupling_strength=lc_strength)
        model = models.LarterBreakspear(
            C=np.array([0.25]),
            aee=np.array([0.5]),
            variables_of_interest=("V", "W", "Z"),
        )
        sim = ClassicSimulator(
            connectivity=conn,
            surface=cortex,
            model=model,
            coupling=coupling.Linear(a=np.array([0.35]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=SURF_DT),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=SURF_PERIOD)],
            simulation_length=sim_len,
        ).configure()
        return sim

    sim_ref = _build_lb_surface(lc_strength=1.2)
    sim_ir = _build_lb_surface(lc_strength=1.2)
    sim_nolc = _build_lb_surface(lc_strength=0.0)

    # Verify Cortex unmapped-ROI padding and cvar-only ROI-pooled history ring.
    assert sim_ir.number_of_nodes == 8
    assert sim_ir.surface.number_of_vertices == 6
    np.testing.assert_array_equal(sim_ir.surface.region_mapping, SURF_FULL_RM)
    assert sim_ir.surface.local_connectivity.matrix.shape == (8, 8)
    assert sim_ir.history.buffer.shape == (horizon, 1, 5, 1)

    net_spec, _, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    compiled_net = ir.compile_network(net_spec)
    assert compiled_net.ir_version == 1
    assert compiled_net.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled_net.subnets[0].hist_n_nodes == 5
    assert compiled_net.subnets[0].has_local_coupling is True

    ref_out = sim_ref.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)
    nolc_out = run_classic_slice(sim_nolc, n_steps=n_steps)

    for mi, ((t_ref, y_ref), (t_ir, y_ir)) in enumerate(zip(ref_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_ref)
        assert y_ir.shape == y_ref.shape
        np.testing.assert_allclose(
            y_ir,
            y_ref,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"LarterBreakspear surface monitor {mi} mismatch",
        )

    assert sim_ir.current_step == sim_ref.current_step
    np.testing.assert_allclose(
        sim_ir.current_state, sim_ref.current_state, rtol=2e-4, atol=2e-4
    )
    np.testing.assert_allclose(
        sim_ir.history.buffer, sim_ref.history.buffer, rtol=2e-4, atol=2e-4
    )

    # Disabling local coupling must produce a clearly distinct trajectory.
    diff_lc = np.max(np.abs(ir_out[0][1] - nolc_out[0][1]))
    assert diff_lc > 1e-3, f"Expected active LarterBreakspear local coupling, got diff={diff_lc}"


def test_surface_kuramoto_nonlinear_local_coupling():
    n_steps = 40
    sim_len = n_steps * SURF_DT

    conn_probe = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, SURF_DT)
    conn_probe.set_idelays(SURF_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    # Non-uniform phases across vertices within each ROI + unmapped subcortical ROIs.
    base_theta = np.array([0.25, 1.85, 0.70, 2.90, 1.35, 4.10, 2.20, 5.05])
    ic = np.zeros((horizon, 1, 8, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_theta + 0.12 * t

    def _build_kuramoto_surface(lc_strength):
        conn = _make_connectivity(SURF_WEIGHTS_5, SURF_DELAY_STEPS_5, SURF_DT)
        cortex = _make_synthetic_cortex(conn, coupling_strength=lc_strength)
        model = models.Kuramoto(
            omega=np.array([0.35, 0.75, 1.15, 0.55, 0.95], dtype=np.float64)
        )
        sim = ClassicSimulator(
            connectivity=conn,
            surface=cortex,
            model=model,
            coupling=coupling.Kuramoto(a=np.array([0.85])),
            integrator=integrators.HeunDeterministic(dt=SURF_DT),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=SURF_PERIOD)],
            simulation_length=sim_len,
        ).configure()
        return sim

    sim_ref = _build_kuramoto_surface(lc_strength=0.9)
    sim_ir = _build_kuramoto_surface(lc_strength=0.9)
    sim_nolc = _build_kuramoto_surface(lc_strength=0.0)

    net_spec, _, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    compiled_net = ir.compile_network(net_spec)
    assert compiled_net.ir_version == 1
    assert compiled_net.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled_net.subnets[0].hist_n_nodes == 5
    assert compiled_net.subnets[0].has_local_coupling is True

    ref_out = sim_ref.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)
    nolc_out = run_classic_slice(sim_nolc, n_steps=n_steps)

    for mi, ((t_ref, y_ref), (t_ir, y_ir)) in enumerate(zip(ref_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_ref)
        assert y_ir.shape == y_ref.shape
        np.testing.assert_allclose(
            y_ir,
            y_ref,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"Kuramoto surface monitor {mi} mismatch",
        )

    assert sim_ir.current_step == sim_ref.current_step
    np.testing.assert_allclose(
        sim_ir.current_state, sim_ref.current_state, rtol=2e-4, atol=2e-4
    )
    np.testing.assert_allclose(
        sim_ir.history.buffer, sim_ref.history.buffer, rtol=2e-4, atol=2e-4
    )

    # Disabling local coupling must produce a clearly distinct trajectory.
    diff_lc = np.max(np.abs(ir_out[0][1] - nolc_out[0][1]))
    assert diff_lc > 1e-2, f"Expected active Kuramoto local coupling, got diff={diff_lc}"


# ---------------------------------------------------------------------------
# Gate 3: Two-output PreSigmoidalClassicDynamic vs PreSigmoidalHybridDynamic
# ---------------------------------------------------------------------------

PS_DT = 0.01
PS_PERIOD = 0.05  # istep = 5
# Asymmetric 4-node graph with missing self-edges at nodes 0 and 2.
PS_WEIGHTS_4 = np.array(
    [
        [0.0, 0.55, 0.25, 0.40],
        [0.45, 0.35, 0.15, 0.30],
        [0.35, 0.20, 0.0, 0.50],
        [0.25, 0.40, 0.30, 0.20],
    ],
    dtype=np.float64,
)
PS_DELAY_STEPS_4 = np.array(
    [
        [0.0, 1.0, 3.0, 2.0],
        [2.0, 1.0, 0.0, 3.0],
        [1.0, 2.0, 0.0, 2.0],
        [3.0, 0.0, 1.0, 2.0],
    ],
    dtype=np.float64,
)


def _make_mpr_ps_ic(horizon):
    base_r = np.array([0.18, 0.32, 0.44, 0.26], dtype=np.float64)
    base_v = np.array([-0.95, -0.55, -0.35, -0.75], dtype=np.float64)
    ic = np.zeros((horizon, 2, 4, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_r + 0.02 * t
        ic[t, 1, :, 0] = base_v + 0.05 * t
    return ic


@pytest.mark.parametrize("global_t", [False, True], ids=["localT", "globalT"])
def test_presigmoidal_classic_dynamic_vs_hybrid_dynamic(global_t):
    n_steps = 40
    sim_len = n_steps * PS_DT

    conn_probe = _make_connectivity(PS_WEIGHTS_4, PS_DELAY_STEPS_4, PS_DT)
    conn_probe.set_idelays(PS_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 4

    ic = _make_mpr_ps_ic(horizon)

    def _build_ps_sim(cr=0.8, cv=0.6):
        conn = _make_connectivity(PS_WEIGHTS_4, PS_DELAY_STEPS_4, PS_DT)
        model = models.MontbrioPazoRoxin(
            cr=np.array([cr]),
            cv=np.array([cv]),
            variables_of_interest=("r", "V"),
        )
        cfun = coupling.PreSigmoidal(
            H=np.array([0.5]),
            Q=np.array([1.0]),
            G=np.array([1.2]),
            P=np.array([1.0]),
            theta=np.array([0.5]),
            dynamic=True,
            globalT=global_t,
        )
        sim = ClassicSimulator(
            connectivity=conn,
            model=model,
            coupling=cfun,
            integrator=integrators.HeunDeterministic(dt=PS_DT),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=PS_PERIOD)],
            simulation_length=sim_len,
        ).configure()
        return sim

    sim_ref = _build_ps_sim(cr=0.8, cv=0.6)
    sim_ir = _build_ps_sim(cr=0.8, cv=0.6)
    sim_no_c1 = _build_ps_sim(cr=0.8, cv=0.0)

    net_spec, mon_specs, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    assert (
        net_spec.projections[0].coupling_kind
        == ir.CouplingKind.PreSigmoidalClassicDynamic
    )
    assert len(net_spec.projections[0].coupling_params) == 6
    assert float(net_spec.projections[0].coupling_params[5]) == (
        1.0 if global_t else 0.0
    )

    ref_out = sim_ref.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)
    no_c1_out = run_classic_slice(sim_no_c1, n_steps=n_steps)

    for mi, ((t_ref, y_ref), (t_ir, y_ir)) in enumerate(zip(ref_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_ref)
        assert y_ir.shape == y_ref.shape
        np.testing.assert_allclose(
            y_ir,
            y_ref,
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"PreSigmoidalClassicDynamic (globalT={global_t}) monitor {mi} mismatch",
        )

    np.testing.assert_allclose(
        sim_ir.current_state, sim_ref.current_state, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_ir.history.buffer, sim_ref.history.buffer, rtol=5e-4, atol=5e-4
    )

    # Confirm c_1 (via cv=0.6) materially affects the trajectory.
    diff_c1 = np.max(np.abs(ir_out[0][1] - no_c1_out[0][1]))
    assert diff_c1 > 1e-3, (
        f"Expected c_1 to actively affect MPR trajectory (globalT={global_t}), "
        f"got diff={diff_c1}"
    )

    # Run PreSigmoidalHybridDynamic on the exact same missing-self-edge graph
    # and initial conditions, proving the two operators are genuinely distinct.
    sim_hyb_seed = _build_ps_sim(cr=0.8, cv=0.6)
    hyb_spec, hyb_mon_specs, _ = lower_classic_simulator(sim_hyb_seed, n_steps=n_steps)
    hyb_projs = list(hyb_spec.projections)
    hyb_projs[0].coupling_kind = ir.CouplingKind.PreSigmoidalHybridDynamic
    hyb_spec.projections = hyb_projs
    hyb_net = ir.compile_network(hyb_spec)
    hyb_plan = ir.plan_monitors(hyb_net, hyb_mon_specs)
    hyb_runner = ir.IrRunner(hyb_net, hyb_plan)
    hyb_runner.set_initial_history(
        0,
        np.ascontiguousarray(sim_hyb_seed.history.buffer, dtype=np.float32),
        np.ascontiguousarray(sim_hyb_seed.current_state, dtype=np.float32),
        int(sim_hyb_seed.current_step),
        stim_step_init=0,
        hist_is_cvars_only=True,
        classic_circular=True,
    )
    hyb_out = hyb_runner.run(n_steps)

    diff_hyb = np.max(np.abs(ir_out[0][1] - hyb_out[0][1]))
    assert diff_hyb > 1e-3, (
        f"Expected PreSigmoidalHybridDynamic to differ from "
        f"PreSigmoidalClassicDynamic (globalT={global_t}), got diff={diff_hyb}"
    )


def test_presigmoidal_static_hybrid_parity():
    import scipy.sparse as sp
    from tvb.simulator.hybrid.network import NetworkSet
    from tvb.simulator.hybrid.subnetwork import Subnetwork
    from tvb.simulator.hybrid.intra_projection import IntraProjection
    from tvb.simulator.hybrid.coupling import PreSigmoidal as HybridPreSigmoidal
    from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
        lower_hybrid_network,
        run_hybrid_slice,
    )

    n_steps = 30
    x0 = np.array(
        [[[0.18], [0.32], [0.44], [0.26]], [[-0.95], [-0.55], [-0.35], [-0.75]]],
        dtype=np.float64,
    )
    speed = 1.0
    lengths = PS_DELAY_STEPS_4 * speed * PS_DT

    def _build_ns():
        model = models.MontbrioPazoRoxin(
            cr=np.array([0.7]),
            cv=np.array([0.4]),
            variables_of_interest=("r", "V"),
        )
        cfun = HybridPreSigmoidal(
            H=np.array([0.5]),
            Q=np.array([1.0]),
            G=np.array([1.2]),
            P=np.array([1.0]),
            theta=np.array([0.3]),
            dynamic=False,
        )
        proj = IntraProjection(
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(PS_WEIGHTS_4),
            lengths=sp.csr_matrix(lengths),
            cv=speed,
            dt=PS_DT,
            cfun=cfun,
        )
        sn = Subnetwork(
            name="mpr",
            model=model,
            nnodes=4,
            node_indices=np.arange(4, dtype=np.int64),
            scheme=integrators.HeunDeterministic(dt=PS_DT),
            projections=[proj],
        )
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    ns_ref = _build_ns()
    ns_ir = _build_ns()

    net_spec, _ = lower_hybrid_network(ns_ir, monitors=[monitors.Raw()])
    assert net_spec.projections[0].coupling_kind == ir.CouplingKind.PreSigmoidal

    from tvb.simulator.hybrid.simulator import Simulator as HybridSimulator
    sim_ref = HybridSimulator(
        nets=ns_ref,
        monitors=[monitors.Raw()],
        simulation_length=n_steps * PS_DT,
    )
    sim_ref.configure()
    ref_out = sim_ref.run(initial_conditions=[x0.copy()])
    ir_out = run_hybrid_slice(
        ns_ir, nstep=n_steps, initial_states=[x0.copy()], monitors=[monitors.Raw()]
    )

    t_ref, y_ref = ref_out[0]
    t_ir, y_ir = ir_out[0]
    np.testing.assert_allclose(t_ir, t_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_ir, y_ref, rtol=5e-4, atol=5e-4)


# ---------------------------------------------------------------------------
# Gate 4: tvb_framework SimulationHistory H5 write -> reload -> continue
# ---------------------------------------------------------------------------


def test_simulation_history_h5_write_reload_continue_round_trip(tmp_path):
    dt = 0.0625
    period = 8 * dt  # 0.5 ms => istep = 8
    n_part1 = 13  # mid-window (13 % 8 == 5)
    n_part2 = 19
    n_total = n_part1 + n_part2  # 32 steps = 4 full TemporalAverage windows
    total_len = n_total * dt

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

    def _build_sim(ic_arr):
        conn = _make_connectivity(weights, delay_steps, dt)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.45])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=total_len,
        ).configure()

    # Unsplit references: classic Python oracle and unsplit IR run.
    sim_py_ref = _build_sim(ic_main)
    py_ref_out = sim_py_ref.run(n_steps=n_total)

    sim_ir_unsplit = _build_sim(ic_main)
    ir_unsplit_out = run_classic_slice(sim_ir_unsplit, n_steps=n_total)

    # Part 1 via run_classic_slice.
    sim_a = _build_sim(ic_main)
    part1_out = run_classic_slice(sim_a, n_steps=n_part1)
    assert sim_a.current_step == (horizon - 1) + n_part1
    assert len(part1_out[0][0]) == n_part1

    # Write authoritative attributes to on-disk HDF5 using the exact
    # tvb_framework SimulationHistory / SimulationHistoryH5 schema.
    h5_path = tmp_path / "sim_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        monitor_names = []
        for idx, mon in enumerate(sim_a.monitors):
            h5f.create_dataset(
                f"monitor_stock_{idx + 1}",
                data=np.asarray(mon._stock),
            )
            monitor_names.append(type(mon).__name__)
        h5f.attrs["monitor_names"] = json.dumps(monitor_names)

    # Construct a brand-new Simulator with decoy state (zero shared memory),
    # reload strictly from the HDF5 file on disk, and run Part 2.
    sim_b = _build_sim(ic_decoy)
    with h5py.File(h5_path, "r") as h5f:
        loaded_history = np.asarray(h5f["history"][()])
        loaded_state = np.asarray(h5f["current_state"][()])
        loaded_step = int(h5f.attrs["current_step"])
        loaded_names = json.loads(h5f.attrs["monitor_names"])
        assert loaded_names == [type(m).__name__ for m in sim_b.monitors]

        sim_b.history.initialize(loaded_history)
        sim_b.current_step = loaded_step
        sim_b.current_state = loaded_state.copy()
        for idx, mon in enumerate(sim_b.monitors):
            mon._stock = np.asarray(h5f[f"monitor_stock_{idx + 1}"][()]).copy()

    part2_out = run_classic_slice(sim_b, n_steps=n_part2)
    assert sim_b.current_step == sim_ir_unsplit.current_step

    combined_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_out)
    ]

    # Exact match against unsplit run_classic_slice.
    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(ir_unsplit_out, combined_out)):
        np.testing.assert_array_equal(
            t_c, t_u, err_msg=f"H5 round-trip monitor {mi} time mismatch vs unsplit IR"
        )
        np.testing.assert_array_equal(
            y_c, y_u, err_msg=f"H5 round-trip monitor {mi} data mismatch vs unsplit IR"
        )
    np.testing.assert_array_equal(sim_b.current_state, sim_ir_unsplit.current_state)
    np.testing.assert_array_equal(sim_b.history.buffer, sim_ir_unsplit.history.buffer)
    np.testing.assert_array_equal(
        sim_b.monitors[1]._stock, sim_ir_unsplit.monitors[1]._stock
    )

    # Float32-tight match against unsplit classic Python oracle.
    for mi, ((t_py, y_py), (t_c, y_c)) in enumerate(zip(py_ref_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_py)
        np.testing.assert_allclose(
            y_c,
            y_py,
            rtol=3e-5,
            atol=3e-6,
            err_msg=f"H5 round-trip monitor {mi} mismatch vs classic Python oracle",
        )

    # If tvb_framework's SimulationHistory & SimulationHistoryH5 are importable,
    # also test the framework classes directly end-to-end.
    try:
        from tvb.core.entities.file.simulator.simulation_history_h5 import (
            SimulationHistory,
            SimulationHistoryH5,
        )
    except ImportError:
        return

    fw_h5_path = str(tmp_path / "sim_history_framework.h5")
    sim_hist_out = SimulationHistory()
    sim_hist_out.populate_from(sim_a)
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.store(sim_hist_out)

    sim_hist_in = SimulationHistory()
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.load_into(sim_hist_in)

    sim_c = _build_sim(ic_decoy)
    sim_hist_in.fill_into(sim_c)
    part2_fw_out = run_classic_slice(sim_c, n_steps=n_part2)

    combined_fw_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_fw_out)
    ]
    for mi, ((t_u, y_u), (t_f, y_f)) in enumerate(
        zip(ir_unsplit_out, combined_fw_out)
    ):
        np.testing.assert_array_equal(t_f, t_u)
        np.testing.assert_array_equal(y_f, y_u)
    np.testing.assert_array_equal(sim_c.current_state, sim_ir_unsplit.current_state)
    np.testing.assert_array_equal(sim_c.history.buffer, sim_ir_unsplit.history.buffer)
    np.testing.assert_array_equal(
        sim_c.monitors[1]._stock, sim_ir_unsplit.monitors[1]._stock
    )
