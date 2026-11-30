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

"""Milestone M1 vertical-slice verification for ``cpp_hybrid`` v2 typed IR.

Covers all M1 exit gates:
1. ModelRegistry metadata, copy-on-compile immutability, bad CSR validation,
   and PerStage + multi-rate / RK4 rejection.
2. Classic delayed Linear with non-constant ramp prehistory across all IC lengths
   (none, one, short, exact_horizon, longer_than_horizon) and delays 0, 1, max.
3. Delayed JansenRit (SigmoidalJansenRit, cvar=[1, 2] -> [0]) through both
   classic and hybrid IR adapters against the classic Python oracle.
4. 2:1 multi-rate fast<->slow Linear network parity against CppHybridBackend.
5. Classic split/resume mid-window and mid-PulseTrain stimulus using the
   authoritative-attribute adapter rule (same simulator + fresh H5-style reload).
6. PerStage Heun subnet-order invariance on mutual zero-delay edges.
7. IrCheckpoint canonical byte round-trip and atomic rejection on corruption /
   hash mismatch.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.hybrid import NetworkSet, Subnetwork
from tvb.simulator.hybrid import coupling as hybrid_coupling
from tvb.simulator.hybrid.inter_projection import InterProjection
from tvb.simulator.hybrid.intra_projection import IntraProjection
from tvb.simulator.hybrid.projection_utils import create_intra_projection
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip("_cpp_hybrid.ir submodule not available in this build", allow_module_level=True)

ir = _cpp_hybrid.ir

from tvb.simulator.backend.cpp_hybrid.backend import CppHybridBackend
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    lower_classic_simulator,
    lower_hybrid_network,
    run_classic_slice,
    run_hybrid_slice,
)


DT = 0.0625
PERIOD = 0.5
ASYM_WEIGHTS = np.array(
    [
        [0.125, 0.75, 0.25],
        [0.5, 0.0625, 0.375],
        [0.875, 0.25, 0.1875],
    ],
    dtype=np.float64,
)
DELAY_STEPS = np.array(
    [
        [0.2, 1.2, 3.8],
        [2.8, 0.2, 8.2],
        [5.2, 6.8, 0.2],
    ],
    dtype=np.float64,
)
EXPECTED_IDELAYS = np.array(
    [
        [0, 1, 4],
        [3, 0, 8],
        [5, 7, 0],
    ],
    dtype=np.int32,
)


def _make_connectivity(delay_steps=DELAY_STEPS, weights=ASYM_WEIGHTS, speed=1.0, dt=DT):
    conn = Connectivity(
        weights=weights.copy(),
        tract_lengths=np.asarray(delay_steps, dtype=np.float64) * float(speed) * float(dt),
        speed=np.array([float(speed)]),
        centres=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        region_labels=np.array(["r0", "r1", "r2"]),
    )
    conn.configure()
    return conn


def _make_simple_linear_spec(
    *,
    gamma=-0.5,
    params=None,
    dt=0.0625,
    n_nodes=3,
    weights=None,
    indices=None,
    indptr=None,
    idelays=None,
    coupling_params=None,
    integrator=None,
    coupling_schedule=None,
):
    sn = ir.SubnetSpec()
    sn.name = "lin"
    sn.model_name = "Linear"
    sn.n_nodes = n_nodes
    sn.n_modes = 1
    sn.dt = dt
    sn.integrator = ir.IntegratorKind.Heun if integrator is None else integrator
    sn.params = np.full(n_nodes, gamma, dtype=np.float32) if params is None else params

    proj = ir.ProjectionSpec()
    proj.name = "intra"
    proj.src_subnet = 0
    proj.tgt_subnet = 0
    proj.weights = (
        np.array([0.2, 0.4, 0.3], dtype=np.float32)
        if weights is None
        else weights
    )
    proj.indices = (
        np.array([1, 2, 0], dtype=np.int32)
        if indices is None
        else indices
    )
    proj.indptr = (
        np.array([0, 1, 2, 3], dtype=np.int32)
        if indptr is None
        else indptr
    )
    proj.idelays = (
        np.array([0, 1, 3], dtype=np.int32)
        if idelays is None
        else idelays
    )
    proj.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj.coupling_kind = ir.CouplingKind.Linear
    proj.coupling_params = (
        np.array([0.25, 0.01], dtype=np.float32)
        if coupling_params is None
        else coupling_params
    )
    proj.scale = 1.0

    net_spec = ir.NetworkSpec()
    net_spec.subnets = [sn]
    net_spec.projections = [proj]
    net_spec.coupling_schedule = (
        ir.CouplingStageMode.OncePerStep
        if coupling_schedule is None
        else coupling_schedule
    )
    net_spec.profile = ir.ScientificProfile.UnifiedV2
    return net_spec


# ---------------------------------------------------------------------------
# Gate 1: ModelRegistry, copy-on-compile immutability, CSR & PerStage guards
# ---------------------------------------------------------------------------


def test_ir_model_registry_and_compile_validation():
    models_list = ir.list_models()
    names = {m.name for m in models_list}
    assert len(models_list) >= 13
    assert "Linear" in names
    assert "JansenRit" in names

    lin = ir.find_model_by_name("Linear")
    assert lin is not None
    assert lin.name == "Linear"
    assert lin.n_svar == 1
    assert lin.n_cvar == 1
    assert lin.n_parm == 1
    assert list(lin.parm_names) == ["gamma"]
    assert lin.is_handwritten is False
    assert ir.find_model_by_id(lin.id).name == "Linear"

    jr = ir.find_model_by_name("JansenRit")
    assert jr is not None
    assert jr.name == "JansenRit"
    assert jr.n_svar == 6
    assert jr.n_cvar == 2
    assert jr.n_parm == 13
    assert jr.is_handwritten is False
    assert ir.find_model_by_id(jr.id).name == "JansenRit"

    z1 = ir.find_model_by_name("ZerlautAdaptationFirstOrder")
    assert z1 is not None
    assert z1.is_handwritten is True
    assert len([m for m in models_list if m.is_handwritten]) == 3

    assert ir.find_model_by_name("DoesNotExistModel") is None

    # Copy-on-compile immutability: mutating source NumPy arrays after
    # compile_network must NOT alter CompiledNetwork or trajectories.
    params_arr = np.array([-0.5, -0.4, -0.3], dtype=np.float32)
    weights_arr = np.array([0.25, 0.5, 0.75], dtype=np.float32)
    indices_arr = np.array([1, 2, 0], dtype=np.int32)
    indptr_arr = np.array([0, 1, 2, 3], dtype=np.int32)
    idelays_arr = np.array([0, 1, 2], dtype=np.int32)
    cparams_arr = np.array([0.3, 0.02], dtype=np.float32)

    spec = _make_simple_linear_spec(
        params=params_arr,
        weights=weights_arr,
        indices=indices_arr,
        indptr=indptr_arr,
        idelays=idelays_arr,
        coupling_params=cparams_arr,
    )

    net = ir.compile_network(spec)
    hash_before = net.network_hash

    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.Raw
    ms.scope = ir.MonitorScope.Global
    ms.sample_mode = ir.SampleMode.Point
    ms.mode_reduction = ir.ModeReduction.Preserve
    plan = ir.plan_monitors(net, [ms])

    x0 = np.array([[[0.2], [-0.4], [0.8]]], dtype=np.float32)
    r1 = ir.IrRunner(net, plan)
    r1.set_initial_state(0, x0)
    t1, y1 = r1.run(20)[0]

    # Mutate every source NumPy array in place.
    params_arr[:] = -5.0
    weights_arr[:] = 10.0
    cparams_arr[:] = 9.0
    idelays_arr[:] = 5
    x0_mut = x0.copy()
    x0[:] = 99.0

    assert net.network_hash == hash_before
    r2 = ir.IrRunner(net, plan)
    r2.set_initial_state(0, x0_mut)
    t2, y2 = r2.run(20)[0]
    np.testing.assert_array_equal(t2, t1)
    np.testing.assert_array_equal(y2, y1)

    # Re-compiling with the mutated arrays proves they actually change dynamics.
    spec_mut = _make_simple_linear_spec(
        params=params_arr,
        weights=weights_arr,
        indices=indices_arr,
        indptr=indptr_arr,
        idelays=idelays_arr,
        coupling_params=cparams_arr,
    )
    net_mut = ir.compile_network(spec_mut)
    assert net_mut.network_hash != hash_before

    # Bad CSR rejection tests.
    bad_indptr_len = _make_simple_linear_spec(indptr=np.array([0, 1, 3], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_indptr_len)

    bad_indptr_start = _make_simple_linear_spec(indptr=np.array([1, 1, 2, 3], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_indptr_start)

    bad_indptr_mono = _make_simple_linear_spec(indptr=np.array([0, 2, 1, 3], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_indptr_mono)

    bad_weights_len = _make_simple_linear_spec(weights=np.array([0.1, 0.2], dtype=np.float32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_weights_len)

    bad_col_oob = _make_simple_linear_spec(indices=np.array([1, 3, 0], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_col_oob)

    bad_neg_delay = _make_simple_linear_spec(idelays=np.array([0, -1, 2], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_neg_delay)

    # PerStage + multi-rate rejection.
    sn_fast = ir.SubnetSpec()
    sn_fast.name = "fast"
    sn_fast.model_name = "Linear"
    sn_fast.n_nodes = 2
    sn_fast.n_modes = 1
    sn_fast.dt = 0.05
    sn_fast.integrator = ir.IntegratorKind.Heun
    sn_fast.params = np.array([-0.5], dtype=np.float32)

    sn_slow = ir.SubnetSpec()
    sn_slow.name = "slow"
    sn_slow.model_name = "Linear"
    sn_slow.n_nodes = 2
    sn_slow.n_modes = 1
    sn_slow.dt = 0.10
    sn_slow.integrator = ir.IntegratorKind.Heun
    sn_slow.params = np.array([-0.5], dtype=np.float32)

    mr_per_stage = ir.NetworkSpec()
    mr_per_stage.subnets = [sn_fast, sn_slow]
    mr_per_stage.projections = []
    mr_per_stage.coupling_schedule = ir.CouplingStageMode.PerStage
    mr_per_stage.profile = ir.ScientificProfile.UnifiedV2
    with pytest.raises(ValueError, match="PerStage|multi-rate"):
        ir.compile_network(mr_per_stage)

    # PerStage + RK4 rejection.
    rk4_per_stage = _make_simple_linear_spec(
        integrator=ir.IntegratorKind.RK4,
        coupling_schedule=ir.CouplingStageMode.PerStage,
    )
    with pytest.raises(ValueError, match="PerStage|RK4"):
        ir.compile_network(rk4_per_stage)


# ---------------------------------------------------------------------------
# Gate 2: Classic delayed Linear with ramp prehistory across all IC lengths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ic_case",
    ["none", "one", "short", "exact_horizon", "longer_than_horizon"],
)
def test_classic_linear_delayed_ramp_prehistory_all_lengths(ic_case):
    horizon = int(EXPECTED_IDELAYS.max()) + 1
    assert horizon == 9

    def _make_ic(case: str):
        if case == "none":
            return None
        lengths = {
            "one": 1,
            "short": 4,
            "exact_horizon": horizon,
            "longer_than_horizon": horizon + 5,
        }
        t_len = lengths[case]
        t_axis = np.arange(t_len, dtype=np.float64)[:, None, None, None]
        node_bias = np.array([0.15, -0.35, 0.65], dtype=np.float64)[None, None, :, None]
        node_slope = np.array([0.12, -0.09, 0.21], dtype=np.float64)[None, None, :, None]
        return node_bias + node_slope * t_axis

    def _build_sim():
        conn = _make_connectivity(delay_steps=DELAY_STEPS, weights=ASYM_WEIGHTS, speed=1.0, dt=DT)
        ic = _make_ic(ic_case)
        np.random.seed(20261129)
        sim = ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.25]), b=np.array([0.015625])),
            integrator=integrators.HeunDeterministic(dt=DT),
            initial_conditions=None if ic is None else ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=PERIOD)],
        ).configure()
        return sim

    sim_py = _build_sim()
    sim_ir = _build_sim()

    # Verify delays include 0, 1, and max = 8 and initial conditions match identically.
    np.testing.assert_array_equal(sim_py.connectivity.idelays, EXPECTED_IDELAYS)
    assert 0 in sim_py.connectivity.idelays
    assert 1 in sim_py.connectivity.idelays
    assert sim_py.connectivity.idelays.max() == 8
    assert sim_py.current_step == sim_ir.current_step
    np.testing.assert_array_equal(sim_py.current_state, sim_ir.current_state)
    np.testing.assert_array_equal(sim_py.history.buffer, sim_ir.history.buffer)

    duration = 4.0  # 64 steps
    py_out = sim_py.run(simulation_length=duration)
    ir_out = run_classic_slice(sim_ir, simulation_length=duration)

    assert len(ir_out) == len(py_out) == 2
    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape
        assert np.all(np.isfinite(y_ir))
        # First emitted sample (most sensitive to ramp prehistory & phase).
        np.testing.assert_allclose(
            y_ir[0], y_py[0], rtol=2e-5, atol=2e-6,
            err_msg=f"ic_case={ic_case} monitor={mi} first sample mismatch",
        )
        # Full trajectory.
        np.testing.assert_allclose(
            y_ir, y_py, rtol=3e-5, atol=3e-6,
            err_msg=f"ic_case={ic_case} monitor={mi} trajectory mismatch",
        )

    # Authoritative post-run attributes on sim_ir must match sim_py.
    assert sim_ir.current_step == sim_py.current_step
    np.testing.assert_allclose(sim_ir.current_state, sim_py.current_state, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(sim_ir.history.buffer, sim_py.history.buffer, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(
        sim_ir.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=3e-5, atol=3e-6
    )


# ---------------------------------------------------------------------------
# Gate 3: Delayed JansenRit through BOTH classic and hybrid IR slices
# ---------------------------------------------------------------------------


def test_classic_and_hybrid_delayed_jansen_rit_slice():
    speed = 2.0
    duration = 16.0
    nstep = int(round(duration / DT))
    selected_voi = np.array([2, 0])
    horizon = int(EXPECTED_IDELAYS.max()) + 1
    offset = (horizon - 1) * DT

    initial_state = np.array(
        [
            [0.1, 0.15, 0.2],
            [2.0, 4.0, 6.0],
            [0.4, 1.2, 2.4],
            [0.01, -0.02, 0.03],
            [0.1, 0.2, -0.1],
            [-0.1, 0.05, 0.15],
        ],
        dtype=np.float64,
    )[:, :, np.newaxis]
    history = np.repeat(initial_state[np.newaxis], horizon, axis=0)
    cfun_params = dict(
        a=np.array([4.0]),
        cmin=np.array([0.0]),
        cmax=np.array([0.005]),
        midpoint=np.array([6.0]),
        r=np.array([0.56]),
    )

    def _jr_model():
        return models.JansenRit(
            variables_of_interest=("y0", "y1", "y2", "y3", "y4", "y5")
        )

    def _jr_monitors():
        return [
            monitors.Raw(),
            monitors.TemporalAverage(period=PERIOD, variables_of_interest=selected_voi),
        ]

    # Classic Python oracle.
    conn_py = _make_connectivity(delay_steps=DELAY_STEPS, weights=ASYM_WEIGHTS, speed=speed, dt=DT)
    sim_py = ClassicSimulator(
        connectivity=conn_py,
        model=_jr_model(),
        coupling=coupling.SigmoidalJansenRit(**cfun_params),
        integrator=integrators.HeunDeterministic(dt=DT),
        initial_conditions=history.copy(),
        monitors=_jr_monitors(),
    ).configure()
    np.testing.assert_array_equal(conn_py.idelays, EXPECTED_IDELAYS)
    py_out = sim_py.run(simulation_length=duration)

    # Classic IR slice.
    conn_ir = _make_connectivity(delay_steps=DELAY_STEPS, weights=ASYM_WEIGHTS, speed=speed, dt=DT)
    sim_ir = ClassicSimulator(
        connectivity=conn_ir,
        model=_jr_model(),
        coupling=coupling.SigmoidalJansenRit(**cfun_params),
        integrator=integrators.HeunDeterministic(dt=DT),
        initial_conditions=history.copy(),
        monitors=_jr_monitors(),
    ).configure()
    classic_ir_out = run_classic_slice(sim_ir, simulation_length=duration)

    assert len(classic_ir_out) == len(py_out) == 2
    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, classic_ir_out)):
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape
        np.testing.assert_allclose(
            y_ir, y_py, rtol=3e-5, atol=3e-6,
            err_msg=f"classic IR JR monitor {mi} mismatch",
        )

    # Hybrid IR slice (same model, SigmoidalJansenRit cvar=[1, 2] -> [0]).
    subnet = Subnetwork(
        name="jr_all",
        model=_jr_model(),
        scheme=integrators.HeunDeterministic(dt=DT),
        nnodes=3,
        node_indices=np.arange(3),
    )
    proj = create_intra_projection(
        subnet=subnet,
        source_cvar=np.asarray(subnet.model.cvar),
        target_cvar=np.array([0]),
        weights=sp.csr_matrix(ASYM_WEIGHTS.copy()),
        lengths=sp.csr_matrix(conn_py.tract_lengths.copy()),
        cv=speed,
        dt=DT,
        scale=1.0,
        coupling=hybrid_coupling.SigmoidalJansenRit(use_classic=np.array([1]), **cfun_params),
    )
    subnet.projections = [proj]
    subnet.configure()
    ns = NetworkSet(subnets=[subnet])
    ns.configure()

    hybrid_ir_out = run_hybrid_slice(
        ns,
        nstep=nstep,
        initial_states=[initial_state.copy()],
        monitors=_jr_monitors(),
        profile=ir.ScientificProfile.HybridLegacy,
    )

    assert len(hybrid_ir_out) == len(py_out) == 2
    for mi, ((t_py, y_py), (t_hyb, y_hyb)) in enumerate(zip(py_out, hybrid_ir_out)):
        np.testing.assert_array_equal(t_hyb, t_py - offset)
        assert y_hyb.shape == y_py.shape
        np.testing.assert_allclose(
            y_hyb, y_py, rtol=3e-5, atol=3e-6,
            err_msg=f"hybrid IR JR monitor {mi} mismatch",
        )


# ---------------------------------------------------------------------------
# Gate 4: 2:1 multi-rate fast<->slow Linear network parity
# ---------------------------------------------------------------------------


def test_multirate_fast_to_slow_and_slow_to_fast_ir():
    dt_fast = 0.05
    dt_slow = 0.10
    nstep = 100

    m_fast = models.Linear(gamma=np.array([-0.4]))
    m_fast.configure()
    sn_fast = Subnetwork(
        name="fast",
        model=m_fast,
        scheme=integrators.HeunDeterministic(dt=dt_fast),
        nnodes=3,
        node_indices=np.array([0, 1, 2], dtype=np.int64),
    )

    m_slow = models.Linear(gamma=np.array([-0.3]))
    m_slow.configure()
    sn_slow = Subnetwork(
        name="slow",
        model=m_slow,
        scheme=integrators.HeunDeterministic(dt=dt_slow),
        nnodes=2,
        node_indices=np.array([3, 4], dtype=np.int64),
    )

    # Intra projections with nonzero delays.
    w_ff = np.array(
        [[0.0, 0.2, 0.1], [0.15, 0.0, 0.25], [0.3, 0.05, 0.0]], dtype=np.float32
    )
    l_ff = np.array(
        [[0.0, 1.0, 2.0], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0]], dtype=np.float32
    ) * dt_fast
    sn_fast.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_ff),
            lengths=sp.csr_matrix(l_ff),
            cfun=hybrid_coupling.Linear(a=0.4, b=0.0),
            scale=1.0,
            cv=1.0,
            dt=dt_fast,
        )
    ]
    sn_fast.configure()

    w_ss = np.array([[0.0, 0.3], [0.2, 0.0]], dtype=np.float32)
    l_ss = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float32) * dt_slow
    sn_slow.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_ss),
            lengths=sp.csr_matrix(l_ss),
            cfun=hybrid_coupling.Linear(a=0.35, b=0.0),
            scale=1.0,
            cv=1.0,
            dt=dt_slow,
        )
    ]
    sn_slow.configure()

    # Asymmetric bidirectional inter-projections (fast -> slow and slow -> fast).
    w_f2s = np.array([[0.4, 0.15, 0.25], [0.1, 0.5, 0.2]], dtype=np.float32)
    l_f2s = np.array([[0.0, 1.0, 2.0], [2.0, 0.0, 1.0]], dtype=np.float32) * dt_fast
    p_f2s = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_f2s),
        lengths=sp.csr_matrix(l_f2s),
        cfun=hybrid_coupling.Linear(a=0.5, b=0.01),
        scale=1.0,
        cv=1.0,
        dt=dt_fast,
    )

    w_s2f = np.array([[0.3, 0.2], [0.1, 0.45], [0.25, 0.35]], dtype=np.float32)
    l_s2f = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 2.0]], dtype=np.float32) * dt_slow
    p_s2f = InterProjection(
        source=sn_slow,
        target=sn_fast,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_s2f),
        lengths=sp.csr_matrix(l_s2f),
        cfun=hybrid_coupling.Linear(a=0.45, b=-0.02),
        scale=1.0,
        cv=1.0,
        dt=dt_slow,
    )

    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[p_f2s, p_s2f])
    ns.configure()

    x0_fast = np.array([[[0.5], [-0.3], [0.9]]], dtype=np.float32)
    x0_slow = np.array([[[-0.7], [0.4]]], dtype=np.float32)
    x0s = [x0_fast.copy(), x0_slow.copy()]

    # Reference: existing CppHybridBackend.
    cpp_out = CppHybridBackend().compile(ns).run(
        nstep, chunk_size=1, initial_states=x0s, monitors=[monitors.Raw()]
    )
    assert len(cpp_out) == 1
    assert len(cpp_out[0]) == 2
    (t_cpp_fast, d_cpp_fast), (t_cpp_slow, d_cpp_slow) = cpp_out[0]

    # Global Raw via IR adapter (master clock, gathered across node_indices).
    # UnifiedV2 (default) uses exact double dt0; HybridLegacy quantizes via float64(float32(dt0)) (Rule 10).
    ir_global = run_hybrid_slice(
        ns, nstep=nstep, initial_states=x0s, monitors=[monitors.Raw()]
    )
    assert len(ir_global) == 1
    t_ir_g, d_ir_g = ir_global[0]
    assert d_ir_g.shape == (nstep, 1, 5, 1)
    np.testing.assert_allclose(t_ir_g, np.arange(1, nstep + 1) * dt_fast, rtol=0, atol=1e-12)
    ir_global_leg = run_hybrid_slice(
        ns, nstep=nstep, initial_states=x0s, monitors=[monitors.Raw()],
        profile=ir.ScientificProfile.HybridLegacy,
    )
    np.testing.assert_allclose(
        ir_global_leg[0][0], np.arange(1, nstep + 1) * float(np.float32(dt_fast)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(d_ir_g[:, :, :3, :], d_cpp_fast, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(d_ir_g[:, :, 3:, :], d_cpp_slow, rtol=1e-5, atol=1e-6)

    # Slow subnet holds on off-ticks in global Raw.
    for tt in range(2, nstep, 2):
        np.testing.assert_array_equal(d_ir_g[tt, :, 3:, :], d_ir_g[tt - 1, :, 3:, :])

    # Local Raw via IR adapter (monitors=None => per-subnet cadence).
    ir_local = run_hybrid_slice(ns, nstep=nstep, initial_states=x0s, monitors=None)
    assert len(ir_local) == 2
    (t_loc_f, d_loc_f), (t_loc_s, d_loc_s) = ir_local
    assert d_loc_f.shape == (nstep, 1, 3, 1)
    assert d_loc_s.shape == (nstep // 2, 1, 2, 1)
    np.testing.assert_allclose(t_loc_f, np.arange(1, nstep + 1) * dt_fast, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t_loc_s, np.arange(1, nstep // 2 + 1) * dt_slow, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d_loc_f, d_cpp_fast, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(d_loc_s, d_cpp_slow[1::2], rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Gate 5: Classic split/resume mid-window & mid-PulseTrain stimulus
# ---------------------------------------------------------------------------


def test_classic_split_resume_mid_window_and_mid_stimulus():
    n_total = 48  # 3.0 ms = 6 full TemporalAverage windows (istep=8)
    n_part1 = 13  # 0.8125 ms: mid-window (13 % 8 == 5) AND mid-pulse (0.5 < 0.8125 < 1.5)
    n_part2 = n_total - n_part1
    total_len = n_total * DT

    ic_single = np.array([[[[0.2], [-0.3], [0.5]]]], dtype=np.float64)

    def _build_stim_sim(seed=777, with_stim=True):
        conn = _make_connectivity(delay_steps=DELAY_STEPS, weights=ASYM_WEIGHTS, speed=1.0, dt=DT)
        stim = None
        if with_stim:
            pulse = equations.PulseTrain(
                parameters={"onset": 0.5, "tau": 1.0, "T": 4.0, "amp": 2.0}
            )
            stim = patterns.StimuliRegion(
                temporal=pulse,
                connectivity=conn,
                weight=np.array([1.0, -0.5, 0.25]),
            )
        np.random.seed(seed)
        sim = ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=DT),
            initial_conditions=ic_single.copy(),
            stimulus=stim,
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=PERIOD)],
            simulation_length=total_len,
        ).configure()
        return sim

    # Uninterrupted classic Python reference.
    sim_ref = _build_stim_sim(seed=777, with_stim=True)
    assert sim_ref.current_step == 0
    ref_out = sim_ref.run(simulation_length=total_len)

    # Confirm stimulus actually alters dynamics noticeably.
    sim_nostim = _build_stim_sim(seed=777, with_stim=False)
    nostim_out = sim_nostim.run(simulation_length=total_len)
    assert np.max(np.abs(ref_out[0][1] - nostim_out[0][1])) > 0.5

    # Path A: split run calling run_classic_slice twice on the SAME sim.
    sim_a = _build_stim_sim(seed=777, with_stim=True)
    out_a1 = run_classic_slice(sim_a, n_steps=n_part1, continuous_stimulus=True)
    assert sim_a.current_step == n_part1
    assert len(out_a1[0][0]) == n_part1
    assert len(out_a1[1][0]) == 1  # window 1 closed at step 8; steps 9..13 in _stock

    out_a2 = run_classic_slice(sim_a, n_steps=n_part2, continuous_stimulus=True)
    assert sim_a.current_step == n_total

    a_combined = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(out_a1, out_a2)
    ]

    for mi, ((t_ref, y_ref), (t_a, y_a)) in enumerate(zip(ref_out, a_combined)):
        np.testing.assert_array_equal(t_a, t_ref)
        assert y_a.shape == y_ref.shape
        np.testing.assert_allclose(
            y_a, y_ref, rtol=3e-5, atol=3e-6,
            err_msg=f"Path A split/resume monitor {mi} mismatch",
        )
    np.testing.assert_allclose(sim_a.current_state, sim_ref.current_state, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(sim_a.history.buffer, sim_ref.history.buffer, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(
        sim_a.monitors[1]._stock, sim_ref.monitors[1]._stock, rtol=3e-5, atol=3e-6
    )

    # Path B: H5-style fresh sim2 populated ONLY from authoritative attributes after Part 1.
    sim_b = _build_stim_sim(seed=777, with_stim=True)
    out_b1 = run_classic_slice(sim_b, n_steps=n_part1, continuous_stimulus=True)

    sim2 = _build_stim_sim(seed=9999, with_stim=True)  # intentionally different initial state
    sim2.current_step = sim_b.current_step
    sim2.current_state = sim_b.current_state.copy()
    sim2.history.buffer[:] = sim_b.history.buffer.copy()
    sim2.monitors[1]._stock[:] = sim_b.monitors[1]._stock.copy()

    out_b2 = run_classic_slice(sim2, n_steps=n_part2, continuous_stimulus=True)
    assert sim2.current_step == n_total

    b_combined = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(out_b1, out_b2)
    ]
    for mi, ((t_a, y_a), (t_b, y_b)) in enumerate(zip(a_combined, b_combined)):
        np.testing.assert_array_equal(t_b, t_a)
        np.testing.assert_array_equal(y_b, y_a)
    np.testing.assert_array_equal(sim2.current_state, sim_a.current_state)
    np.testing.assert_array_equal(sim2.history.buffer, sim_a.history.buffer)
    np.testing.assert_array_equal(sim2.monitors[1]._stock, sim_a.monitors[1]._stock)


# ---------------------------------------------------------------------------
# Gate 6: PerStage Heun subnet-order invariance on mutual zero-delay edges
# ---------------------------------------------------------------------------


def test_ir_per_stage_heun_order_invariance():
    dt = 0.05
    nstep = 60

    def _run_order(order_ab: bool, schedule):
        sn_a = ir.SubnetSpec()
        sn_a.name = "A"
        sn_a.model_name = "Linear"
        sn_a.n_nodes = 2
        sn_a.n_modes = 1
        sn_a.dt = dt
        sn_a.integrator = ir.IntegratorKind.Heun
        sn_a.params = np.array([-0.3, -0.45], dtype=np.float32)

        sn_b = ir.SubnetSpec()
        sn_b.name = "B"
        sn_b.model_name = "Linear"
        sn_b.n_nodes = 1
        sn_b.n_modes = 1
        sn_b.dt = dt
        sn_b.integrator = ir.IntegratorKind.Heun
        sn_b.params = np.array([-0.55], dtype=np.float32)

        idx_a, idx_b = (0, 1) if order_ab else (1, 0)

        # Intra A (zero delay).
        p_aa = ir.ProjectionSpec()
        p_aa.name = "A_intra"
        p_aa.src_subnet = idx_a
        p_aa.tgt_subnet = idx_a
        p_aa.weights = np.array([0.4, 0.25], dtype=np.float32)
        p_aa.indices = np.array([1, 0], dtype=np.int32)
        p_aa.indptr = np.array([0, 1, 2], dtype=np.int32)
        p_aa.idelays = np.array([0, 0], dtype=np.int32)
        p_aa.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        p_aa.coupling_kind = ir.CouplingKind.Linear
        p_aa.coupling_params = np.array([0.5, 0.0], dtype=np.float32)
        p_aa.scale = 1.0

        # Mutual zero-delay A -> B.
        p_ab = ir.ProjectionSpec()
        p_ab.name = "A_to_B"
        p_ab.src_subnet = idx_a
        p_ab.tgt_subnet = idx_b
        p_ab.weights = np.array([0.6, -0.35], dtype=np.float32)
        p_ab.indices = np.array([0, 1], dtype=np.int32)
        p_ab.indptr = np.array([0, 2], dtype=np.int32)
        p_ab.idelays = np.array([0, 0], dtype=np.int32)
        p_ab.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        p_ab.coupling_kind = ir.CouplingKind.Linear
        p_ab.coupling_params = np.array([0.8, 0.02], dtype=np.float32)
        p_ab.scale = 1.0

        # Mutual zero-delay B -> A.
        p_ba = ir.ProjectionSpec()
        p_ba.name = "B_to_A"
        p_ba.src_subnet = idx_b
        p_ba.tgt_subnet = idx_a
        p_ba.weights = np.array([0.75, 0.45], dtype=np.float32)
        p_ba.indices = np.array([0, 0], dtype=np.int32)
        p_ba.indptr = np.array([0, 1, 2], dtype=np.int32)
        p_ba.idelays = np.array([0, 0], dtype=np.int32)
        p_ba.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        p_ba.coupling_kind = ir.CouplingKind.Linear
        p_ba.coupling_params = np.array([0.9, -0.01], dtype=np.float32)
        p_ba.scale = 1.0

        nspec = ir.NetworkSpec()
        nspec.subnets = [sn_a, sn_b] if order_ab else [sn_b, sn_a]
        nspec.projections = [p_aa, p_ab, p_ba] if order_ab else [p_aa, p_ba, p_ab]
        nspec.coupling_schedule = schedule
        nspec.profile = ir.ScientificProfile.UnifiedV2

        net = ir.compile_network(nspec)
        ms_a = ir.MonitorSpec()
        ms_a.kind = ir.MonitorKind.Raw
        ms_a.scope = ir.MonitorScope.Local
        ms_a.subnet_idx = idx_a
        ms_a.sample_mode = ir.SampleMode.Point
        ms_a.mode_reduction = ir.ModeReduction.Preserve

        ms_b = ir.MonitorSpec()
        ms_b.kind = ir.MonitorKind.Raw
        ms_b.scope = ir.MonitorScope.Local
        ms_b.subnet_idx = idx_b
        ms_b.sample_mode = ir.SampleMode.Point
        ms_b.mode_reduction = ir.ModeReduction.Preserve

        plan = ir.plan_monitors(net, [ms_a, ms_b])
        runner = ir.IrRunner(net, plan)

        x0_a = np.array([[[0.7], [-0.4]]], dtype=np.float32)
        x0_b = np.array([[[0.55]]], dtype=np.float32)
        runner.set_initial_state(idx_a, x0_a)
        runner.set_initial_state(idx_b, x0_b)
        return runner.run(nstep)

    out_ab = _run_order(True, ir.CouplingStageMode.PerStage)
    out_ba = _run_order(False, ir.CouplingStageMode.PerStage)

    np.testing.assert_array_equal(out_ab[0][0], out_ba[0][0])
    np.testing.assert_array_equal(out_ab[0][1], out_ba[0][1])
    np.testing.assert_array_equal(out_ab[1][0], out_ba[1][0])
    np.testing.assert_array_equal(out_ab[1][1], out_ba[1][1])

    # Confirm PerStage genuinely differs from OncePerStep on zero-delay edges.
    out_once = _run_order(True, ir.CouplingStageMode.OncePerStep)
    assert np.max(np.abs(out_ab[0][1] - out_once[0][1])) > 1e-3
    assert np.max(np.abs(out_ab[1][1] - out_once[1][1])) > 1e-3


# ---------------------------------------------------------------------------
# Gate 7: IrCheckpoint canonical byte round-trip & atomic rejection
# ---------------------------------------------------------------------------


def test_ir_checkpoint_bytes_and_atomic_rejection():
    spec = _make_simple_linear_spec(
        gamma=-0.45,
        dt=DT,
        weights=np.array([0.3, 0.5, 0.25], dtype=np.float32),
        indices=np.array([1, 2, 0], dtype=np.int32),
        indptr=np.array([0, 1, 2, 3], dtype=np.int32),
        idelays=np.array([0, 2, 5], dtype=np.int32),
        coupling_params=np.array([0.4, 0.02], dtype=np.float32),
    )
    net = ir.compile_network(spec)

    m_raw = ir.MonitorSpec()
    m_raw.kind = ir.MonitorKind.Raw
    m_raw.scope = ir.MonitorScope.Global
    m_raw.sample_mode = ir.SampleMode.Point
    m_raw.mode_reduction = ir.ModeReduction.Preserve

    m_win = ir.MonitorSpec()
    m_win.kind = ir.MonitorKind.TemporalAverage
    m_win.scope = ir.MonitorScope.Global
    m_win.period = PERIOD  # istep = 8
    m_win.sample_mode = ir.SampleMode.WindowAverage
    m_win.mode_reduction = ir.ModeReduction.Preserve

    m_classic = ir.MonitorSpec()
    m_classic.kind = ir.MonitorKind.TemporalAverage
    m_classic.scope = ir.MonitorScope.Global
    m_classic.period = PERIOD
    m_classic.sample_mode = ir.SampleMode.ClassicZeroInitWindow
    m_classic.mode_reduction = ir.ModeReduction.Preserve

    plan = ir.plan_monitors(net, [m_raw, m_win, m_classic])
    x0 = np.array([[[0.3], [-0.6], [0.9]]], dtype=np.float32)

    # Uninterrupted 40-step run.
    r_ref = ir.IrRunner(net, plan)
    r_ref.set_initial_state(0, x0)
    ref_out = r_ref.run(40)
    ref_state = r_ref.state(0).copy()

    # Split at step 17 (mid-window: 17 % 8 == 1) via serialized checkpoint bytes.
    r1 = ir.IrRunner(net, plan)
    r1.set_initial_state(0, x0)
    part1 = r1.run(17)

    ckpt = r1.snapshot()
    raw_bytes = ckpt.to_bytes()
    assert isinstance(raw_bytes, (bytes, bytearray))
    assert len(raw_bytes) > 32

    ckpt_restored = ir.IrCheckpoint.from_bytes(raw_bytes)
    r2 = ir.IrRunner(net, plan)
    r2.restore(ckpt_restored)
    assert r2.t_abs == 17
    part2 = r2.run(23)

    assert r2.t_abs == 40
    np.testing.assert_array_equal(r2.state(0), ref_state)
    for mi, ((t_ref, y_ref), o1, o2) in enumerate(zip(ref_out, part1, part2)):
        t_split = np.concatenate([o1[0], o2[0]])
        y_split = np.concatenate([o1[1], o2[1]], axis=0)
        np.testing.assert_array_equal(t_split, t_ref)
        np.testing.assert_array_equal(y_split, y_ref)

    # Corrupted / truncated / trailing byte payloads must raise ValueError.
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"")
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"BAD!" + raw_bytes[4:])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(raw_bytes[:-5])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(raw_bytes + b"\x00")

    # Atomic rejection on network_hash mismatch: runner state stays untouched.
    spec_diff = _make_simple_linear_spec(
        gamma=-0.85,  # different model parameter => different network_hash
        dt=DT,
        weights=np.array([0.3, 0.5, 0.25], dtype=np.float32),
        indices=np.array([1, 2, 0], dtype=np.int32),
        indptr=np.array([0, 1, 2, 3], dtype=np.int32),
        idelays=np.array([0, 2, 5], dtype=np.int32),
        coupling_params=np.array([0.4, 0.02], dtype=np.float32),
    )
    net_diff = ir.compile_network(spec_diff)
    assert net_diff.network_hash != net.network_hash
    plan_diff_net = ir.plan_monitors(net_diff, [m_raw, m_win, m_classic])

    r_other = ir.IrRunner(net_diff, plan_diff_net)
    x_sentinel = np.array([[[1.5], [2.5], [3.5]]], dtype=np.float32)
    r_other.set_initial_state(0, x_sentinel)
    r_other.advance(3)
    t_before = r_other.t_abs
    s_before = r_other.state(0).copy()

    with pytest.raises(ValueError, match="network_hash"):
        r_other.restore(ckpt_restored)
    assert r_other.t_abs == t_before
    np.testing.assert_array_equal(r_other.state(0), s_before)

    # Atomic rejection on plan_hash mismatch: runner state stays untouched.
    m_win_other = ir.MonitorSpec()
    m_win_other.kind = ir.MonitorKind.TemporalAverage
    m_win_other.scope = ir.MonitorScope.Global
    m_win_other.period = 0.25  # different period => different plan_hash
    m_win_other.sample_mode = ir.SampleMode.WindowAverage
    m_win_other.mode_reduction = ir.ModeReduction.Preserve
    plan_diff = ir.plan_monitors(net, [m_raw, m_win_other, m_classic])
    assert plan_diff.plan_hash != plan.plan_hash

    r_plan_other = ir.IrRunner(net, plan_diff)
    r_plan_other.set_initial_state(0, x_sentinel)
    r_plan_other.advance(5)
    t_before_p = r_plan_other.t_abs
    s_before_p = r_plan_other.state(0).copy()

    with pytest.raises(ValueError, match="plan_hash"):
        r_plan_other.restore(ckpt_restored)
    assert r_plan_other.t_abs == t_before_p
    np.testing.assert_array_equal(r_plan_other.state(0), s_before_p)
