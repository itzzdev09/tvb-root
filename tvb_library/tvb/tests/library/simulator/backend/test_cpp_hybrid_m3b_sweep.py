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

"""Milestone M3b SIMD parameter-sweep verification & benchmark suite for ``cpp_hybrid`` v2.

Covers all M3b exit gates:
1. Override classification (``LanePatchable``, ``DerivedRecompute``, ``Structural``)
   and immediate ``ValueError`` rejection for structural parameters.
2. Swept rows match independent serial ``IrRunner`` runs across ``W in {1, 4, 8, 16}``
   with padded final lane-groups (``N = 11``) on a multi-rate 2-subnet delayed network
   overriding subnet param, coupling param (``Linear.a``), coupling scale, and stimulus scale.
3. Derived-recompute overrides for ``ReducedSetFitzHughNagumo`` (``mu``),
   ``ReducedSetHindmarshRose`` (``r``), and ``EpileptorCodim3`` (``mu1_start``)
   matching independent configured serial runs.
4. Stochastic ``Philox4x32`` invariance across ``W``, ``n_threads``, ``shared_noise``,
   and multi-rate ``t1 / K_j`` stream indexing.
5. Request-driven allocation (``retain_traces=False``), parallel Tier-1 + Tier-2
   features matching reference ``features.py``, and per-series nonfinite isolation
   in ``features.py``.
6. Between-group ``SweepCheckpoint`` split/resume bitwise equivalence and atomic
   rejection on truncated / corrupted / mismatched checkpoints.
7. ``W=1`` vs SIMD multi-threaded sweep smoke and output-memory reduction check.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.hybrid import NetworkSet, Subnetwork
from tvb.simulator.hybrid import coupling as hybrid_coupling
from tvb.simulator.hybrid.inter_projection import InterProjection
from tvb.simulator.hybrid.intra_projection import IntraProjection
from tvb.simulator.hybrid.stimulus import Stim

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip(
        "_cpp_hybrid.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp_hybrid.ir

if not hasattr(ir, "SweepRunner") or not hasattr(ir, "classify_sweep_param"):
    pytest.skip(
        "_cpp_hybrid.ir M3b SweepRunner bindings not available in this build",
        allow_module_level=True,
    )

from tvb.simulator.backend.cpp_hybrid import features as feat
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    classify_sweep_override,
    lower_hybrid_network,
    lower_sweep_overrides,
    run_hybrid_slice,
    run_ir_sweep,
)


# ---------------------------------------------------------------------------
# Deterministic network builders
# ---------------------------------------------------------------------------

def _make_multirate_network(
    *,
    fast_a: float = 0.5,
    inter_a: float = 0.25,
    inter_scale: float = 1.0,
    stim_scale: float = 1.0,
    with_stim: bool = True,
    stochastic: bool = False,
    nsig: float = 0.03,
    seed: int = 42,
    dt_fast: float = 0.05,
    dt_slow: float = 0.10,
    nstep: int = 80,
) -> tuple[NetworkSet, list]:
    """Build a 2-subnet multi-rate delayed hybrid network (K_fast=1, K_slow=2)."""
    m_fast = models.Generic2dOscillator(
        a=np.array([fast_a]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        I=np.array([0.0]),
    )
    m_fast.configure()

    m_slow = models.Generic2dOscillator(
        a=np.array([0.35]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        I=np.array([0.0]),
    )
    m_slow.configure()

    if stochastic:
        nz_fast = noise.Additive(nsig=np.array([nsig]), noise_seed=seed)
        nz_slow = noise.Additive(nsig=np.array([nsig]), noise_seed=seed + 100)
        sch_fast = integrators.HeunStochastic(dt=dt_fast, noise=nz_fast)
        sch_slow = integrators.HeunStochastic(dt=dt_slow, noise=nz_slow)
    else:
        sch_fast = integrators.HeunDeterministic(dt=dt_fast)
        sch_slow = integrators.HeunDeterministic(dt=dt_slow)

    sn_fast = Subnetwork(name="fast", model=m_fast, scheme=sch_fast, nnodes=3)
    sn_slow = Subnetwork(name="slow", model=m_slow, scheme=sch_slow, nnodes=2)

    w_fast_intra = np.array(
        [
            [0.0, 0.35, 0.15],
            [0.25, 0.0, 0.40],
            [0.30, 0.20, 0.0],
        ],
        dtype=np.float32,
    )
    l_fast_intra = np.array(
        [
            [0.0, 1.0, 2.0],
            [2.0, 0.0, 1.0],
            [1.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    ) * float(dt_fast)
    sn_fast.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_fast_intra),
            lengths=sp.csr_matrix(l_fast_intra),
            cfun=hybrid_coupling.Linear(a=np.array([0.12]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt_fast,
        )
    ]

    w_slow_intra = np.array([[0.0, 0.3], [0.45, 0.0]], dtype=np.float32)
    l_slow_intra = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32) * float(dt_slow)
    sn_slow.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_slow_intra),
            lengths=sp.csr_matrix(l_slow_intra),
            cfun=hybrid_coupling.Linear(a=np.array([0.10]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt_slow,
        )
    ]

    if with_stim:
        temporal = equations.Sinusoid(parameters={"amp": 0.45, "frequency": 0.08})
        pat = patterns.StimuliRegion.from_weights(
            weight=np.array([0.5, 0.25, 0.75], dtype=np.float64),
            temporal=temporal,
        )
        stim = Stim(
            target=sn_fast,
            stimulus=pat,
            target_cvar=np.array([0], dtype=np.int_),
            projection_scale=float(stim_scale),
        )
        sn_fast.stimuli = [stim]

    sim_len = float(nstep) * float(dt_fast)
    sn_fast.configure(simulation_length=sim_len if with_stim else None)
    sn_slow.configure()

    w_fs = np.array([[0.5, 0.2, 0.3], [0.1, 0.6, 0.25]], dtype=np.float32)
    l_fs = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 2.0]], dtype=np.float32) * float(dt_fast)
    p_fs = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_fs),
        lengths=sp.csr_matrix(l_fs),
        cfun=hybrid_coupling.Linear(a=np.array([inter_a]), b=np.array([0.0])),
        scale=float(inter_scale),
        cv=1.0,
        dt=dt_fast,
    )

    w_sf = np.array([[0.3, 0.2], [0.15, 0.4], [0.25, 0.35]], dtype=np.float32)
    l_sf = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32) * float(dt_slow)
    p_sf = InterProjection(
        source=sn_slow,
        target=sn_fast,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_sf),
        lengths=sp.csr_matrix(l_sf),
        cfun=hybrid_coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
        scale=0.8,
        cv=1.0,
        dt=dt_slow,
    )

    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[p_fs, p_sf])
    ns.configure()

    x0_fast = np.array(
        [[[0.2], [-0.3], [0.4]], [[-0.1], [0.25], [-0.15]]],
        dtype=np.float32,
    )
    x0_slow = np.array(
        [[[-0.2], [0.35]], [[0.15], [-0.2]]],
        dtype=np.float32,
    )
    return ns, [x0_fast, x0_slow]


def _make_single_subnet_net(model, *, dt: float = 0.05, nnodes: int = 2, name: str = "net"):
    """Build a single-subnet delayed network for model-specific override tests."""
    model.configure()
    sn = Subnetwork(
        name=name,
        model=model,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=nnodes,
    )
    w = np.full((nnodes, nnodes), 0.15, dtype=np.float32)
    np.fill_diagonal(w, 0.0)
    if nnodes >= 2:
        w[0, 1] = 0.25
        w[1, 0] = 0.10
    lengths = (w != 0).astype(np.float32) * float(dt)
    sn.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w),
            lengths=sp.csr_matrix(lengths),
            cfun=hybrid_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            scale=1.0,
            cv=1.0,
            dt=dt,
        )
    ]
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()
    return ns


# ---------------------------------------------------------------------------
# Gate 1: Override Classification & Structural Rejection
# ---------------------------------------------------------------------------


class TestGate1OverrideClassification:
    def test_classify_sweep_param_models(self):
        # ReducedSetFitzHughNagumo
        for p in ("tau", "b", "K11", "K12", "K21"):
            assert ir.classify_sweep_param("ReducedSetFitzHughNagumo", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu", "sigma", "a"):
            assert ir.classify_sweep_param("ReducedSetFitzHughNagumo", p) == ir.SweepParamClass.DerivedRecompute
        for p in ("number_of_modes", "nu", "nv"):
            assert ir.classify_sweep_param("ReducedSetFitzHughNagumo", p) == ir.SweepParamClass.Structural

        # ReducedSetHindmarshRose
        for p in ("K11", "K12", "K21"):
            assert ir.classify_sweep_param("ReducedSetHindmarshRose", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu", "sigma", "a", "b", "c", "d", "r", "s", "xo"):
            assert ir.classify_sweep_param("ReducedSetHindmarshRose", p) == ir.SweepParamClass.DerivedRecompute
        for p in ("number_of_modes", "nu", "nv"):
            assert ir.classify_sweep_param("ReducedSetHindmarshRose", p) == ir.SweepParamClass.Structural

        # EpileptorCodim3
        for p in ("b", "R", "c", "dstar", "Ks"):
            assert ir.classify_sweep_param("EpileptorCodim3", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu1_start", "mu2_start", "nu_start", "mu1_stop", "mu2_stop", "nu_stop"):
            assert ir.classify_sweep_param("EpileptorCodim3", p) == ir.SweepParamClass.DerivedRecompute

        # EpileptorCodim3SlowMod
        for p in ("b", "R", "c", "cA", "cB", "dstar", "Ks"):
            assert ir.classify_sweep_param("EpileptorCodim3SlowMod", p) == ir.SweepParamClass.LanePatchable
        for p in ("mu1_Ain", "mu2_Ain", "nu_Ain", "mu1_Bin", "mu2_Bin", "nu_Bin",
                  "mu1_Aend", "mu2_Aend", "nu_Aend", "mu1_Bend", "mu2_Bend", "nu_Bend"):
            assert ir.classify_sweep_param("EpileptorCodim3SlowMod", p) == ir.SweepParamClass.DerivedRecompute

        # Hopfield
        assert ir.classify_sweep_param("Hopfield", "taux") == ir.SweepParamClass.LanePatchable
        assert ir.classify_sweep_param("Hopfield", "dynamic") == ir.SweepParamClass.Structural

        # Linear
        assert ir.classify_sweep_param("Linear", "gamma") == ir.SweepParamClass.LanePatchable

        # Adapter wrapper accepts instance, class, or string
        m_lin = models.Linear()
        assert classify_sweep_override(m_lin, "gamma") == ir.SweepParamClass.LanePatchable
        assert classify_sweep_override(models.Hopfield, "dynamic") == ir.SweepParamClass.Structural
        assert classify_sweep_override("ReducedSetFitzHughNagumo", "mu") == ir.SweepParamClass.DerivedRecompute

    def test_structural_override_rejected_before_execution(self):
        # 1. Hopfield.dynamic
        ns_hop = _make_single_subnet_net(models.Hopfield(), name="hop")
        net_spec, _ = lower_hybrid_network(ns_hop)
        compiled_net = ir.compile_network(net_spec)
        with pytest.raises(ValueError, match="Hopfield.*dynamic|Structural"):
            lower_sweep_overrides(
                ns_hop, net_spec, compiled_net, {"hop.dynamic": np.array([0.0, 1.0])}
            )
        with pytest.raises(ValueError, match="Hopfield.*dynamic|Structural"):
            run_ir_sweep(ns_hop, 10, {"hop.dynamic": np.array([0.0, 1.0])}, width=4)

        # 2. ReducedSetFitzHughNagumo.number_of_modes
        ns_fhn = _make_single_subnet_net(models.ReducedSetFitzHughNagumo(), name="fhn")
        net_spec_fhn, _ = lower_hybrid_network(ns_fhn)
        compiled_fhn = ir.compile_network(net_spec_fhn)
        with pytest.raises(ValueError, match="ReducedSetFitzHughNagumo.*number_of_modes|Structural"):
            lower_sweep_overrides(
                ns_fhn,
                net_spec_fhn,
                compiled_fhn,
                {"fhn.number_of_modes": np.array([3.0, 5.0])},
            )


# ---------------------------------------------------------------------------
# Gate 2: Swept Rows Match Independent Serial Runs across W in {1, 4, 8, 16}
# ---------------------------------------------------------------------------


class TestGate2SweepVsSerialParity:
    @pytest.mark.parametrize("width", [1, 4, 8, 16])
    def test_multirate_delayed_all_override_targets_padded_group(self, width):
        n_sweep = 11  # Non-multiple of 4, 8, 16 -> exercises padded final group.
        nstep = 60

        fast_a_vals = np.linspace(0.25, 0.85, n_sweep, dtype=np.float32)
        inter_a_vals = np.linspace(0.10, 0.50, n_sweep, dtype=np.float32)
        inter_scale_vals = np.linspace(0.60, 1.40, n_sweep, dtype=np.float32)
        stim_scale_vals = np.linspace(0.20, 1.80, n_sweep, dtype=np.float32)

        ns_base, init_states = _make_multirate_network(nstep=nstep)
        param_grid = {
            "fast.a": fast_a_vals,
            "fast_to_slow.a": inter_a_vals,
            "fast_to_slow.scale": inter_scale_vals,
            "fast.stim.0.scale": stim_scale_vals,
        }

        res = run_ir_sweep(
            ns_base,
            nstep,
            param_grid,
            initial_states=init_states,
            width=width,
            n_threads=2,
            retain_traces=True,
        )

        assert res.n_sweep == n_sweep
        assert res.n_completed == n_sweep
        assert res.width == width
        assert len(res.monitor_outputs) == 2

        for r in range(n_sweep):
            ns_r, init_r = _make_multirate_network(
                fast_a=float(fast_a_vals[r]),
                inter_a=float(inter_a_vals[r]),
                inter_scale=float(inter_scale_vals[r]),
                stim_scale=float(stim_scale_vals[r]),
                nstep=nstep,
            )
            serial_out = run_hybrid_slice(ns_r, nstep, initial_states=init_r)
            for mi in range(2):
                t_sw, d_sw = res.monitor_outputs[mi]
                t_ser, d_ser = serial_out[mi]
                np.testing.assert_allclose(t_sw, t_ser, rtol=1e-12, atol=1e-12)
                assert d_sw.shape[0] == n_sweep
                assert d_sw[r].shape == d_ser.shape
                np.testing.assert_allclose(
                    d_sw[r], d_ser, rtol=1e-5, atol=1e-5,
                    err_msg=f"Mismatch at width={width}, row={r}, monitor={mi}",
                )

        # Ensure swept rows actually diverged (overrides took effect).
        _, d_fast = res.monitor_outputs[0]
        _, d_slow = res.monitor_outputs[1]
        assert not np.allclose(d_fast[0], d_fast[-1], rtol=1e-3, atol=1e-3)
        assert not np.allclose(d_slow[0], d_slow[-1], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Gate 3: Derived-Recompute Overrides
# ---------------------------------------------------------------------------


class TestGate3DerivedRecomputeOverrides:
    def test_reduced_set_fhn_mu_sweep_matches_serial(self):
        mu_vals = np.array([0.8, 1.1, 1.4, 1.7, 2.0], dtype=np.float32)
        nstep = 40
        dt = 0.05

        rng = np.random.default_rng(101)
        x0 = (rng.standard_normal((4, 2, 3)) * 0.3).astype(np.float32)

        ns_base = _make_single_subnet_net(
            models.ReducedSetFitzHughNagumo(mu=np.array([float(mu_vals[0])])),
            dt=dt,
            nnodes=2,
            name="fhn",
        )
        res = run_ir_sweep(
            ns_base,
            nstep,
            {"fhn.mu": mu_vals},
            initial_states=[x0],
            width=4,
            n_threads=2,
            retain_traces=True,
        )
        assert res.n_sweep == len(mu_vals)
        t_sw, d_sw = res.monitor_outputs[0]
        assert d_sw.shape[0] == len(mu_vals)
        assert np.isfinite(d_sw).all()
        assert not np.allclose(d_sw[0], d_sw[-1], rtol=1e-3, atol=1e-3)

        for r, mu_v in enumerate(mu_vals):
            ns_r = _make_single_subnet_net(
                models.ReducedSetFitzHughNagumo(mu=np.array([float(mu_v)])),
                dt=dt,
                nnodes=2,
                name="fhn",
            )
            t_ser, d_ser = run_hybrid_slice(ns_r, nstep, initial_states=[x0])[0]
            np.testing.assert_allclose(t_sw, t_ser, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                d_sw[r], d_ser, rtol=1e-5, atol=1e-5,
                err_msg=f"ReducedSetFitzHughNagumo mu={mu_v} row={r}",
            )

    def test_reduced_set_hr_r_sweep_updates_both_param_and_derived(self):
        r_vals = np.array([0.004, 0.006, 0.008, 0.010], dtype=np.float32)
        nstep = 30
        dt = 0.05

        rng = np.random.default_rng(202)
        x0 = (rng.standard_normal((6, 2, 3)) * 0.25).astype(np.float32)

        ns_base = _make_single_subnet_net(
            models.ReducedSetHindmarshRose(r=np.array([float(r_vals[0])])),
            dt=dt,
            nnodes=2,
            name="hr",
        )
        res = run_ir_sweep(
            ns_base,
            nstep,
            {"hr.r": r_vals},
            initial_states=[x0],
            width=4,
            n_threads=2,
            retain_traces=True,
        )
        _, d_sw = res.monitor_outputs[0]
        assert np.isfinite(d_sw).all()
        assert not np.allclose(d_sw[0], d_sw[-1], rtol=1e-4, atol=1e-4)

        for r_i, rv in enumerate(r_vals):
            ns_r = _make_single_subnet_net(
                models.ReducedSetHindmarshRose(r=np.array([float(rv)])),
                dt=dt,
                nnodes=2,
                name="hr",
            )
            _, d_ser = run_hybrid_slice(ns_r, nstep, initial_states=[x0])[0]
            np.testing.assert_allclose(
                d_sw[r_i], d_ser, rtol=1e-5, atol=1e-5,
                err_msg=f"ReducedSetHindmarshRose r={rv} row={r_i}",
            )

    def test_epileptor_codim3_mu1_start_sweep_matches_serial(self):
        mu1_vals = np.array([-0.02, -0.04, -0.06, -0.08], dtype=np.float32)
        nstep = 40
        dt = 0.05

        x0 = np.array(
            [[[0.45], [0.55]], [[0.02], [-0.03]], [[0.05], [0.08]]],
            dtype=np.float32,
        )

        ns_base = _make_single_subnet_net(
            models.EpileptorCodim3(mu1_start=np.array([float(mu1_vals[0])])),
            dt=dt,
            nnodes=2,
            name="epi3",
        )
        res = run_ir_sweep(
            ns_base,
            nstep,
            {"epi3.mu1_start": mu1_vals},
            initial_states=[x0],
            width=4,
            n_threads=2,
            retain_traces=True,
        )
        t_sw, d_sw = res.monitor_outputs[0]
        assert d_sw.shape[0] == len(mu1_vals)
        assert np.isfinite(d_sw).all()
        assert not np.allclose(d_sw[0], d_sw[-1], rtol=1e-4, atol=1e-4)

        for r, mv in enumerate(mu1_vals):
            ns_r = _make_single_subnet_net(
                models.EpileptorCodim3(mu1_start=np.array([float(mv)])),
                dt=dt,
                nnodes=2,
                name="epi3",
            )
            t_ser, d_ser = run_hybrid_slice(ns_r, nstep, initial_states=[x0])[0]
            np.testing.assert_allclose(t_sw, t_ser, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                d_sw[r], d_ser, rtol=1e-5, atol=1e-5,
                err_msg=f"EpileptorCodim3 mu1_start={mv} row={r}",
            )


# ---------------------------------------------------------------------------
# Gate 4: Stochastic Philox4x32 Invariance across W, n_threads, shared_noise, t1/K_j
# ---------------------------------------------------------------------------


class TestGate4StochasticPhiloxInvariance:
    def test_shared_vs_independent_and_width_thread_bitwise_invariance(self):
        n_sweep = 9
        nstep = 40
        ns, init_states = _make_multirate_network(
            with_stim=False,
            stochastic=True,
            nsig=0.05,
            seed=1234,
            nstep=nstep,
        )

        # Identical parameter values across all 9 rows isolate RNG behavior.
        const_grid = {"fast.a": np.full(n_sweep, 0.5, dtype=np.float32)}

        # 1. shared_noise=True -> all rows bitwise identical.
        res_shared_w4 = run_ir_sweep(
            ns, nstep, const_grid,
            initial_states=init_states,
            width=4, n_threads=2,
            shared_noise=True, seed=777, rng_mode="philox",
        )
        for mi in range(2):
            _, d = res_shared_w4.monitor_outputs[mi]
            for r in range(1, n_sweep):
                assert np.array_equal(d[r], d[0]), (
                    f"shared_noise=True row {r} diverged from row 0 on monitor {mi}"
                )

        # 2. shared_noise=False -> distinct independent noise per row.
        res_ind_ref = run_ir_sweep(
            ns, nstep, const_grid,
            initial_states=init_states,
            width=1, n_threads=1,
            shared_noise=False, seed=777, rng_mode="philox",
        )
        for mi in range(2):
            _, d = res_ind_ref.monitor_outputs[mi]
            assert not np.allclose(d[0], d[1], rtol=1e-3, atol=1e-3)
            assert not np.allclose(d[0], d[5], rtol=1e-3, atol=1e-3)

        # 3. Bitwise invariance across W in {1, 4, 8} and n_threads in {1, 2}.
        for shared_flag, ref in ((False, res_ind_ref), (True, res_shared_w4)):
            for w in (1, 4, 8):
                for nt in (1, 2):
                    got = run_ir_sweep(
                        ns, nstep, const_grid,
                        initial_states=init_states,
                        width=w, n_threads=nt,
                        shared_noise=shared_flag, seed=777, rng_mode="philox",
                    )
                    for mi in range(2):
                        assert np.array_equal(
                            got.monitor_outputs[mi][1], ref.monitor_outputs[mi][1]
                        ), f"Bitwise drift for shared={shared_flag}, W={w}, n_threads={nt}, mi={mi}"

    def test_multirate_slow_subnet_philox_uses_local_step_t1_div_K(self):
        """Adding a faster uncoupled subnet must not alter the slow subnet's Philox stream."""
        n_sweep = 5
        nstep_slow_alone = 30
        dt_slow = 0.10
        dt_fast = 0.05  # K_slow = 2, K_fast = 1 -> 60 master steps = 30 slow steps.

        def _make_slow_sn():
            m = models.Generic2dOscillator(a=np.array([0.4]))
            m.configure()
            nz = noise.Additive(nsig=np.array([0.06]), noise_seed=99)
            sn = Subnetwork(
                name="slow",
                model=m,
                scheme=integrators.HeunStochastic(dt=dt_slow, noise=nz),
                nnodes=2,
            )
            sn.configure()
            return sn

        def _make_fast_sn():
            m = models.Generic2dOscillator(a=np.array([0.5]))
            m.configure()
            nz = noise.Additive(nsig=np.array([0.04]), noise_seed=199)
            sn = Subnetwork(
                name="fast",
                model=m,
                scheme=integrators.HeunStochastic(dt=dt_fast, noise=nz),
                nnodes=2,
            )
            sn.configure()
            return sn

        x0_slow = np.array([[[0.1], [-0.2]], [[0.05], [0.15]]], dtype=np.float32)
        x0_fast = np.array([[[-0.1], [0.2]], [[-0.05], [0.1]]], dtype=np.float32)

        ns_alone = NetworkSet(subnets=[_make_slow_sn()], projections=[])
        ns_alone.configure()

        ns_paired = NetworkSet(subnets=[_make_slow_sn(), _make_fast_sn()], projections=[])
        ns_paired.configure()

        grid = {"slow.a": np.linspace(0.2, 0.6, n_sweep, dtype=np.float32)}

        res_alone = run_ir_sweep(
            ns_alone, nstep_slow_alone, grid,
            initial_states=[x0_slow],
            width=4, n_threads=2,
            shared_noise=False, seed=31415, rng_mode="philox",
        )
        res_paired = run_ir_sweep(
            ns_paired, nstep_slow_alone * 2, grid,
            initial_states=[x0_slow, x0_fast],
            width=4, n_threads=2,
            shared_noise=False, seed=31415, rng_mode="philox",
        )

        # In the paired multi-rate run (K_slow=2), local Raw for subnet 0 ticks
        # strictly at slow's own cadence (cadence_K=2 -> 30 emissions, matching alone).
        d_alone = res_alone.monitor_outputs[0][1]
        d_paired_active = res_paired.monitor_outputs[0][1]
        assert d_alone.shape == d_paired_active.shape
        assert np.array_equal(d_alone, d_paired_active)


# ---------------------------------------------------------------------------
# Gate 5: Request-Driven Allocation, Parallel Tier-1 + Tier-2 Features & Nonfinite Isolation
# ---------------------------------------------------------------------------


class TestGate5FeaturesAndNonfiniteIsolation:
    def test_features_only_zero_trace_and_parity_with_reference(self):
        n_sweep = 6
        nstep = 320
        dt = 0.05
        mon_period = 0.20  # istep = 4 -> 80 samples per row
        fs = 1000.0 / mon_period  # Hz (arbitrary consistent fs)
        lo_hz, hi_hz = 200.0, 1500.0

        ns, init_states = _make_multirate_network(
            dt_fast=dt, dt_slow=dt, with_stim=True, nstep=nstep
        )
        grid = {
            "fast.a": np.linspace(0.2, 0.8, n_sweep, dtype=np.float32),
            "fast_to_slow.scale": np.linspace(0.5, 1.5, n_sweep, dtype=np.float32),
        }
        mons = [monitors.TemporalAverage(period=mon_period)]

        tier1_names = [
            "mean", "std", "var", "rms", "skewness", "kurtosis", "zero_crossing",
        ]
        tier2_names = [
            "median", "iqr", "entropy", "spectrum_stats", "spectrum_auc", "psd_raw",
        ]
        all_feat_names = tier1_names + tier2_names
        fparams = ir.FeatureParams(
            fs=fs, bins=20, order=4, has_band=True, lo=lo_hz, hi=hi_hz
        )

        # 1. Retained-trace sweep (ground truth traces).
        res_traces = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=init_states,
            width=4, n_threads=2,
            retain_traces=True,
        )
        _, trace_data = res_traces.monitor_outputs[0]
        assert trace_data.shape[0] == n_sweep
        assert trace_data.shape[1] == nstep // 4

        # 2. Features-only sweep (retain_traces=False -> zero trace allocation!).
        res_feat = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=init_states,
            width=4, n_threads=2,
            retain_traces=False,
            features=all_feat_names,
            feature_params=fparams,
            feature_monitor_idx=0,
        )

        assert res_feat.monitor_outputs[0][1].size == 0
        for name in all_feat_names:
            assert name in res_feat.features, f"Missing feature {name!r}"

        # Compare every feature against reference features.py on retained traces.
        for r in range(n_sweep):
            row_ts = trace_data[r]  # (n_samples, n_voi, n_space, n_modes)
            ref_map = dict(
                feat.compute_features(
                    row_ts, all_feat_names,
                    fs=fs, bins=20, order=4, lo=lo_hz, hi=hi_hz,
                    use_cpp=False,
                )
            )
            for name in all_feat_names:
                got_arr = np.asarray(res_feat.features[name], dtype=np.float64)
                assert got_arr.shape[0] == n_sweep
                got_r = got_arr[r]
                if name == "psd_raw":
                    ref_full = ref_map["psd_raw"]
                    ref_freqs = ref_full[0].reshape(-1, ref_full.shape[-1])[0]
                    ref_psd = ref_full[1:]
                    np.testing.assert_allclose(
                        res_feat.feature_freqs, ref_freqs, rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        got_r.reshape(ref_psd.shape), ref_psd,
                        rtol=1e-6, atol=1e-7, equal_nan=True,
                        err_msg=f"psd_raw mismatch at row {r}",
                    )
                else:
                    ref_r = ref_map[name]
                    np.testing.assert_allclose(
                        got_r.reshape(ref_r.shape), ref_r,
                        rtol=1e-6, atol=1e-7, equal_nan=True,
                        err_msg=f"Feature {name!r} mismatch at row {r}",
                    )

    @pytest.mark.parametrize("use_cpp", [False, True])
    def test_features_py_per_series_nonfinite_isolation(self, use_cpp):
        rng = np.random.default_rng(55)
        ts_clean = rng.standard_normal((200, 3, 2)) * 2.0 + 0.3
        ts_tainted = ts_clean.copy()
        ts_tainted[17, 1, 0] = np.nan
        ts_tainted[83, 2, 1] = np.inf

        all_names = sorted(feat.FEATURES.keys())
        ref_clean = dict(
            feat.compute_features(ts_clean, all_names, fs=50.0, lo=2.0, hi=12.0, use_cpp=False)
        )
        got_tainted = dict(
            feat.compute_features(ts_tainted, all_names, fs=50.0, lo=2.0, hi=12.0, use_cpp=use_cpp)
        )

        bad_mask = np.zeros((3, 2), dtype=bool)
        bad_mask[1, 0] = True
        bad_mask[2, 1] = True
        good_mask = ~bad_mask

        for name in all_names:
            val = got_tainted[name]
            ref = ref_clean[name]
            assert val.shape == ref.shape, f"{name}: shape {val.shape} != {ref.shape}"
            if name in ("moments", "spectrum_stats", "spectrum_moments"):
                assert np.isnan(val[:, bad_mask]).all(), f"{name}: bad series not NaN"
                np.testing.assert_allclose(
                    val[:, good_mask], ref[:, good_mask],
                    rtol=1e-10, atol=1e-11, equal_nan=True,
                    err_msg=f"{name}: finite series corrupted (use_cpp={use_cpp})",
                )
            elif name == "psd_raw":
                # Row 0 is the shared frequency grid header -> must stay finite & exact.
                np.testing.assert_allclose(val[0], ref[0], rtol=1e-12, atol=1e-12)
                psd_val = val[1:]
                psd_ref = ref[1:]
                assert np.isnan(psd_val[bad_mask, :]).all(), "psd_raw: bad series not NaN"
                np.testing.assert_allclose(
                    psd_val[good_mask, :], psd_ref[good_mask, :],
                    rtol=1e-10, atol=1e-11,
                    err_msg=f"psd_raw: finite series corrupted (use_cpp={use_cpp})",
                )
            else:
                assert np.isnan(val[bad_mask]).all(), f"{name}: bad series not NaN"
                np.testing.assert_allclose(
                    val[good_mask], ref[good_mask],
                    rtol=1e-10, atol=1e-11, equal_nan=True,
                    err_msg=f"{name}: finite series corrupted (use_cpp={use_cpp})",
                )

        # Backwards compatibility: 1D single-series and empty time axis.
        s1d = rng.standard_normal(100)
        s1d_nan = s1d.copy()
        s1d_nan[10] = np.nan
        v1d_ok = feat.compute_feature(s1d, "mean", use_cpp=use_cpp)
        v1d_bad = feat.compute_feature(s1d_nan, "mean", use_cpp=use_cpp)
        assert v1d_ok.shape == (1,) and np.isclose(v1d_ok[0], s1d.mean())
        assert v1d_bad.shape == (1,) and np.isnan(v1d_bad[0])

        empty = np.empty((0, 3))
        assert np.isnan(feat.compute_feature(empty, "mean", use_cpp=use_cpp))


# ---------------------------------------------------------------------------
# Gate 6: Between-Group SweepCheckpoint Split/Resume & Truncated Rejection
# ---------------------------------------------------------------------------


class TestGate6SweepCheckpointSplitResume:
    def test_split_resume_matches_unsplit_bitwise_and_rejects_bad_payloads(self):
        n_sweep = 10
        width = 4  # 3 lane-groups: [0..3], [4..7], [8..9]
        nstep = 60

        ns, init_states = _make_multirate_network(
            with_stim=True, stochastic=True, nsig=0.02, seed=99, nstep=nstep
        )
        grid = {
            "fast.a": np.linspace(0.2, 0.7, n_sweep, dtype=np.float32),
            "fast_to_slow.a": np.linspace(0.1, 0.4, n_sweep, dtype=np.float32),
        }

        net_spec, mon_specs = lower_hybrid_network(ns, nstep=nstep, rng_mode="philox")
        compiled_net = ir.compile_network(net_spec)
        mon_plan = ir.plan_monitors(compiled_net, mon_specs)
        overrides = lower_sweep_overrides(ns, net_spec, compiled_net, grid)

        def _make_cfg():
            cfg = ir.SweepConfig()
            cfg.n_sweep = n_sweep
            cfg.width = width
            cfg.n_threads = 2
            cfg.n_steps = nstep
            cfg.retain_traces = True
            cfg.shared_noise = False
            cfg.seed = 4242
            cfg.feature_names = ["mean", "std", "median", "spectrum_auc"]
            cfg.feature_params = ir.FeatureParams(fs=20.0, bins=20, order=4)
            cfg.feature_monitor_idx = 0
            cfg.overrides = overrides
            cfg.initial_states = init_states
            return cfg

        # 1. Unsplit reference run.
        ref_runner = ir.SweepRunner(compiled_net, mon_plan, _make_cfg())
        ref_res = ref_runner.run()
        assert ref_runner.is_done()

        # 2. Split after 1 lane-group -> serialize -> fresh runner -> restore -> finish.
        sr1 = ir.SweepRunner(compiled_net, mon_plan, _make_cfg())
        assert not sr1.is_done()
        sr1.run_groups(1)
        assert not sr1.is_done()

        ckpt = sr1.snapshot()
        assert ckpt.n_sweep == n_sweep
        assert ckpt.n_completed == width
        assert ckpt.network_hash == compiled_net.network_hash
        assert ckpt.plan_hash == mon_plan.plan_hash

        raw_bytes = ckpt.to_bytes()
        assert isinstance(raw_bytes, (bytes, bytearray))
        assert len(raw_bytes) > 0

        sr2 = ir.SweepRunner(compiled_net, mon_plan, _make_cfg())
        sr2.restore(ir.SweepCheckpoint.from_bytes(raw_bytes))
        assert not sr2.is_done()
        resumed_res = sr2.run()
        assert sr2.is_done()

        assert resumed_res.n_sweep == ref_res.n_sweep
        assert resumed_res.n_completed == ref_res.n_completed
        for mi in range(len(ref_res.monitor_outputs)):
            assert np.array_equal(
                resumed_res.monitor_outputs[mi][0], ref_res.monitor_outputs[mi][0]
            )
            assert np.array_equal(
                resumed_res.monitor_outputs[mi][1], ref_res.monitor_outputs[mi][1]
            )
        for fname in ("mean", "std", "median", "spectrum_auc"):
            np.testing.assert_array_equal(
                resumed_res.features[fname], ref_res.features[fname]
            )

        # 3. Truncated / corrupted checkpoint payloads must raise.
        with pytest.raises(Exception):
            ir.SweepCheckpoint.from_bytes(b"")
        with pytest.raises(Exception):
            ir.SweepCheckpoint.from_bytes(raw_bytes[: len(raw_bytes) // 2])
        corrupted = bytearray(raw_bytes)
        corrupted[0] ^= 0xFF
        with pytest.raises(Exception):
            ir.SweepCheckpoint.from_bytes(bytes(corrupted))

        # 4. Mismatched network checkpoint must raise and leave destination untouched.
        ns_other = _make_single_subnet_net(models.Linear(), nnodes=3, name="other")
        other_spec, other_mons = lower_hybrid_network(ns_other, nstep=nstep, rng_mode="philox")
        other_net = ir.compile_network(other_spec)
        other_plan = ir.plan_monitors(other_net, other_mons)
        other_cfg = ir.SweepConfig()
        other_cfg.n_sweep = 4
        other_cfg.width = 4
        other_cfg.n_threads = 1
        other_cfg.n_steps = 10
        other_cfg.retain_traces = True

        sr_other = ir.SweepRunner(other_net, other_plan, other_cfg)
        with pytest.raises(Exception):
            sr_other.restore(ckpt)
        assert not sr_other.is_done()
        # Runner remains clean and executable after rejected restore.
        other_res = sr_other.run()
        assert sr_other.is_done()
        assert other_res.n_completed == 4


# ---------------------------------------------------------------------------
# Gate 7: W=1 & Sweep Performance / Memory Smoke
# ---------------------------------------------------------------------------


class TestGate7PerformanceAndMemorySmoke:
    def test_features_only_memory_reduction_and_multithread_w1_vs_w8_smoke(self):
        n_nodes = 16
        n_sweep = 16
        nstep = 200
        dt = 0.05

        m = models.MontbrioPazoRoxin()
        m.configure()
        sn = Subnetwork(
            name="mpr",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=n_nodes,
        )
        rng = np.random.default_rng(7)
        w = (rng.random((n_nodes, n_nodes)) < 0.25).astype(np.float32) * 0.05
        np.fill_diagonal(w, 0.0)
        lengths = (w != 0).astype(np.float32) * float(dt)
        sn.projections = [
            IntraProjection(
                source_cvar=np.array([0], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=sp.csr_matrix(w),
                lengths=sp.csr_matrix(lengths),
                cfun=hybrid_coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
                scale=1.0,
                cv=1.0,
                dt=dt,
            )
        ]
        sn.configure()
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()

        x0 = np.zeros((2, n_nodes, 1), dtype=np.float32)
        x0[0, :, 0] = 0.5
        x0[1, :, 0] = -1.0
        mons = [monitors.TemporalAverage(period=0.5)]
        grid = {"mpr.eta": np.linspace(-5.5, -4.5, n_sweep, dtype=np.float32)}

        res_retained = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=[x0],
            width=8, n_threads=2,
            retain_traces=True,
        )
        res_feat_only = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=[x0],
            width=8, n_threads=2,
            retain_traces=False,
            features=["mean", "std", "median", "spectrum_auc"],
            feature_params=ir.FeatureParams(fs=2.0),
        )
        res_w1 = run_ir_sweep(
            ns, nstep, grid,
            monitors=mons,
            initial_states=[x0],
            width=1, n_threads=2,
            retain_traces=True,
        )

        # Memory check: features-only allocates zero trace buffer and strictly less total bytes.
        assert res_feat_only.monitor_outputs[0][1].size == 0
        retained_bytes = sum(
            t.nbytes + d.nbytes for t, d in res_retained.monitor_outputs
        )
        feat_only_bytes = sum(
            t.nbytes + d.nbytes for t, d in res_feat_only.monitor_outputs
        ) + sum(np.asarray(v).nbytes for v in res_feat_only.features.values())
        assert feat_only_bytes < retained_bytes

        # W=1 vs W=8 multi-threaded parity check.
        assert np.isfinite(res_retained.monitor_outputs[0][1]).all()
        np.testing.assert_allclose(
            res_retained.monitor_outputs[0][1],
            res_w1.monitor_outputs[0][1],
            rtol=1e-5,
            atol=1e-5,
        )
