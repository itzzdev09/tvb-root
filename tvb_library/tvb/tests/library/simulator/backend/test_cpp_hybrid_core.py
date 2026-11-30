# -*- coding: utf-8 -*-
"""Correctness tests for the C++ hybrid simulator core.

Compares the C++ kernel against a pure NumPy reference implementing the same
semantics as the hybrid backend: coupling computed once per step from the
source history (slot t-1-delay), post-cfun applied to the weighted sum, the
same coupling used for both Heun stages, r clamped >= 0 for MPR, and tavg
accumulated over monitor periods.
"""

import numpy as np
import pytest

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
ir = _cpp_hybrid.ir

DT = 0.01
PI = np.float32(np.pi)
MPR_PARM_ORDER = ("tau", "I", "Delta", "J", "eta", "cr")


def _pack_mpr_params(params):
    """Pack [tau, I, Delta, J, eta, cr] into the IR model registry's parameter order."""
    vals = dict(zip(MPR_PARM_ORDER, [float(v) for v in params]))
    vals.setdefault("cv", 0.0)
    vals.setdefault("Gamma", 0.0)
    mi = ir.find_model_by_name("MontbrioPazoRoxin")
    assert mi is not None, "MontbrioPazoRoxin must be registered in IR ModelRegistry"
    return np.array([vals[name] for name in mi.parm_names], dtype=np.float32)


def _mpr_subnet_spec(name, n_node, horizon, params, dt=DT, integ="heun", voi=(0,)):
    return ir.SubnetSpec(
        name=name,
        model_name="MontbrioPazoRoxin",
        n_nodes=n_node,
        n_modes=1,
        dt=dt,
        integrator=(
            ir.IntegratorKind.Heun if integ == "heun" else ir.IntegratorKind.Euler
        ),
        params=_pack_mpr_params(params),
        sv_lo=[0.0, -np.inf],
        sv_hi=[np.inf, np.inf],
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, int(v), 0) for v in voi],
        min_horizon=int(horizon),
    )


def _linear_proj_spec(name, src_sn, tgt_sn, w, idx, ptr, del_, cfun_a):
    return ir.ProjectionSpec(
        name=name,
        src_subnet=src_sn,
        tgt_subnet=tgt_sn,
        weights=np.asarray(w, dtype=np.float32),
        indices=np.asarray(idx, dtype=np.int32),
        indptr=np.asarray(ptr, dtype=np.int32),
        idelays=np.asarray(del_, dtype=np.int32),
        channels=[
            ir.ChannelSpec(
                src_cvars=[0], tgt_cvar=0, target_scale=1.0, tgt_state_cvar=0
            )
        ],
        coupling_kind=ir.CouplingKind.Linear,
        coupling_params=np.array([float(cfun_a), 0.0], dtype=np.float32),
        scale=1.0,
    )


def _make_csr(n_node, density=0.5, delay_max=5, seed=42):
    rng = np.random.RandomState(seed)
    W = np.zeros((n_node, n_node), np.float32)
    for i in range(n_node):
        for j in range(n_node):
            if i != j and rng.rand() < density:
                W[i, j] = rng.rand()
    idx, w_, del_ = [], [], []
    ptr = [0]
    for j in range(n_node):
        for i in range(n_node):  # source i -> target j
            if W[i, j] > 0:
                idx.append(i)
                w_.append(W[i, j])
                del_.append(1 + rng.randint(delay_max))
        ptr.append(len(idx))
    horizon = max(del_) + 2
    return (
        np.array(w_, np.float32),
        np.array(idx, np.uint32),
        np.array(ptr, np.uint32),
        np.array(del_, np.uint32),
        horizon,
    )


def _numpy_ref_mpr(w, idx, ptr, del_, horizon, n_node, nstep, tavg_period, dt,
                   params, cfun_a, integ="heun"):
    """MPR + Linear coupling; params: (6,) tau I Delta J eta cr"""
    tau, I, Delta, J, eta, cr = [np.float32(v) for v in params]
    x = np.zeros((2, n_node), np.float32)
    x[0] = 0.1
    buf = np.zeros((n_node, horizon), np.float32)
    buf[:] = x[0][:, None]
    tavg = []
    for t in range(nstep):
        c = np.zeros(n_node, np.float32)
        for j in range(n_node):
            s = np.float32(0.0)
            for k in range(ptr[j], ptr[j + 1]):
                slot = (t - 1 - int(del_[k])) % horizon
                s += w[k] * buf[idx[k], slot]
            c[j] = cfun_a * s

        def df(r, V):
            r = r * (r > 0)
            dr = (1 / tau) * (Delta / (PI * tau) + 2 * r * V)
            dV = (1 / tau) * (V * V + eta + J * tau * r + I + cr * c
                              - PI * PI * r * r * tau * tau)
            return dr, dV

        r, V = x[0], x[1]
        dr, dV = df(r, V)
        if integ == "heun":
            r1 = np.maximum(r + dt * dr, 0)
            V1 = V + dt * dV
            dr1, dV1 = df(r1, V1)
            x[0] = np.maximum(r + dt * 0.5 * (dr + dr1), 0)
            x[1] = V + dt * 0.5 * (dV + dV1)
        else:
            x[0] = np.maximum(r + dt * dr, 0)
            x[1] = V + dt * dV
        buf[:, t % horizon] = x[0]
        # hybrid semantics: accumulate every step, mean per chunk
        chunk = t // tavg_period
        if len(tavg) <= chunk:
            tavg.append(np.zeros_like(x[0]))
        tavg[chunk] += x[0]
    n_chunks = (nstep + tavg_period - 1) // tavg_period
    counts = np.full(n_chunks, tavg_period, dtype=int)
    if nstep % tavg_period:
        counts[-1] = nstep % tavg_period
    arr = np.array(tavg[:n_chunks], np.float32) / counts[:, None].astype(
        np.float32)
    return arr[:, None, :, None]  # (nsamp,1,n_node,1)


def _run_cpp(w, idx, ptr, del_, horizon, n_node, nstep, tavg_period, dt,
             params, cfun_a, width, integ="heun"):
    sn = _mpr_subnet_spec("sn0", n_node, horizon, params, dt=dt, integ=integ, voi=(0,))
    proj = _linear_proj_spec("p0", 0, 0, w, idx, ptr, del_, cfun_a)
    cnet = ir.compile_network(
        ir.NetworkSpec(
            subnets=[sn],
            projections=[proj],
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
            profile=ir.ScientificProfile.HybridLegacy,
        )
    )
    mspec = ir.MonitorSpec(
        kind=ir.MonitorKind.TemporalAverage,
        scope=ir.MonitorScope.Local,
        subnet_idx=0,
        period=tavg_period * dt,
        sample_mode=ir.SampleMode.WindowAverage,
        mode_reduction=ir.ModeReduction.Sum,
        flush_partial_tail=True,
    )
    mplan = ir.plan_monitors(cnet, [mspec])
    x0 = np.zeros((2, n_node, 1), np.float32)
    x0[0, :, 0] = 0.1
    if width == 1:
        runner = ir.IrRunner(cnet, mplan)
        runner.set_initial_state(0, x0)
        outs = runner.run(nstep)
        return np.asarray(outs[0][1])  # (nsamp, 1, n_node, 1)
    cfg = ir.SweepConfig(
        n_sweep=width,
        width=width,
        n_threads=1,
        n_steps=nstep,
        retain_traces=True,
        initial_states=[x0],
    )
    sr = ir.SweepRunner(cnet, mplan, cfg)
    res = sr.run()
    # (width, nsamp, 1, n_node, 1) -> (nsamp, 1, n_node, width)
    arr = np.asarray(res.monitor_outputs[0][1])
    return np.ascontiguousarray(np.moveaxis(arr[..., 0], 0, -1))


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("tavg_period", [1, 7])
@pytest.mark.parametrize("integ", ["heun", "euler"])
def test_mpr_matches_reference(width, tavg_period, integ):
    n_node = 5
    nstep = 50
    w, idx, ptr, del_, horizon = _make_csr(n_node)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    ref = _numpy_ref_mpr(w, idx, ptr, del_, horizon, n_node, nstep,
                         tavg_period, DT, params, 1.5, integ)
    got = _run_cpp(w, idx, ptr, del_, horizon, n_node, nstep, tavg_period,
                   DT, params, 1.5, width, integ)
    assert got.shape[0:3] == ref.shape[0:3]
    np.testing.assert_allclose(got, np.broadcast_to(ref, got.shape),
                               rtol=1e-3, atol=1e-4)


def test_two_subnets_inter_projection():
    """Two subnets, A -> B inter-projection with Linear coupling (heun)."""
    nA, nB = 3, 4
    nstep, period = 40, 3
    w, idx, ptr, del_, horizon = _make_csr(nB, seed=7)
    # retarget sources into [0, nA)
    idx = np.minimum(idx, nA - 1).astype(np.uint32)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    tau, I, Delta, J, eta, cr = [np.float32(v) for v in params]
    cfun_a = np.float32(0.8)

    # --- numpy reference: two coupled subnets
    xA = np.zeros((2, nA), np.float32); xA[0] = 0.1
    xB = np.zeros((2, nB), np.float32); xB[0] = 0.2
    bufA = np.zeros((nA, horizon), np.float32); bufA[:] = xA[0][:, None]
    bufB = np.zeros((nB, horizon), np.float32); bufB[:] = xB[0][:, None]

    def df(x, c):
        r, V = x[0], x[1]
        r = r * (r > 0)
        dr = (1 / tau) * (Delta / (PI * tau) + 2 * r * V)
        dV = (1 / tau) * (V * V + eta + J * tau * r + I + cr * c
                          - PI * PI * r * r * tau * tau)
        return dr, dV

    tavgA, tavgB = [], []
    for t in range(nstep):
        cA = np.zeros(nA, np.float32)  # no afferent projection to A
        cB = np.zeros(nB, np.float32)
        for j in range(nB):
            s = np.float32(0.0)
            for k in range(ptr[j], ptr[j + 1]):
                slot = (t - 1 - int(del_[k])) % horizon
                s += w[k] * bufA[idx[k], slot]
            cB[j] = cfun_a * s

        for (x, c, buf, n) in ((xA, cA, bufA, nA), (xB, cB, bufB, nB)):
            r, V = x[0], x[1]
            dr, dV = df(x, c)
            r1 = np.maximum(r + DT * dr, 0)
            V1 = V + DT * dV
            x1 = np.stack([r1, V1])
            dr1, dV1 = df(x1, c)
            x[0] = np.maximum(r + DT * 0.5 * (dr + dr1), 0)
            x[1] = V + DT * 0.5 * (dV + dV1)
            buf[:, t % horizon] = x[0]
        # hybrid semantics: accumulate every step, mean per chunk
        chunk = t // period
        if len(tavgA) <= chunk:
            tavgA.append(np.zeros_like(xA[0]))
            tavgB.append(np.zeros_like(xB[0]))
        tavgA[chunk] += xA[0]
        tavgB[chunk] += xB[0]
    n_chunks = (nstep + period - 1) // period
    counts = np.full(n_chunks, period, dtype=int)
    if nstep % period:
        counts[-1] = nstep % period
    refA = (np.array(tavgA[:n_chunks], np.float32)
            / counts[:, None].astype(np.float32))[:, None, :, None]
    refB = (np.array(tavgB[:n_chunks], np.float32)
            / counts[:, None].astype(np.float32))[:, None, :, None]

    # --- C++ v2 IR (width=8 via SweepRunner)
    snA = _mpr_subnet_spec("snA", nA, horizon, params, dt=DT, integ="heun", voi=(0,))
    snB = _mpr_subnet_spec("snB", nB, horizon, params, dt=DT, integ="heun", voi=(0,))
    proj = _linear_proj_spec("A_to_B", 0, 1, w, idx, ptr, del_, 0.8)
    cnet = ir.compile_network(
        ir.NetworkSpec(
            subnets=[snA, snB],
            projections=[proj],
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
            profile=ir.ScientificProfile.HybridLegacy,
        )
    )
    mplan = ir.plan_monitors(
        cnet,
        [
            ir.MonitorSpec(
                kind=ir.MonitorKind.TemporalAverage,
                scope=ir.MonitorScope.Local,
                subnet_idx=si,
                period=period * DT,
                sample_mode=ir.SampleMode.WindowAverage,
                mode_reduction=ir.ModeReduction.Sum,
                flush_partial_tail=True,
            )
            for si in (0, 1)
        ],
    )
    ics = []
    for n, init in ((nA, 0.1), (nB, 0.2)):
        x0 = np.zeros((2, n, 1), np.float32)
        x0[0, :, 0] = init
        ics.append(x0)
    cfg = ir.SweepConfig(
        n_sweep=8,
        width=8,
        n_threads=1,
        n_steps=nstep,
        retain_traces=True,
        initial_states=ics,
    )
    res = ir.SweepRunner(cnet, mplan, cfg).run()
    gotA = np.ascontiguousarray(np.moveaxis(np.asarray(res.monitor_outputs[0][1])[..., 0], 0, -1))
    gotB = np.ascontiguousarray(np.moveaxis(np.asarray(res.monitor_outputs[1][1])[..., 0], 0, -1))
    np.testing.assert_allclose(gotA, np.broadcast_to(refA, gotA.shape),
                               rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(gotB, np.broadcast_to(refB, gotB.shape),
                               rtol=1e-3, atol=1e-4)


def test_uncovered_generic_id_raises():
    """IR compiler hard-fails on unknown model_id or model_name."""
    bad_id_sn = ir.SubnetSpec(
        name="bad_id",
        model_id=999,
        n_nodes=2,
        n_modes=1,
        dt=DT,
        integrator=ir.IntegratorKind.Heun,
    )
    with pytest.raises((ValueError, RuntimeError), match="999"):
        ir.compile_network(ir.NetworkSpec(subnets=[bad_id_sn]))

    bad_name_sn = ir.SubnetSpec(
        name="bad_name",
        model_name="NonExistentModel999",
        n_nodes=2,
        n_modes=1,
        dt=DT,
        integrator=ir.IntegratorKind.Heun,
    )
    with pytest.raises((ValueError, RuntimeError), match="NonExistentModel999"):
        ir.compile_network(ir.NetworkSpec(subnets=[bad_name_sn]))


def test_state_persists_across_runs():
    """Calling run twice sequentially equals one run of the total steps."""
    n_node = 4
    w, idx, ptr, del_, horizon = _make_csr(n_node, seed=3)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]

    def make():
        sn = _mpr_subnet_spec("sn0", n_node, horizon, params, dt=DT, integ="heun", voi=(0,))
        proj = _linear_proj_spec("p0", 0, 0, w, idx, ptr, del_, 1.0)
        cnet = ir.compile_network(
            ir.NetworkSpec(
                subnets=[sn],
                projections=[proj],
                coupling_schedule=ir.CouplingStageMode.OncePerStep,
                profile=ir.ScientificProfile.HybridLegacy,
            )
        )
        mplan = ir.plan_monitors(
            cnet,
            [
                ir.MonitorSpec(
                    kind=ir.MonitorKind.TemporalAverage,
                    scope=ir.MonitorScope.Local,
                    subnet_idx=0,
                    period=DT,
                    sample_mode=ir.SampleMode.WindowAverage,
                    mode_reduction=ir.ModeReduction.Sum,
                    flush_partial_tail=True,
                )
            ],
        )
        runner = ir.IrRunner(cnet, mplan)
        x0 = np.zeros((2, n_node, 1), np.float32)
        x0[0, :, 0] = 0.1
        runner.set_initial_state(0, x0)
        return runner

    whole = np.asarray(make().run(60)[0][1])
    s = make()
    part = np.concatenate([
        np.asarray(s.run(20)[0][1]),
        np.asarray(s.run(40)[0][1])], axis=0)
    np.testing.assert_allclose(part, whole, rtol=1e-3, atol=1e-4)


def test_negative_nstep_raises_before_mutation():
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    sn = _mpr_subnet_spec("sn0", 2, 3, params, dt=DT, integ="heun", voi=(0,))
    cnet = ir.compile_network(ir.NetworkSpec(subnets=[sn]))
    mplan = ir.plan_monitors(cnet, [])
    runner = ir.IrRunner(cnet, mplan)
    x0 = np.zeros((2, 2, 1), np.float32)
    x0[0, :, 0] = 0.25
    runner.set_initial_state(0, x0)
    with pytest.raises(ValueError, match="n_steps must be >= 0"):
        runner.run(-1)
    assert runner.t_abs == 0
    np.testing.assert_array_equal(runner.state(0), x0)


def test_set_subnet_state_strided_matches_contiguous():
    """Fortran-ordered and strided-sliced 3D float32 views match C-contiguous bit-for-bit."""
    n_node, n_svar, n_modes = 4, 2, 1
    w, idx, ptr, del_, horizon = _make_csr(n_node, seed=11)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]

    # Distinct values across every (sv, node, mode) so raw memcpy on a
    # non-contiguous view would scramble state and history.
    x0_c = np.arange(1, n_svar * n_node * n_modes + 1, dtype=np.float32)
    x0_c = (x0_c * np.float32(0.025)).reshape(n_svar, n_node, n_modes)
    x0_c[1] = -x0_c[1]

    x0_f = np.asfortranarray(x0_c)
    assert not x0_f.flags["C_CONTIGUOUS"]
    assert x0_f.flags["F_CONTIGUOUS"]

    padded = np.full((n_svar * 2, n_node * 2, n_modes * 2), -999.0, dtype=np.float32)
    padded[::2, ::2, ::2] = x0_c
    x0_strided = padded[::2, ::2, ::2]
    assert not x0_strided.flags["C_CONTIGUOUS"]
    assert not x0_strided.flags["F_CONTIGUOUS"]

    sn = _mpr_subnet_spec("sn0", n_node, horizon, params, dt=DT, integ="heun", voi=(0, 1))
    proj = _linear_proj_spec("p0", 0, 0, w, idx, ptr, del_, 1.2)
    cnet = ir.compile_network(
        ir.NetworkSpec(
            subnets=[sn],
            projections=[proj],
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
            profile=ir.ScientificProfile.HybridLegacy,
        )
    )
    mplan = ir.plan_monitors(
        cnet,
        [
            ir.MonitorSpec(
                kind=ir.MonitorKind.TemporalAverage,
                scope=ir.MonitorScope.Local,
                subnet_idx=0,
                period=2 * DT,
                sample_mode=ir.SampleMode.WindowAverage,
                mode_reduction=ir.ModeReduction.Sum,
                flush_partial_tail=True,
            )
        ],
    )

    def _run_with_state(x_init):
        runner = ir.IrRunner(cnet, mplan)
        runner.set_initial_state(0, x_init)
        st = np.asarray(runner.state(0)).copy()
        buf = np.asarray(runner.hist_ring(0)).copy()
        out = np.asarray(runner.run(20)[0][1]).copy()
        return st, buf, out

    st_c, buf_c, out_c = _run_with_state(x0_c)
    st_f, buf_f, out_f = _run_with_state(x0_f)
    st_s, buf_s, out_s = _run_with_state(x0_strided)

    np.testing.assert_array_equal(st_c, x0_c)
    np.testing.assert_array_equal(st_f, st_c)
    np.testing.assert_array_equal(st_s, st_c)
    np.testing.assert_array_equal(buf_f, buf_c)
    np.testing.assert_array_equal(buf_s, buf_c)
    np.testing.assert_array_equal(out_f, out_c)
    np.testing.assert_array_equal(out_s, out_c)


def test_sim_bounds_checks():
    """OOB subnet, projection, cvar, and CSR ptr/idx indices raise instead of crashing."""
    err = (IndexError, ValueError, RuntimeError)
    n_node = 3
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    base_sn = _mpr_subnet_spec("sn0", n_node, 4, params, dt=DT, integ="heun", voi=(0,))
    cnet_base = ir.compile_network(ir.NetworkSpec(subnets=[base_sn]))
    runner = ir.IrRunner(cnet_base, ir.plan_monitors(cnet_base, []))

    good_x = np.zeros((2, n_node, 1), np.float32)
    good_w = np.array([1.0], np.float32)
    good_idx = np.array([0], np.int32)
    good_ptr = np.array([0, 1, 1, 1], np.int32)
    good_del = np.array([1], np.int32)
    good_ch = [ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=1.0, tgt_state_cvar=0)]

    # OOB subnet index si on IrRunner
    for bad_si in (-1, 1):
        with pytest.raises(err):
            runner.set_initial_state(bad_si, good_x)
        with pytest.raises(err):
            runner.state(bad_si)
        with pytest.raises(err):
            runner.coupling(bad_si)
        with pytest.raises(err):
            runner.hist_ring(bad_si)

    def _compile_with_proj(**overrides):
        kw = dict(
            name="p0",
            src_subnet=0,
            tgt_subnet=0,
            weights=good_w,
            indices=good_idx,
            indptr=good_ptr,
            idelays=good_del,
            channels=good_ch,
            coupling_kind=ir.CouplingKind.Linear,
            coupling_params=np.array([1.0, 0.0], np.float32),
            scale=1.0,
        )
        kw.update(overrides)
        return ir.compile_network(
            ir.NetworkSpec(subnets=[base_sn], projections=[ir.ProjectionSpec(**kw)])
        )

    # OOB src_subnet / tgt_subnet
    for src_sn, tgt_sn in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        with pytest.raises(err):
            _compile_with_proj(src_subnet=src_sn, tgt_subnet=tgt_sn)

    # OOB target / source cvar (MontbrioPazoRoxin has n_cvar=2, n_svar=2)
    for bad_tgt_cv in (-1, 2):
        with pytest.raises(err):
            _compile_with_proj(
                channels=[ir.ChannelSpec(src_cvars=[0], tgt_cvar=bad_tgt_cv, target_scale=1.0)]
            )
    for bad_src_cv in ([-1], [2]):
        with pytest.raises(err):
            _compile_with_proj(
                channels=[ir.ChannelSpec(src_cvars=bad_src_cv, tgt_cvar=0, target_scale=1.0)]
            )

    # Invalid CSR ptr (wrong length, non-monotonic, ptr[-1] != nnz)
    for bad_ptr in (
        np.array([0, 1], np.int32),
        np.array([0, 2, 1, 1], np.int32),
        np.array([0, 1, 1, 2], np.int32),
    ):
        with pytest.raises(err):
            _compile_with_proj(indptr=bad_ptr)

    # OOB CSR source node index idx >= n_src_node
    with pytest.raises(err):
        _compile_with_proj(indices=np.array([n_node], np.int32))

    # Valid projection succeeds
    cnet_ok = _compile_with_proj()
    assert cnet_ok.n_projections == 1


def test_active_isa_and_probe():
    """_cpp_hybrid reports a known active ISA and accurate isa_dot_probe."""
    from tvb.simulator.backend.cpp_hybrid import _cpp_hybrid

    isa = _cpp_hybrid.active_isa()
    assert isinstance(isa, str)
    assert isa in {"avx2", "sse42", "sse2", "neon", "wasm128", "generic"}, isa

    # Exact integer-representable float32 values
    a_exact = np.arange(1, 33, dtype=np.float32)
    b_exact = np.full(32, 0.5, dtype=np.float32)
    got_exact = float(_cpp_hybrid.isa_dot_probe(a_exact, b_exact))
    assert got_exact == pytest.approx(264.0, rel=0.0, abs=0.0)

    # Non-multiple-of-8 length general float32 vectors
    a = np.linspace(-1.0, 1.0, 137, dtype=np.float32)
    b = np.linspace(0.5, -0.75, 137, dtype=np.float32)
    got = float(_cpp_hybrid.isa_dot_probe(a, b))
    ref = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    assert np.isfinite(got)
    assert np.isclose(got, ref, rtol=1e-5, atol=1e-5)


def test_dfungen_parses_under_python_310():
    """dfungen.py must remain syntactically valid under Python 3.10."""
    import ast
    from pathlib import Path
    from tvb.simulator.backend.cpp_hybrid import dfungen

    src = Path(dfungen.__file__).read_text(encoding="utf-8")
    ast.parse(src, filename=dfungen.__file__, feature_version=(3, 10))
