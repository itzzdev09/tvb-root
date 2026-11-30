"""Native Recorder windows use each subnet's post-update source clock."""

from copy import deepcopy

import numpy as np
import pytest

from tvb.datatypes.equations import Linear
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.hybrid import NetworkSet, Simulator, Subnetwork
from tvb.simulator.hybrid.recorder import Recorder
from tvb.simulator.hybrid.stimulus import Stim


DT = 0.125
NAMES = ("fast", "slow")
CADENCE = (1, 2)
PERIODS = (3, 2)
INITIAL = np.array([[[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]],
                    [[4.0, -2.0, 0.5], [-1.0, 3.0, 4.0]]])[..., None]
SLOPE = np.array([[[0.0, 1.0, -0.5], [0.5, -0.25, 2.0]],
                  [[2.0, 0.25, -1.0], [1.0, -2.0, 0.5]]])[..., None]
WEIGHTS = np.array([[0.25, 0.0, 0.75], [0.0, 0.625, 0.375]])
WINDOWS = (monitors.TemporalAverage, monitors.GlobalAverage, monitors.SpatialAverage)


@pytest.fixture
def cpp():
    return pytest.importorskip("tvb.simulator.backend.cpp_hybrid.backend")


def _network(*, stochastic=False, master_dt=DT, slow_voi_order=("W", "V"), slow_nodes=(5, 3, 4)):
    subnets = []
    for i, name in enumerate(NAMES):
        # With all other terms zero, Generic2dOscillator advances V by dt*I and W by dt*a.
        params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
        params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=SLOPE[i, 0, :, 0], a=SLOPE[i, 1, :, 0])
        model = models.Generic2dOscillator(
            variables_of_interest=("W", "V") if i == 0 else slow_voi_order,
            **{key: np.array(value) for key, value in params.items()},
        )
        dt = master_dt * CADENCE[i]
        scheme = (integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.zeros(2)))
                  if stochastic else integrators.EulerDeterministic(dt=dt))
        subnets.append(Subnetwork(name=name, nnodes=3, model=model, scheme=scheme,
                                  node_indices=np.array((2, 0, 1) if i == 0 else slow_nodes)))
    return NetworkSet(subnets=subnets).configure()


def _specs(*, periods=PERIODS, points=False, master_dt=DT):
    specs = {}
    for name, k, m in zip(NAMES, CADENCE, periods):
        dt = master_dt * k
        windows = [cls(period=m * dt, variables_of_interest=np.array([1, 0])) for cls in WINDOWS]
        windows[-1].spatial_mean = WEIGHTS.copy()
        if points:
            windows += [monitors.Raw(), monitors.RawVoi(variables_of_interest=np.array([1])),
                        monitors.SubSample(period=2 * dt, variables_of_interest=np.array([1, 0]))]
        specs[name] = windows
    return specs


def _oracle(i, stop, *, start=0, m=None, points=False, master_dt=DT):
    k = CADENCE[i]
    dt = k * master_dt
    m = PERIODS[i] if m is None else m

    def post_update(j):
        return INITIAL[i] + np.asarray(j)[..., None, None, None] * dt * SLOPE[i]

    j = np.arange(start // k + 1, stop // k + 1)
    closing = j[j % m == 0]
    times = (closing - m / 2) * dt
    means = post_update(closing[:, None] - np.arange(m)).mean(axis=1)
    result = [(times, means), (times, means.mean(axis=2, keepdims=True)),
              (times, np.einsum("tvnm,an->tvam", means, WEIGHTS))]
    if points:
        point_times = j * dt
        src = post_update(j)
        take = j % 2 == 0
        result += [(point_times, src[:, [1, 0]]), (point_times, src[:, [0]]),
                   (point_times[take], src[take])]
    return result


def _assert_streams(streams, expected):
    assert len(streams) == len(expected)
    for (t, data), (exp_t, exp_data) in zip(streams, expected):
        assert t.shape == exp_t.shape and data.shape == exp_data.shape
        np.testing.assert_array_equal(t, exp_t)
        np.testing.assert_allclose(data, exp_data, atol=2e-6, rtol=0)


def _trace_native_runs(cpp, monkeypatch):
    ir = cpp._cpp_hybrid.ir
    orig_plan = cpp.CompiledCppSim._plan_run
    orig_run = cpp.CompiledCppSim._run_ir_runner
    calls = []

    def spy_plan(self, **kwargs):
        plan_info = orig_plan(self, **kwargs)
        for sp in plan_info["ir_specs"]:
            if sp.scope == ir.MonitorScope.Global:
                pytest.fail("local Recorder streams must use MonitorScope.Local, not Global")
        return plan_info

    def spy_run(self, runner, compiled_net, nstep, rng_mode, **kwargs):
        calls.append(int(nstep))
        return orig_run(self, runner, compiled_net, nstep, rng_mode, **kwargs)

    monkeypatch.setattr(cpp.CompiledCppSim, "_plan_run", spy_plan)
    monkeypatch.setattr(cpp.CompiledCppSim, "_run_ir_runner", spy_run)
    return calls


@pytest.mark.parametrize("mode", ["deterministic", "numpy", "philox"])
def test_recorder_windows_post_update_values_through_native_dispatch(cpp, monkeypatch, mode):
    calls = _trace_native_runs(cpp, monkeypatch)
    be = cpp.CppHybridBackend()
    _, streams = be.run_network(_network(stochastic=mode != "deterministic"), 11, chunk_size=7,
                                initial_states=INITIAL, subnet_monitors=_specs(points=True),
                                rng_mode="philox" if mode == "philox" else "numpy")
    assert calls == [11]
    for i, name in enumerate(NAMES):
        _assert_streams(streams[name], _oracle(i, 11, points=True))
    np.testing.assert_array_equal(streams["fast"][0][0], [0.1875, 0.5625, 0.9375])
    np.testing.assert_array_equal(streams["slow"][0][0], [0.25, 0.75])


def test_recorder_windows_release_only_on_closing_master_ticks(cpp):
    cc = cpp.CppHybridBackend().compile(_network())
    _, first = cc.run(1, initial_states=INITIAL, subnet_monitors=_specs())
    for i, name in enumerate(NAMES):
        _assert_streams(first[name], _oracle(i, 1))
    runner = cc._last_runner
    releases = [[], []]
    for tick in range(2, 12):
        streams = runner.run(1)
        for i in range(2):
            local = streams[i * 3:(i + 1) * 3]
            _assert_streams(local, _oracle(i, tick, start=tick - 1))
            if local[0][0].size:
                releases[i].append(tick)
    assert releases == [[3, 6, 9], [4, 8]]
    assert [
        [runner.export_monitor_window_state(i * 3 + m).accum_count for m in range(3)]
        for i in range(2)
    ] == [[2] * 3, [1] * 3]


@pytest.mark.parametrize("split,counts", [(7, (1, 1)), (1, (1, 0))])
def test_recorder_windows_restore_on_fresh_compiled_sim(cpp, split, counts):
    be, net, specs = cpp.CppHybridBackend(), _network(), _specs(points=True)
    compiled = be.compile(net)
    _, snap, head = compiled.run(split, chunk_size=7, initial_states=INITIAL,
                                 subnet_monitors=specs, return_snapshot=True)
    assert snap["step"] == split
    assert snap["monitor_sig"]["has_strict_local"] is True
    runner = compiled._last_runner
    for i, (k, count) in enumerate(zip(CADENCE, counts)):
        off = i * 6  # 3 windows + 3 point monitors per subnet
        states = [runner.export_monitor_window_state(off + m) for m in range(3)]
        assert [(int(s.m_step), int(s.accum_count)) for s in states] == [(split // k, count)] * 3
    _, tail = be.compile(net).resume(snap, 11 - split, chunk_size=3, subnet_monitors=specs)
    for i, name in enumerate(NAMES):
        _assert_streams(head[name], _oracle(i, split, points=True))
        _assert_streams(tail[name], _oracle(i, 11, start=split, points=True))
        whole = [tuple(np.concatenate(x) for x in zip(h, t)) for h, t in zip(head[name], tail[name])]
        _assert_streams(whole, _oracle(i, 11, points=True))


def test_recorder_windows_same_slot_rebuild_origin_and_one_tick_midpoints(cpp):
    # Choose a decimal clock not exactly representable in the native float32 integrator.
    master_dt = 0.1
    sim = cpp.CppHybridBackend().compile(_network(master_dt=master_dt))
    sim.run(7, initial_states=INITIAL, subnet_monitors=_specs(master_dt=master_dt))
    specs = _specs(periods=(1, 1), master_dt=master_dt)
    specs["slow"][2].spatial_mean = 2 * WEIGHTS
    _, streams = sim.run(5, initial_states=INITIAL, subnet_monitors=specs)
    for i, name in enumerate(NAMES):
        expected = _oracle(i, 5, m=1, master_dt=master_dt)
        if i == 1:
            t, values = expected[2]
            expected[2] = t, 2 * values
        _assert_streams(streams[name], expected)
        assert streams[name][0][0][0] == master_dt * CADENCE[i] / 2


@pytest.mark.parametrize("change", [
    "period", "voi", "weights", "source", "node-order", "missing-monitor",
    "extra-monitor", "point-instead", "corrupt-ckpt", "truncated-ckpt",
    "wrong-plan-ckpt", "missing-ckpt", "step-mismatch",
])
def test_recorder_window_resume_requires_exact_valid_window_set(cpp, monkeypatch, change):
    calls = _trace_native_runs(cpp, monkeypatch)
    be, net, specs = cpp.CppHybridBackend(), _network(), _specs()
    _, snap, _ = be.compile(net).run(7, initial_states=INITIAL, subnet_monitors=specs, return_snapshot=True)
    calls.clear()
    if change == "period":
        specs["slow"][0].period += 2 * DT
    elif change == "voi":
        specs["slow"][0].variables_of_interest = np.array([0, 1])
    elif change == "weights":
        specs["slow"][2].spatial_mean[0, 1] = 0.25
    elif change == "source":
        net = _network(slow_voi_order=("V", "W"))
    elif change == "node-order":
        net = _network(slow_nodes=(3, 4, 5))
    elif change == "missing-monitor":
        specs["slow"].pop()
    elif change == "extra-monitor":
        specs["slow"].append(monitors.Raw())
    elif change == "point-instead":
        specs["slow"][0] = monitors.Raw()
    elif change == "corrupt-ckpt":
        raw = bytearray(snap["ir_checkpoint"])
        raw[-1] ^= 0xFF
        snap["ir_checkpoint"] = bytes(raw)
    elif change == "truncated-ckpt":
        snap["ir_checkpoint"] = snap["ir_checkpoint"][:-12]
    elif change == "wrong-plan-ckpt":
        _, other_snap, _ = be.compile(net).run(
            7, initial_states=INITIAL, subnet_monitors={"fast": specs["fast"]}, return_snapshot=True,
        )
        snap["ir_checkpoint"] = other_snap["ir_checkpoint"]
        calls.clear()
    elif change == "missing-ckpt":
        del snap["ir_checkpoint"]
    elif change == "step-mismatch":
        snap["step"] = 6
    with pytest.raises(ValueError, match="Incompatible snapshot|Corrupted snapshot|missing 'ir_checkpoint'|does not match checkpoint"):
        be.compile(net).resume(snap, 4, subnet_monitors=specs)
    assert calls == []


@pytest.mark.parametrize("altered_step,error", [(0, "master cadence phase"), (1.5, "integer snapshot master tick")])
def test_slow_recorder_restore_checks_master_phase_before_first_update(cpp, monkeypatch, altered_step, error):
    calls = _trace_native_runs(cpp, monkeypatch)
    be, net, specs = cpp.CppHybridBackend(), _network(), {"slow": _specs()["slow"]}
    _, snap, _ = be.compile(net).run(1, initial_states=INITIAL, subnet_monitors=specs, return_snapshot=True)
    calls.clear()
    snap["step"] = altered_step
    with pytest.raises((ValueError, RuntimeError), match=error):
        be.compile(net).resume(snap, 10, subnet_monitors=specs)
    assert calls == []


def test_recorder_window_native_restore_validates_all_before_commit(cpp):
    ir = cpp._cpp_hybrid.ir
    be = cpp.CppHybridBackend()
    sim = be.compile(_network())
    sim.run(8, initial_states=INITIAL, subnet_monitors=_specs())
    runner = sim._last_runner
    before_bytes = bytes(runner.snapshot().to_bytes())
    # Mismatched plan_hash checkpoint and truncated bytes are rejected without mutating live runner.
    _, other_snap, _ = be.compile(_network()).run(
        8, initial_states=INITIAL, subnet_monitors={"fast": _specs()["fast"]}, return_snapshot=True,
    )
    with pytest.raises((ValueError, RuntimeError)):
        runner.restore(ir.IrCheckpoint.from_bytes(other_snap["ir_checkpoint"]))
    with pytest.raises((ValueError, RuntimeError)):
        ir.IrCheckpoint.from_bytes(before_bytes[:-10])
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    assert runner.t_abs == 8


@pytest.mark.parametrize("bad_case", ["bad-index", "bad-accum-len", "negative-count", "count-ge-istep"])
def test_recorder_window_native_state_setter_rejects_invalid_inputs_without_committing(cpp, bad_case):
    sim = cpp.CppHybridBackend().compile(_network())
    sim.run(7, initial_states=INITIAL, subnet_monitors=_specs(points=True))
    runner = sim._last_runner
    before_bytes = bytes(runner.snapshot().to_bytes())
    valid_st = runner.export_monitor_window_state(0)
    with pytest.raises((IndexError, ValueError, RuntimeError)):
        if bad_case == "bad-index":
            runner.set_monitor_window_state(99, valid_st)
        elif bad_case == "bad-accum-len":
            runner.set_monitor_window_state(0, np.zeros(1, dtype=np.float64), 1, int(valid_st.m_step))
        elif bad_case == "negative-count":
            runner.set_monitor_window_state(0, valid_st.accum, -1, int(valid_st.m_step))
        else:
            runner.set_monitor_window_state(0, valid_st.accum, 999, int(valid_st.m_step))
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    assert runner.t_abs == 7


def test_recorder_window_native_restore_roundtrips_window_state(cpp):
    ir = cpp._cpp_hybrid.ir
    sim = cpp.CppHybridBackend().compile(_network())
    sim.run(7, initial_states=INITIAL, subnet_monitors=_specs(points=True))
    runner = sim._last_runner
    ckpt_bytes = bytes(runner.snapshot().to_bytes())
    runner.restore(ir.IrCheckpoint.from_bytes(ckpt_bytes))
    assert bytes(runner.snapshot().to_bytes()) == ckpt_bytes


@pytest.mark.parametrize("bad_spec", ["zero-period", "nan-period", "oob-subnet", "oob-voi", "bad-spatial"])
def test_recorder_window_ir_planner_rejects_invalid_specs(cpp, bad_spec):
    ir = cpp._cpp_hybrid.ir
    cc = cpp.CppHybridBackend().compile(_network())
    sp = ir.MonitorSpec(
        kind=ir.MonitorKind.SpatialAverage if bad_spec == "bad-spatial" else ir.MonitorKind.TemporalAverage,
        scope=ir.MonitorScope.Local,
        subnet_idx=1,
        period=2 * (CADENCE[1] * DT),
        voi_indices=[1, 0],
        sample_mode=ir.SampleMode.WindowAverage,
    )
    if bad_spec == "zero-period":
        sp.period = 0.0
    elif bad_spec == "nan-period":
        sp.period = float("nan")
    elif bad_spec == "oob-subnet":
        sp.subnet_idx = 5
    elif bad_spec == "oob-voi":
        sp.voi_indices = [5]
    elif bad_spec == "bad-spatial":
        sp.spatial_rows = 2
        sp.spatial_cols = 2  # subnet 1 has 3 nodes
        sp.spatial_mean = np.ones(4, dtype=np.float32)
    with pytest.raises((IndexError, ValueError)):
        ir.plan_monitors(cc._compiled_net, [sp])


@pytest.mark.parametrize("change,message", [("period", "commensurate with source dt"),
                                           ("spatial", "preconfigured spatial_mean"),
                                           ("disabled", "require native collection")])
def test_recorder_windows_ineligible_requests_do_not_fall_back(cpp, monkeypatch, change, message):
    calls = _trace_native_runs(cpp, monkeypatch)
    be, specs = cpp.CppHybridBackend(), _specs()
    if change == "period":
        specs["slow"][0].period = 3 * DT  # commensurate with master, not its source
    elif change == "spatial":
        del specs["slow"][2].spatial_mean
    elif change == "disabled":
        be.enable_kernel_monitors = False
    with pytest.raises((ValueError, NotImplementedError), match=message):
        be.compile(_network()).run(7, initial_states=INITIAL, subnet_monitors=specs)
    assert calls == []


@pytest.mark.parametrize("period, midpoint", [(1, False), (1, True), (2, True)],
                         ids=["direct-point", "period-one-midpoint", "multi-tick-average"])
def test_recorder_strict_restore_continues_legacy_ctavg(cpp, period, midpoint):
    be, net = cpp.CppHybridBackend(), _network()
    slow = net.subnets[1]
    source_dt = slow.scheme.dt
    spatial = np.array([1.0, 2.0, 4.0])
    # Make the open accumulator observable after restore: coupling ramps on
    # the master grid, and this Recorder's CTAVG sees only slow source ticks.
    pattern = StimuliRegion.from_weights(spatial, Linear(parameters={"a": 1.0, "b": 0.0}))
    slow.stimuli = [Stim(target=slow, stimulus=pattern, target_cvar=np.array([0]))]
    coupling = (monitors.AfferentCouplingTemporalAverage(period=period * source_dt)
                if midpoint else monitors.AfferentCoupling())
    requested = {slow.name: [monitors.TemporalAverage(period=2 * source_dt), coupling]}
    split, stop = 7, 13
    compiled = be.compile(net)
    _, snap, head = compiled.run(split, initial_states=INITIAL, subnet_monitors=requested,
                                 return_snapshot=True)
    assert snap["step"] == split and snap["monitor_sig"]["has_strict_local"] is True
    runner = compiled._last_runner
    assert runner.export_monitor_window_state(0).accum_count == 1
    if period > 1:
        ctavg_st = runner.export_monitor_window_state(1)
        assert int(ctavg_st.m_step) == 3 and int(ctavg_st.accum_count) == 3 % period
        np.testing.assert_array_equal(ctavg_st.accum, 3 * source_dt * spatial)

    _, tail = be.compile(net).resume(snap, stop - split, subnet_monitors=requested)
    _, whole = be.compile(net).run(stop, initial_states=INITIAL, subnet_monitors=requested)
    for (tail_t, tail_x), (head_t, _), (whole_t, whole_x) in zip(
            tail[slow.name], head[slow.name], whole[slow.name]):
        np.testing.assert_array_equal(tail_t, whole_t[head_t.size:])
        np.testing.assert_array_equal(tail_x, whole_x[head_t.size:])

    closes = np.arange(4, 7, period)
    times, values = tail[slow.name][1]
    np.testing.assert_array_equal(times, (closes - (period / 2 if midpoint else 0)) * source_dt)
    mean_coupling = (closes - (period - 1) / 2)[:, None] * source_dt * spatial
    np.testing.assert_array_equal(values, mean_coupling[:, None, :, None])


def test_recorder_legacy_coupling_average_and_neural_only_resume_are_unchanged(cpp):
    be, net = cpp.CppHybridBackend(), _network()
    monitors_by_name = {"slow": [monitors.AfferentCouplingTemporalAverage(period=3 * DT)]}
    _, snap, streams = be.compile(net).run(7, initial_states=INITIAL, return_snapshot=True,
                                         subnet_monitors=monitors_by_name)
    assert snap["monitor_sig"]["has_strict_local"] is False
    assert streams["slow"][0][0].size == 1  # legacy period is rounded
    _, tail = be.compile(net).resume(snap, 4, return_snapshot=True)
    assert tail["step"] == 11 and tail["monitor_sig"]["has_strict_local"] is False


def test_facade_recorder_windows_replace_buffers_and_collect_in_one_pass(cpp, monkeypatch):
    calls = _trace_native_runs(cpp, monkeypatch)
    net = _network()
    specs = _specs()
    for sn in net.subnets:
        sn.monitors = [Recorder(monitor=m) for m in specs[sn.name]]
    sim = Simulator(nets=net, backend="cpp", simulation_length=10.5 * DT)
    assert sim.run(initial_conditions=list(INITIAL)) == []
    assert calls == [11]
    expected_sample_shapes = {}
    for i, sn in enumerate(net.subnets):
        streams = [rec.to_arrays() for rec in sn.monitors]
        _assert_streams(streams, _oracle(i, 11))
        assert all(times.dtype == np.float32 for times, _ in streams)
        expected_sample_shapes[sn.name] = [data.shape[1:] for _, data in streams]
    sim.simulation_length = DT
    assert sim.run(initial_conditions=list(INITIAL)) == []
    assert calls == [11, 1]
    for sn in net.subnets:
        for rec, sample_shape in zip(sn.monitors, expected_sample_shapes[sn.name]):
            assert rec._current_idx == 0 and rec.times is None and rec.samples is None
            assert rec.shape is None
            empty_t, empty_d = rec.to_arrays()
            assert empty_t.shape == (0,) and empty_t.dtype == np.float32
            assert empty_d.shape == (0,) + sample_shape and empty_d.dtype == np.float32
            assert rec.times is None and rec.samples is None and rec.shape is None


@pytest.mark.parametrize("kind", ["average-windows", "local-bw"])
def test_recorder_windows_allow_neural_only_resume_and_clear_kmon_states(cpp, kind):
    be, net = cpp.CppHybridBackend(), _network()
    if kind == "average-windows":
        specs = _specs(points=True)
    else:
        bw = monitors.BalloonWindkessel(
            period=10.0, variables_of_interest=np.array([0]),
            drive_baseline=0.0, drive_scale=0.25,
        )
        specs = {"fast": [bw], "slow": [deepcopy(bw)]}

    _, snap, _ = be.compile(net).run(
        7, initial_states=INITIAL, subnet_monitors=specs, return_snapshot=True,
    )
    assert snap["monitor_sig"]["has_strict_local"] is True

    res_out, res_snap = be.compile(net).resume(snap, 4, return_snapshot=True)
    full_out, full_snap = be.compile(net).run(11, initial_states=INITIAL, return_snapshot=True)
    assert res_snap["step"] == 11
    assert res_snap["monitor_sig"]["has_strict_local"] is False
    np.testing.assert_equal(res_snap["states"], full_snap["states"])
    # Neural continuation output matches resuming from a neural-only snapshot.
    _, neural_snap = be.compile(net).run(7, initial_states=INITIAL, return_snapshot=True)
    neural_res_out = be.compile(net).resume(neural_snap, 4)
    for (t_got, d_got, c_got), (t_exp, d_exp, c_exp) in zip(res_out, neural_res_out):
        np.testing.assert_array_equal(t_got, t_exp)
        np.testing.assert_array_equal(d_got, d_exp)
        np.testing.assert_array_equal(c_got, c_exp)
    assert len(full_out) == 2


@pytest.mark.parametrize("failure,error,match", [
    ("bad-step", ValueError, "integer snapshot master tick"),
    ("bad-rng-mode", ValueError, "Unsupported rng_mode"),
    ("negative-nstep", ValueError, "non-negative integer"),
    ("bool-nstep", ValueError, "non-negative integer"),
    ("missing-bw-monitors", ValueError, "BalloonWindkessel resume requires"),
])
def test_resume_preflight_failures_leave_reused_sim_untouched(cpp, failure, error, match):
    be = cpp.CppHybridBackend()
    net = _network(stochastic=True)
    bw = monitors.BalloonWindkessel(
        period=10.0, variables_of_interest=np.array([0]),
        drive_baseline=0.0, drive_scale=0.25,
    )
    specs = _specs(points=True)

    target = be.compile(net)
    target.run(5, initial_states=INITIAL, monitors=[bw], subnet_monitors=specs, rng_mode="philox")
    runner = target._last_runner
    states_before = [np.asarray(runner.state(i)).copy() for i in range(2)]
    hist_before = [np.asarray(runner.hist_ring(i)).copy() for i in range(2)]
    t_before = runner.t_abs
    ckpt_before = bytes(runner.snapshot().to_bytes())

    _, snap, _ = be.compile(net).run(
        7, initial_states=INITIAL, monitors=[bw], subnet_monitors=specs,
        return_snapshot=True, rng_mode="philox",
    )
    kwargs = dict(monitors=[bw], subnet_monitors=specs, rng_mode="philox")
    nstep = 4
    if failure == "bad-step":
        snap["step"] = 1.5
    elif failure == "bad-rng-mode":
        kwargs["rng_mode"] = "invalid"
    elif failure == "negative-nstep":
        nstep = -1
    elif failure == "bool-nstep":
        nstep = False
    elif failure == "missing-bw-monitors":
        kwargs["monitors"] = None

    with pytest.raises(error, match=match):
        target.resume(snap, nstep, **kwargs)

    assert target._last_runner is runner
    assert runner.t_abs == t_before == 5
    assert bytes(runner.snapshot().to_bytes()) == ckpt_before
    for i in range(2):
        np.testing.assert_array_equal(runner.state(i), states_before[i])
        np.testing.assert_array_equal(runner.hist_ring(i), hist_before[i])
