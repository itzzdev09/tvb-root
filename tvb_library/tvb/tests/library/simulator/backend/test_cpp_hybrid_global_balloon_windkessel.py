"""Global BW gathers canonical regional observations on the master clock."""

from copy import deepcopy

import numpy as np
import pytest

from .balloon_windkessel_reference import solve_averaged_drive
from .test_cpp_hybrid_local_balloon_windkessel import (
    BASELINE, DT, INITIAL, SCALE, SLOPE, _initial, _monitor, _network, _subnet,
)


@pytest.fixture
def cpp():
    return pytest.importorskip("tvb.simulator.backend.cpp_hybrid.backend")


def _sources(cadence=3):
    return _network(_subnet("fast", regions=(2, 0), node_indices=(2, 0)),
                    _subnet("slow", cadence=cadence, regions=(1,), node_indices=(1,)))


def _initials():
    return [_initial((2, 0)), _initial((1,))]


def _reference(ticks, cadence, *, pre_update=False, always_update=False):
    t = np.arange(1, ticks + 1) - int(pre_update)
    slow = t if always_update else (t // cadence) * cadence
    updates = np.stack((t, slow, t), axis=1)
    rows = INITIAL[1, :, 0] + DT * updates * SLOPE[1, :, 0]
    return solve_averaged_drive(rows, neural_dt_ms=DT, hemo_dt_ms=5.0,
                                baseline=BASELINE, gain_per_s2_per_observation=SCALE).windowed_bold(20.0)


@pytest.mark.parametrize("cadence", [1, 3])
def test_global_gather_master_clock_reference_and_continuation(cpp, cadence):
    compiled = cpp.CppHybridBackend().compile(_sources(cadence))
    assert compiled._analysis.dt == DT
    assert [s.k for s in compiled._analysis.subnets] == [1, cadence]
    assert [s.dt for s in compiled._analysis.subnets] == [DT, cadence * DT]
    ticks = 203  # 507.5 ms, including a 7.5 ms incomplete output tail
    whole = compiled.run(ticks, chunk_size=3, monitors=[_monitor()], initial_states=_initials())
    t, x = whole[0][0]
    ref_t, _, ref_x = _reference(ticks, cadence)
    np.testing.assert_array_equal(t, ref_t)
    assert x.shape == (25, 1, 3, 1) and x.dtype == np.float32 and t.dtype == np.float64
    np.testing.assert_allclose(x[:, 0, :, 0], ref_x, rtol=1e-7, atol=1e-10)
    controls = [np.zeros_like(ref_x), _reference(ticks, cadence, pre_update=True)[2]]
    if cadence == 3:
        controls.append(_reference(ticks, cadence, always_update=True)[2])
    for wrong in controls:
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(wrong, ref_x, rtol=1e-7, atol=1e-10)
    first, snap = compiled.run(7, monitors=[_monitor()], initial_states=_initials(), return_snapshot=True)
    assert snap["step"] == 7
    assert isinstance(snap["ir_checkpoint"], bytes) and len(snap["ir_checkpoint"]) > 0
    assert snap["monitor_sig"]["has_strict_global_bw"] is True
    rest = cpp.CppHybridBackend().compile(_sources(cadence)).resume(snap, ticks - 7, monitors=[_monitor()])
    np.testing.assert_array_equal(np.concatenate((first[0][0][0], rest[0][0][0])), t)
    np.testing.assert_array_equal(np.concatenate((first[0][0][1], rest[0][0][1])), x)
    fresh = compiled.run(ticks, monitors=[_monitor()], initial_states=_initials())
    np.testing.assert_array_equal(fresh[0][0][1], x)


def test_global_gather_restore_rejects_changed_mapping(cpp):
    be = cpp.CppHybridBackend()
    _, snap = be.compile(_sources()).run(7, monitors=[_monitor()], initial_states=_initials(), return_snapshot=True)
    changed = _network(_subnet("fast", regions=(2, 0), node_indices=(0, 2)),
                       _subnet("slow", cadence=3, regions=(1,), node_indices=(1,)))
    with pytest.raises((ValueError, RuntimeError), match="compatible|mismatch"):
        be.compile(changed).resume(deepcopy(snap), 1, monitors=[_monitor()])


def test_global_gather_rejects_overlapping_mapping(cpp):
    net = _network(_subnet("fast", regions=(2, 0), node_indices=(2, 0)),
                   _subnet("slow", cadence=3, regions=(1,), node_indices=(0,)))
    with pytest.raises((ValueError, RuntimeError), match="disjoint|indices|gather"):
        cpp.CppHybridBackend().compile(net).run(1, monitors=[_monitor()], initial_states=_initials())


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_native_global_bw_independent_lanes_and_restore(cpp, width):
    be = cpp.CppHybridBackend()
    net = _network(_subnet("regions", regions=(0, 1, 2), node_indices=(2, 0, 1)))
    lane_offsets = np.arange(1, width + 1, dtype=np.float32) / 32.0
    ic_wide = np.ascontiguousarray(
        INITIAL.astype(np.float32)[..., None] + lane_offsets[None, None, None, :],
        dtype=np.float32,
    )
    assert ic_wide.shape == (2, 3, 1, width)

    compiled = be.compile(net, width=width)
    head, snap = compiled.run(
        7, monitors=[_monitor()], initial_states=[ic_wide], return_snapshot=True,
    )
    assert snap["step"] == 7 and snap["width"] == width

    # Corrupted checkpoint on last lane must be rejected atomically without stepping.
    bad_snap = deepcopy(snap)
    if width > 1:
        bad_snap["ir_checkpoints"][-1] = bad_snap["ir_checkpoints"][-1][:-8]
    else:
        bad_snap["ir_checkpoint"] = bad_snap["ir_checkpoint"][:-8]
    with pytest.raises(ValueError, match="Corrupted snapshot"):
        be.compile(net, width=width).resume(bad_snap, 17, monitors=[_monitor()])

    tail = be.compile(net, width=width).resume(deepcopy(snap), 17, monitors=[_monitor()])
    result_t = np.concatenate((head[0][0][0], tail[0][0][0]))
    result_x = np.concatenate((head[0][0][1], tail[0][0][1]), axis=0)
    assert result_x.shape == (3, 1, 3, width)
    for lane in range(width):
        single = be.compile(net, width=1).run(
            24, monitors=[_monitor()], initial_states=[ic_wide[..., lane:lane + 1]],
        )[0][0]
        np.testing.assert_array_equal(result_t, single[0])
        np.testing.assert_array_equal(result_x[..., lane], single[1][..., 0])
    if width > 1:
        assert len({result_x[:, 0, 0, lane].tobytes() for lane in range(width)}) == width


def test_global_source_permutation_and_local_matching_drives(cpp):
    be = cpp.CppHybridBackend()
    net = _sources(cadence=1)
    out, local = be.run_network(net, 24, monitors=[_monitor()], initial_states=_initials(),
                                subnet_monitors={"fast": [_monitor()], "slow": [_monitor()]})
    t, global_data = out[0][0]
    for name, indices in (("fast", (2, 0)), ("slow", (1,))):
        lt, ld = local[name][0]
        np.testing.assert_array_equal(t, lt)
        np.testing.assert_array_equal(global_data[:, :, indices, :], ld)
    reverse = _network(_subnet("slow", regions=(1,), node_indices=(1,)),
                       _subnet("fast", regions=(2, 0), node_indices=(2, 0)))
    permuted = be.run_network(reverse, 24, monitors=[_monitor()], initial_states=_initials()[::-1])
    np.testing.assert_array_equal(permuted[0][0][0], t)
    np.testing.assert_array_equal(permuted[0][0][1], global_data)


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_global_public_broadcast_lanes(cpp, width):
    be = cpp.CppHybridBackend()
    result = be.compile(_sources(), width=width).run(16, monitors=[_monitor()], initial_states=_initials())
    baseline = be.compile(_sources()).run(16, monitors=[_monitor()], initial_states=_initials())
    for lane in range(width):
        np.testing.assert_array_equal(result[0][0][1][..., lane], baseline[0][0][1][..., 0])


def _mixed_wide_ics(width):
    lane = np.arange(1, width + 1, dtype=np.float32)
    ic_fast = np.broadcast_to(_initial((2, 0)).astype(np.float32)[..., None], (2, 2, 1, width)).copy()
    ic_slow = np.broadcast_to(_initial((1,)).astype(np.float32)[..., None], (2, 1, 1, width)).copy()
    ic_fast[1, 0, 0, :] += lane / 16.0
    ic_fast[1, 1, 0, :] -= lane / 32.0
    ic_slow[1, 0, 0, :] += (lane + 1.0) / 24.0
    return [np.ascontiguousarray(ic_fast), np.ascontiguousarray(ic_slow)]


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_native_mixed_gather_distinct_source_region_lanes(cpp, width):
    be = cpp.CppHybridBackend()
    ics = _mixed_wide_ics(width)
    actual = be.compile(_sources(cadence=3), width=width).run(
        24, monitors=[_monitor()], initial_states=ics,
    )[0][0]
    assert actual[1].shape == (3, 1, 3, width)
    for lane in range(width):
        lane_ics = [np.ascontiguousarray(a[..., lane:lane + 1]) for a in ics]
        expected = be.compile(_sources(cadence=3), width=1).run(
            24, monitors=[_monitor()], initial_states=lane_ics,
        )[0][0]
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1][..., lane], expected[1][..., 0])
    reverse_net = _network(
        _subnet("slow", cadence=3, regions=(1,), node_indices=(1,)),
        _subnet("fast", regions=(2, 0), node_indices=(2, 0)),
    )
    reverse_out = be.compile(reverse_net, width=width).run(
        24, monitors=[_monitor()], initial_states=ics[::-1],
    )[0][0]
    np.testing.assert_array_equal(reverse_out[0], actual[0])
    np.testing.assert_array_equal(reverse_out[1], actual[1])
    perm = np.arange(width)[::-1]
    permuted_out = be.compile(_sources(cadence=3), width=width).run(
        24, monitors=[_monitor()], initial_states=[np.ascontiguousarray(a[..., perm]) for a in ics],
    )[0][0]
    np.testing.assert_array_equal(permuted_out[1], actual[1][..., perm])


def test_native_global_wide_last_lane_close_is_atomic(cpp):
    from tvb.simulator.backend.cpp_hybrid import ir_adapters as _ir_adapters

    ir = cpp._cpp_hybrid.ir
    ns_spec, mon_specs = _ir_adapters.lower_hybrid_network(
        _sources(cadence=3),
        monitors=[_monitor()],
        profile=ir.ScientificProfile.HybridLegacy,
        nstep=12,
    )
    # Inject an overflowing pulse on fast local node 0 (canonical region 2) on tick 12
    # so ticks 1..8 emit 1 valid BOLD row, ticks 9..11 stay open, and tick 12 fails BW.
    pulse = np.zeros((1, 12), dtype=np.float32)
    pulse[0, 11] = 1e38
    stim = ir.StimSpec(
        target=ir.StimTarget.StateDerivative,
        target_indices=[0, 1],
        spatial_weights=np.array([1.0, 0.0], dtype=np.float32),
        discrete_temporal=pulse.ravel(),
        continuous_time=False,
        use_analytic_temporal=False,
    )
    sn_list = list(ns_spec.subnets)
    sn_list[0].stimuli = [stim]
    ns_spec.subnets = sn_list
    cnet = ir.compile_network(ns_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)

    runner = ir.IrRunner(cnet, mplan)
    prefix = ir.IrRunner(cnet, mplan)
    for r in (runner, prefix):
        for si, x0 in enumerate(_initials()):
            r.set_initial_state(si, np.ascontiguousarray(x0, dtype=np.float32))

    prefix.advance(11)
    with pytest.raises(RuntimeError, match="invalid calibrated drive or RK4 domain failure"):
        runner.advance(12)
    assert runner.t_abs == prefix.t_abs == 11
    assert runner.has_terminal_error() is True
    actual, expected = runner.drain(), prefix.drain()
    assert len(actual[0][0]) == 1
    np.testing.assert_array_equal(actual[0][0], expected[0][0])
    np.testing.assert_array_equal(actual[0][1], expected[0][1])


def test_native_global_mixed_identity_and_all_set_rejection(cpp):
    from tvb.simulator.backend.cpp_hybrid import ir_adapters as _ir_adapters

    ir = cpp._cpp_hybrid.ir

    def _build_runner(net, mons):
        ns_spec, mon_specs = _ir_adapters.lower_hybrid_network(
            net, monitors=mons, profile=ir.ScientificProfile.HybridLegacy,
        )
        cnet = ir.compile_network(ns_spec)
        mplan = ir.plan_monitors(cnet, mon_specs)
        r = ir.IrRunner(cnet, mplan)
        for si, x0 in enumerate(_initials()):
            r.set_initial_state(si, np.ascontiguousarray(x0, dtype=np.float32))
        return r

    mons = [_monitor(), _monitor(period=30.0)]
    runner = _build_runner(_sources(cadence=3), mons)
    runner.advance(7)
    before_bytes = bytes(runner.snapshot().to_bytes())

    alt_cases = [
        ("mapping", _network(_subnet("fast", regions=(2, 0), node_indices=(0, 2)),
                             _subnet("slow", cadence=3, regions=(1,), node_indices=(1,))), mons),
        ("cadence", _sources(cadence=2), mons),
        ("observations", _network(_subnet("fast", regions=(2, 0), node_indices=(2, 0), voi_order=("V", "W")),
                                  _subnet("slow", cadence=3, regions=(1,), node_indices=(1,), voi_order=("V", "W"))), mons),
        ("sibling", _sources(cadence=3), [_monitor()]),
    ]
    for _label, alt_net, alt_mons in alt_cases:
        alt_r = _build_runner(alt_net, alt_mons)
        alt_r.advance(7)
        bad_ckpt = alt_r.snapshot()
        with pytest.raises((ValueError, RuntimeError)):
            runner.restore(bad_ckpt)
        assert bytes(runner.snapshot().to_bytes()) == before_bytes
        assert runner.t_abs == 7


def test_mixed_global_local_and_average_continue_together(cpp):
    from tvb.simulator import monitors

    be = cpp.CppHybridBackend()
    global_monitors = [_monitor(), monitors.TemporalAverage(period=20.0)]
    local = {"fast": [_monitor()]}
    compiled = be.compile(_sources())
    whole, local_whole = compiled.run(35, monitors=global_monitors,
                                      subnet_monitors=local, initial_states=_initials())
    head, snapshot, local_head = compiled.run(7, monitors=global_monitors,
                                              subnet_monitors=local, initial_states=_initials(),
                                              return_snapshot=True)
    tail, local_tail = be.compile(_sources()).resume(snapshot, 28, monitors=global_monitors,
                                                     subnet_monitors=local)
    for i in range(2):
        for a, b, expected in zip(head[i][0], tail[i][0], whole[i][0]):
            np.testing.assert_array_equal(np.concatenate((a, b)), expected)
    for a, b, expected in zip(local_head["fast"][0], local_tail["fast"][0], local_whole["fast"][0]):
        np.testing.assert_array_equal(np.concatenate((a, b)), expected)


def test_rejected_global_restore_keeps_pending_outputs(cpp):
    from tvb.simulator.backend.cpp_hybrid import ir_adapters as _ir_adapters

    ir = cpp._cpp_hybrid.ir
    ns_spec, mon_specs = _ir_adapters.lower_hybrid_network(
        _sources(cadence=3), monitors=[_monitor()], profile=ir.ScientificProfile.HybridLegacy,
    )
    cnet = ir.compile_network(ns_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)
    other_plan = ir.plan_monitors(cnet, [])

    runner = ir.IrRunner(cnet, mplan)
    control = ir.IrRunner(cnet, mplan)
    for r in (runner, control):
        for si, x0 in enumerate(_initials()):
            r.set_initial_state(si, np.ascontiguousarray(x0, dtype=np.float32))
        r.advance(15)

    before_bytes = bytes(runner.snapshot().to_bytes())
    other = ir.IrRunner(cnet, other_plan)
    other.advance(15)
    with pytest.raises((ValueError, RuntimeError)):
        runner.restore(other.snapshot())
    assert bytes(runner.snapshot().to_bytes()) == before_bytes
    output, expected = runner.drain(), control.drain()
    assert len(output[0][0]) > 0
    np.testing.assert_array_equal(output[0][0], expected[0][0])
    np.testing.assert_array_equal(output[0][1], expected[0][1])


@pytest.mark.parametrize("dt,ticks,split", [
    (0.1, 450, 313),
    (float(np.float32(0.1)), 450, 313),
    (10.0 / 3.0, 17, 10),
], ids=["decimal-0.1", "binary32-0.1", "third-10"])
@pytest.mark.parametrize("cadence", [1, 3], ids=["co-clock", "mixed-rate"])
def test_global_gather_binary32_rounded_dt_snapshots_and_resume(cpp, dt, ticks, split, cadence):
    def make_net():
        return _network(_subnet("fast", master_dt=dt, regions=(2, 0), node_indices=(2, 0)),
                        _subnet("slow", cadence=cadence, master_dt=dt, regions=(1,), node_indices=(1,)))

    be = cpp.CppHybridBackend()
    compiled = be.compile(make_net())
    whole = compiled.run(ticks, chunk_size=3, monitors=[_monitor()], initial_states=_initials())
    t, x = whole[0][0]
    assert t.size == 2 and x.shape == (2, 1, 3, 1)

    head, snap = compiled.run(split, monitors=[_monitor()], initial_states=_initials(), return_snapshot=True)
    tail = be.compile(make_net()).resume(snap, ticks - split, monitors=[_monitor()])
    np.testing.assert_array_equal(np.concatenate((head[0][0][0], tail[0][0][0])), t)
    np.testing.assert_array_equal(np.concatenate((head[0][0][1], tail[0][0][1])), x)

    # Verify against float64 hemodynamic oracle driven by the float32 neural trajectory.
    neural_dt = 10.0 / round(10.0 / dt)
    state = INITIAL[1, :, 0].astype(np.float32).copy()
    step_fast = np.float32(dt) * SLOPE[1, :, 0].astype(np.float32)
    step_slow = np.float32(cadence * dt) * SLOPE[1, :, 0].astype(np.float32)
    rows = np.empty((ticks, 3), dtype=np.float64)
    for k in range(ticks):
        state[[0, 2]] += step_fast[[0, 2]]
        if (k + 1) % cadence == 0:
            state[1] += step_slow[1]
        rows[k] = state
    ref_t, _, ref_x = solve_averaged_drive(
        rows, neural_dt_ms=neural_dt, hemo_dt_ms=5.0,
        baseline=BASELINE, gain_per_s2_per_observation=SCALE,
    ).windowed_bold(20.0)
    np.testing.assert_array_equal(t, ref_t)
    np.testing.assert_allclose(x[:, 0, :, 0], ref_x, rtol=1e-7, atol=1e-10)
