# -*- coding: utf-8 -*-
"""Parity tests: CppHybridBackend vs pure-Python NetworkSet.step on real NetworkSets."""

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.integrators import HeunDeterministic, EulerDeterministic
from tvb.simulator.hybrid.network import NetworkSet
from tvb.simulator.hybrid.subnetwork import Subnetwork
from tvb.simulator.hybrid.inter_projection import InterProjection
from tvb.simulator.hybrid.coupling import Linear
from tvb.simulator.backend.cpp_hybrid.backend import CppHybridBackend

DT = 0.01


def _mpr_subnetwork(name, n_nodes, integrator_cls=HeunDeterministic):
    model = MontbrioPazoRoxin()
    model.configure()
    scheme = integrator_cls(dt=DT)
    sn = Subnetwork(name=name, model=model, scheme=scheme, nnodes=n_nodes)
    sn.configure()
    return sn


def _projection(src, tgt, n_src, n_tgt, density=0.5, seed=42, scale=1.5):
    rng = np.random.RandomState(seed)
    W = np.zeros((n_tgt, n_src), np.float32)  # rows = targets
    for i in range(n_tgt):
        for j in range(n_src):
            if i != j and rng.rand() < density:
                W[i, j] = rng.rand()
    lengths = W * 10.0
    proj = InterProjection(
        source=src,
        target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W),
        lengths=sp.csr_matrix(lengths),
        cfun=Linear(),
        scale=scale,
        cv=1.0,
        dt=DT,
    )
    return proj


def _network_set(nA=3, nB=4, coupled=True, integrator_cls=HeunDeterministic):
    A = _mpr_subnetwork("A", nA, integrator_cls)
    B = _mpr_subnetwork("B", nB, integrator_cls)
    projections = []
    if coupled:
        projections.append(_projection(A, B, nA, nB))
    ns = NetworkSet(subnets=[A, B], projections=projections)
    ns.configure()
    return ns


def _run_python_network(ns, nstep, initial_states=None):
    """Run pure-Python NetworkSet.step loop returning per-subnet (times, obs, c)."""
    x = ns.zero_states(
        initial_states=[ic.copy() for ic in initial_states]
        if initial_states is not None else None
    )
    ns.init_projection_buffers(x)
    dt0 = float(ns.subnets[0].scheme.dt)
    times = np.arange(1, nstep + 1, dtype=np.float64) * dt0
    obs_lists = [[] for _ in ns.subnets]
    c_lists = [[] for _ in ns.subnets]
    for step in range(1, nstep + 1):
        cs = ns.cfun(step, x)
        for i, (sn, xi, ci) in enumerate(zip(ns.subnets, x, cs)):
            internal_c = sn.cfun(step, xi)
            for stim in sn.stimuli:
                internal_c[stim.target_cvar] += stim.get_coupling(step)
            c_lists[i].append((ci + internal_c).copy())
        x = ns.step(step, x)
        for i, (sn, xi) in enumerate(zip(ns.subnets, x)):
            obs_lists[i].append(sn.model.observe(np.asarray(xi)).sum(axis=-1)[..., None])
    return [
        (times.copy(), np.stack(obs_lists[i], axis=0), np.stack(c_lists[i], axis=0))
        for i in range(len(ns.subnets))
    ]


@pytest.mark.parametrize("integrator_cls", [HeunDeterministic, EulerDeterministic])
@pytest.mark.parametrize("coupled", [True, False])
def test_cpp_matches_python_single(integrator_cls, coupled):
    nstep = 40
    ns_py = _network_set(coupled=coupled, integrator_cls=integrator_cls)
    py_out = _run_python_network(ns_py, nstep)

    ns_cpp = _network_set(coupled=coupled, integrator_cls=integrator_cls)
    cpp_out = CppHybridBackend().run_network(ns_cpp, nstep)

    assert len(cpp_out) == len(py_out)
    for (t_py, d_py, c_py), (t_cp, d_cp, c_cp) in zip(py_out, cpp_out):
        assert d_cp.shape == d_py.shape, (d_cp.shape, d_py.shape)
        assert c_cp.shape == c_py.shape, (c_cp.shape, c_py.shape)
        np.testing.assert_allclose(t_cp, t_py, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(d_cp, d_py, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(c_cp, c_py, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("integrator_cls", [HeunDeterministic, EulerDeterministic])
def test_cpp_snapshot_resume_matches_continuous(integrator_cls):
    nstep, split = 40, 17
    cont = CppHybridBackend().compile(
        _network_set(coupled=True, integrator_cls=integrator_cls)
    ).run(nstep)

    sim = CppHybridBackend().compile(
        _network_set(coupled=True, integrator_cls=integrator_cls)
    )
    part1, snap = sim.run(split, return_snapshot=True)
    part2 = sim.resume(snap, nstep - split)

    for (t_c, d_c, c_c), (t1, d1, c1), (t2, d2, c2) in zip(cont, part1, part2):
        np.testing.assert_allclose(np.concatenate([t1, t2]), t_c, rtol=0, atol=0)
        np.testing.assert_allclose(np.concatenate([d1, d2], axis=0), d_c, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.concatenate([c1, c2], axis=0), c_c, rtol=1e-6, atol=1e-6)
