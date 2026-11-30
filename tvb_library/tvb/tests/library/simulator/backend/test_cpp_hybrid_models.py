# -*- coding: utf-8 -*-
"""Model parity tests: every supported TVB model class must produce matching
trajectories in CppHybridBackend and pure-Python NetworkSet.step.

Runs each model as a single 3-node subnetwork (Heun, deterministic) with no
projections from deterministic interior states, comparing observed trajectories
at float32 tolerance. CerebellarMF flag variants and ZerlautAdaptationSecondOrder
dC_ei covariance terms are also tested directly against Python.
"""

import numpy as np
import pytest

from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.hybrid.network import NetworkSet
from tvb.simulator.hybrid.subnetwork import Subnetwork
from tvb.simulator.models import ModelsEnum
from tvb.simulator.backend.cpp_hybrid.backend import CppHybridBackend
from .test_cpp_hybrid_m2b_models import _make_interior_state
from .test_cpp_hybrid_parity import _run_python_network

DT = 0.01
NSTEP = 30


def _model_instances():
    out = []
    for entry in ModelsEnum:
        if entry == ModelsEnum.BASE_MODEL:
            continue
        cls = entry.get_class()
        try:
            m = cls()
            m.configure()
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"cannot configure {cls.__name__}") from exc
        out.append(m)
    return out


def _build_single_subnet(model):
    m2 = type(model)()
    try:
        pnames = list(model.parameter_names)
    except AttributeError:
        from tvb.simulator.backend.cpp_hybrid.backend import _MODEL_PARM_NAMES
        pnames = list(_MODEL_PARM_NAMES.get(type(model).__name__, []))
    for k in pnames:
        if ":" in k:
            continue
        setattr(m2, k, getattr(model, k))
    m2.configure()
    scheme = HeunDeterministic(dt=DT)
    sn = Subnetwork(name="S", model=m2, scheme=scheme, nnodes=3)
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()
    return ns


@pytest.mark.parametrize("model", _model_instances(),
                         ids=lambda m: type(m).__name__)
def test_model_parity(model):
    name = type(model).__name__
    x0 = _make_interior_state(model, 3)

    py_out = _run_python_network(
        _build_single_subnet(model), NSTEP, initial_states=[x0.copy()]
    )
    cpp_out = CppHybridBackend().run_network(
        _build_single_subnet(model), NSTEP, initial_states=[x0.copy()]
    )
    assert len(cpp_out) == len(py_out) == 1
    (t_py, d_py, _), (t_cp, d_cp, _) = py_out[0], cpp_out[0]
    assert d_cp.shape == d_py.shape, (name, d_cp.shape, d_py.shape)
    assert np.all(np.isfinite(d_py)), f"model {name} Python trajectory non-finite"
    assert np.all(np.isfinite(d_cp)), f"model {name} C++ trajectory non-finite"
    atol = 1e-3 if name in ("CerebellarMF", "KIonEx", "JansenRit", "ZetterbergJansen") else 2e-4
    np.testing.assert_allclose(
        d_cp, d_py, rtol=2e-3, atol=atol,
        err_msg=f"model {name} trajectory mismatch",
    )


def _cerebellarMF_with(**overrides):
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    m = CerebellarMF()
    for k, v in overrides.items():
        setattr(m, k, v)
    m.configure()
    return m


@pytest.mark.parametrize("overrides", [
    {},
    {"use_legacy_goc_e_e": np.array([True])},
    {"add_noise_mli_pc": np.array([True])},
    {"use_legacy_goc_e_e": np.array([True]),
     "add_noise_mli_pc": np.array([True])},
])
def test_cerebellar_mf_flags(overrides):
    """CerebellarMF legacy/noise-flag variants match pure-Python NetworkSet."""
    m = _cerebellarMF_with(**overrides)
    x0 = _make_interior_state(m, 3)
    py_out = _run_python_network(
        _build_single_subnet(m), NSTEP, initial_states=[x0.copy()]
    )
    cpp_out = CppHybridBackend().run_network(
        _build_single_subnet(_cerebellarMF_with(**overrides)), NSTEP,
        initial_states=[x0.copy()],
    )
    for (_, d_py, _), (_, d_cp, _) in zip(py_out, cpp_out):
        np.testing.assert_allclose(d_cp, d_py, rtol=2e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# ZerlautAdaptationSecondOrder: the hand-written C++ kernel must carry the
# corrected dC_ei equation (upstream tvb-root#800 / Carlu et al. 2020 Eq. 17).
# Compared directly against the Python model's own dfun with nonzero unequal
# covariances, where the corrected and stale term orders differ.
# ---------------------------------------------------------------------------

def _zerlaut_heun_reference(model, x0, dt, nstep):
    """Pure-Python Heun mirroring the C++ kernel (no coupling): k1 at the
    state, x1 = x + dt*k1 clamped to the model boundaries, k2 at x1,
    x += dt/2*(k1+k2) clamped again."""
    lo = {}
    for k, name in enumerate(model.state_variables):
        b = (model.state_variable_boundaries or {}).get(name)
        if b is not None and b[0] is not None:
            lo[k] = float(b[0])

    def clamp(v):
        for k, lo_v in lo.items():
            v[k] = np.maximum(v[k], lo_v)
        return v

    zero_c = np.zeros((len(model.cvar),) + np.asarray(x0).shape[1:])
    x = np.array(x0, dtype=np.float64)

    def dfun(state):
        return np.stack([np.asarray(a, dtype=np.float64)
                         for a in model.dfun(state, zero_c, 0.0)])

    for _ in range(nstep):
        k1 = dfun(x)
        x1 = clamp(x + dt * k1)
        k2 = dfun(x1)
        x = clamp(x + dt * 0.5 * (k1 + k2))
    return x


@pytest.mark.parametrize("e0", [0.05, 0.1])
def test_zerlaut_second_order_matches_python_dfun(e0):
    from tvb.simulator.models.zerlaut import ZerlautAdaptationSecondOrder

    m = ZerlautAdaptationSecondOrder()
    m.configure()
    # nonzero, UNEQUAL covariances: the corrected and stale dC_ei term
    # orders differ by (C_ee - C_ei)*(dfe_TF_i - dfe_TF_e)
    # + (C_ii - C_ei)*(dfi_TF_e - dfi_TF_i), which vanishes when the
    # covariances are equal — equal values would make the test blind
    x0 = np.zeros((len(m.state_variables), 3, 1))
    x0[0] = 0.01        # E (working regime)
    x0[1] = 0.01        # I
    x0[2] = 0.3         # C_ee
    x0[3] = 0.05        # C_ei
    x0[4] = 0.5         # C_ii
    x0[5] = 50.0        # W_e
    sn = Subnetwork(name="S", model=m, scheme=HeunDeterministic(dt=DT),
                    nnodes=3)
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()

    nstep = 300
    cpp_cn = CppHybridBackend().compile(ns)
    _, snap_cpp = cpp_cn.run(nstep, initial_states=[x0.copy()],
                             return_snapshot=True)

    ref = _zerlaut_heun_reference(
        ZerlautAdaptationSecondOrder(), x0, DT, nstep)

    state = np.asarray(snap_cpp["states"][0], dtype=np.float64).reshape(
        len(ref), ref.shape[1], ref.shape[2])
    # the corrected term order is a dC_ei property: C_ei is the sensitive
    # state; E follows through the 0.5*C_ei*d2f feedback
    np.testing.assert_allclose(
        state[3], ref[3], rtol=1e-4, atol=1e-6,
        err_msg="ZerlautAdaptationSecondOrder C_ei (cpp backend) "
                "diverged from the corrected Python dfun")
    np.testing.assert_allclose(
        state[0], ref[0], rtol=5e-3, atol=1e-6,
        err_msg="ZerlautAdaptationSecondOrder E (cpp backend) "
                "diverged from the corrected Python dfun")
