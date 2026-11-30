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

"""Milestone M3a complete single-runner verification suite for ``cpp_hybrid`` v2.

Covers all M3a exit gates:
1. All 17 ``tvb.datatypes.equations`` classes lowered into typed ``ir.EquationSpec``.
2. 3-Level RNG Acceptance Suite:
   - Level 1: Bit-for-bit ``NumPyMT19937`` white & coloured OU parity on odd draw
     counts ``(1, 3, 1)``, split calls, ``configure_coloured`` initial ``_eta``,
     and subsequent ``random_stream.normal()`` draws after handback.
   - Level 2: ``EulerStochastic``, ``HeunStochastic``, ``IdentityStochastic`` with
     ``Additive`` (per-node ``nsig``) and ``Multiplicative`` (``Linear`` / ``Sigmoid``
     ``b(x)``), both white and coloured OU, against classic Python ``Simulator``.
   - Level 3: ``Philox4x32`` vs ``NumPyMT19937`` stationary mean/variance equivalence
     on a damped linear OU SDE, plus bitwise multi-rate invariance (``K_fast=1, K_slow=4``).
3. Complete Integrator Contract Suite:
   - ``RungeKutta4thOrderDeterministic`` with active ``StateDerivative`` stimulus
     (applied ONLY at final assembly, never in intermediate stages).
   - ``Identity`` and ``IdentityStochastic`` with active stimulus (no ``dt`` factor).
4. Complete Policy Monitor Suite:
   - ``AfferentCoupling`` and ``AfferentCouplingTemporalAverage`` (classic ``post_step=True``
     + first-window zero-init phase vs hybrid ``post_step=False``).
   - ``Projection``, ``EEG`` (``ref_vec``, non-finite/unusable sensor row, ``obsnoise``,
     ``classic_truncate_period``), ``MEG``, ``iEEG``, and ``SpatialAverage``.
   - ``Bold`` (``FirstOrderVolterra`` & ``Gamma`` HRFs, 4 ms interim stock, endpoint
     timestamps) and surface ``BoldRegionROI`` (single VOI selection, no double-indexing).
   - ``BalloonWindkessel`` via ``IrRunner`` vs ``CppHybridBackend`` & float64 oracle.
5. Streaming, Cancellation, Atomic Checkpoint v2 & Stochastic H5 Round-Trip:
   - One-shot ``run()``, bounded ``stream_classic_slice`` (early break syncing
     authoritative ``sim`` state), ``progress_cb`` returning ``False`` and raising
     ``RuntimeError`` at step 5 with exact committed ``t_abs == 5``.
   - Full-state ``IrCheckpoint`` v2 byte round-trip (``NumPyMT19937`` + coloured OU +
     ``Bold`` + ``BalloonWindkessel`` + ``EEG(obsnoise)``) and atomic rejection on
     truncation / corruption / hash mismatch.
   - Delayed stochastic ``HeunStochastic`` + ``TemporalAverage`` split mid-window
     HDF5 write -> reload -> continue round-trip matching unsplit IR bitwise and
     classic Python ``Simulator`` tightly.
"""

from __future__ import annotations

import contextlib
import json

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.cortex import Cortex
from tvb.datatypes.local_connectivity import LocalConnectivity
from tvb.datatypes.projections import (
    ProjectionSurfaceEEG,
    ProjectionSurfaceMEG,
    ProjectionSurfaceSEEG,
)
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsEEG, SensorsInternal, SensorsMEG
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.hybrid import NetworkSet, Subnetwork
from tvb.simulator.hybrid import coupling as hybrid_coupling
from tvb.simulator.hybrid.intra_projection import IntraProjection
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp_hybrid = pytest.importorskip("tvb.simulator.backend.cpp_hybrid._cpp_hybrid")
if not hasattr(_cpp_hybrid, "ir"):
    pytest.skip(
        "_cpp_hybrid.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp_hybrid.ir

if not hasattr(ir, "NoiseSpec") or not hasattr(ir, "EquationSpec"):
    pytest.skip(
        "_cpp_hybrid.ir M3a extensions not available in this build",
        allow_module_level=True,
    )

from tvb.simulator.backend.cpp_hybrid.backend import CppHybridBackend
from tvb.simulator.backend.cpp_hybrid.ir_adapters import (
    _lower_equation,
    lower_classic_simulator,
    lower_hybrid_network,
    run_classic_slice,
    run_hybrid_slice,
    stream_classic_slice,
)
from .balloon_windkessel_reference import solve_averaged_drive


# ---------------------------------------------------------------------------
# Shared deterministic test fixtures & helpers
# ---------------------------------------------------------------------------

DT = 0.0625
PERIOD = 8 * DT  # 0.5 ms => istep = 8

ASYM_WEIGHTS_3 = np.array(
    [
        [0.125, 0.75, 0.25],
        [0.5, 0.0625, 0.375],
        [0.875, 0.25, 0.1875],
    ],
    dtype=np.float64,
)
DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 4.0],
        [3.0, 0.0, 6.0],
        [5.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)

# 5-ROI synthetic surface (6 cortical vertices + 2 unmapped subcortical ROIs).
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
        [0.0, 1.0, 2.0, 1.0, 3.0],
        [2.0, 0.0, 1.0, 2.0, 1.0],
        [1.0, 2.0, 0.0, 1.0, 2.0],
        [1.0, 3.0, 1.0, 0.0, 2.0],
        [2.0, 1.0, 2.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
SURF_LOCAL_DENSE_6 = np.array(
    [
        [0.0, 0.30, 0.10, 0.0, 0.08, 0.0],
        [0.20, 0.0, 0.0, 0.35, 0.0, 0.12],
        [0.25, 0.10, 0.0, 0.28, 0.15, 0.0],
        [0.0, 0.15, 0.40, 0.0, 0.0, 0.20],
        [0.14, 0.0, 0.25, 0.0, 0.0, 0.32],
        [0.08, 0.28, 0.0, 0.16, 0.22, 0.0],
    ],
    dtype=np.float64,
)
SURF_VERTEX_RM = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)


def _make_connectivity(
    weights=ASYM_WEIGHTS_3,
    delay_steps=DELAY_STEPS_3,
    dt: float = DT,
    speed: float = 1.0,
) -> Connectivity:
    w = np.asarray(weights, dtype=np.float64).copy()
    d = np.asarray(delay_steps, dtype=np.float64).copy()
    n = int(w.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    centres = np.stack(
        [np.cos(angles), np.sin(angles), np.linspace(0.0, 1.0, n)], axis=1
    )
    orientations = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (n, 1))
    conn = Connectivity(
        weights=w,
        tract_lengths=d * float(speed) * float(dt),
        speed=np.array([float(speed)]),
        centres=centres,
        orientations=orientations,
        cortical=np.ones(n, dtype=bool),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    return conn


def _make_synthetic_cortex(conn: Connectivity, coupling_strength: float = 0.25) -> Cortex:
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
    return Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([float(coupling_strength)], dtype=np.float64),
    )


def _assert_mt_state_equal(st_a, st_b, msg: str = "") -> None:
    """Assert two ``np.random.RandomState.get_state()`` 5-tuples match bit-for-bit."""
    assert st_a[0] == st_b[0] == "MT19937", msg
    np.testing.assert_array_equal(st_a[1], st_b[1], err_msg=f"{msg} key mismatch")
    assert int(st_a[2]) == int(st_b[2]), f"{msg} pos mismatch: {st_a[2]} != {st_b[2]}"
    assert int(st_a[3]) == int(st_b[3]), f"{msg} has_gauss mismatch: {st_a[3]} != {st_b[3]}"
    assert float(st_a[4]) == float(st_b[4]), (
        f"{msg} cached_gauss mismatch: {st_a[4]!r} != {st_b[4]!r}"
    )


def _make_ramp_ic(horizon: int, n_svar: int, n_nodes: int, n_modes: int = 1) -> np.ndarray:
    ic = np.zeros((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    base_nodes = np.linspace(-0.4, 0.65, n_nodes)
    for t in range(horizon):
        for sv in range(n_svar):
            for m in range(n_modes):
                ic[t, sv, :, m] = base_nodes + 0.08 * t - 0.15 * sv + 0.05 * m
    return ic


# ---------------------------------------------------------------------------
# Gate 0: All 17 tvb.datatypes.equations classes lowered to ir.EquationSpec
# ---------------------------------------------------------------------------


def test_lower_equation_all_17_classes():
    cases = [
        (equations.Linear(parameters={"a": 2.5, "b": -0.75}), ir.EquationKind.Linear, [2.5, -0.75]),
        (
            equations.RescaleInterval(
                parameters={"newMin": -1.0, "newMax": 3.0, "oldMin": 0.0, "oldMax": 2.0}
            ),
            ir.EquationKind.RescaleInterval,
            [-1.0, 3.0, 0.0, 2.0],
        ),
        (equations.Absolute(), ir.EquationKind.Absolute, []),
        (equations.Identity(), ir.EquationKind.Identity, []),
        (equations.Logarithm(), ir.EquationKind.Logarithm, []),
        (
            equations.Gaussian(
                parameters={"amp": 1.5, "sigma": 2.0, "midpoint": 0.5, "offset": -0.25}
            ),
            ir.EquationKind.Gaussian,
            [1.5, 2.0, 0.5, -0.25],
        ),
        (
            equations.DoubleGaussian(
                parameters={
                    "amp_1": 0.6,
                    "sigma_1": 15.0,
                    "midpoint_1": 1.0,
                    "amp_2": 0.9,
                    "sigma_2": 8.0,
                    "midpoint_2": -1.0,
                }
            ),
            ir.EquationKind.DoubleGaussian,
            [0.6, 15.0, 1.0, 0.9, 8.0, -1.0],
        ),
        (
            equations.Sigmoid(
                parameters={"amp": 2.0, "radius": 3.0, "sigma": 0.8, "offset": 0.1}
            ),
            ir.EquationKind.Sigmoid,
            [2.0, 3.0, 0.8, 0.1],
        ),
        (
            equations.GeneralizedSigmoid(
                parameters={"low": -0.5, "high": 1.5, "midpoint": 0.25, "sigma": 0.4}
            ),
            ir.EquationKind.GeneralizedSigmoid,
            [-0.5, 1.5, 0.25, 0.4],
        ),
        (
            equations.Sinusoid(parameters={"amp": 1.2, "frequency": 0.05}),
            ir.EquationKind.Sinusoid,
            [1.2, 0.05],
        ),
        (
            equations.Cosine(parameters={"amp": 0.8, "frequency": 0.03}),
            ir.EquationKind.Cosine,
            [0.8, 0.03],
        ),
        (
            equations.Alpha(parameters={"onset": 1.0, "alpha": 10.0, "beta": 30.0}),
            ir.EquationKind.Alpha,
            [1.0, 10.0, 30.0],
        ),
        (
            equations.PulseTrain(parameters={"T": 20.0, "tau": 5.0, "amp": 2.0, "onset": 4.0}),
            ir.EquationKind.PulseTrain,
            [20.0, 5.0, 2.0, 4.0],
        ),
        (
            equations.Gamma(parameters={"tau": 1.2, "n": 4.0, "factorial": 6.0, "a": 0.2}),
            ir.EquationKind.Gamma,
            [1.2, 4.0, 6.0, 0.2],
        ),
        (
            equations.DoubleExponential(
                parameters={
                    "tau_1": 7.0,
                    "f_1": 0.04,
                    "amp_1": 0.2,
                    "tau_2": 7.5,
                    "f_2": 0.11,
                    "amp_2": 0.15,
                    "a": 0.3,
                    "pi": float(np.pi),
                }
            ),
            ir.EquationKind.DoubleExponential,
            [7.0, 0.04, 0.2, 7.5, 0.11, 0.15, 0.3, float(np.pi)],
        ),
        (
            equations.FirstOrderVolterra(
                parameters={"tau_s": 0.9, "tau_f": 0.45, "k_1": 5.0, "V_0": 0.03}
            ),
            ir.EquationKind.FirstOrderVolterra,
            [0.9, 0.45, 5.0, 0.03],
        ),
        (
            equations.MixtureOfGammas(
                parameters={
                    "a_1": 6.0,
                    "a_2": 12.0,
                    "l": 1.0,
                    "c": 0.5,
                    "gamma_a_1": 120.0,
                    "gamma_a_2": 39916800.0,
                }
            ),
            ir.EquationKind.MixtureOfGammas,
            [6.0, 12.0, 1.0, 0.5, 120.0, 39916800.0],
        ),
    ]
    assert len(cases) == 17
    for eq_obj, expected_kind, expected_prefix in cases:
        spec = _lower_equation(eq_obj)
        assert spec.kind == expected_kind
        params = np.asarray(spec.params, dtype=np.float64)
        assert params.shape == (8,)
        expected = np.zeros(8, dtype=np.float64)
        expected[: len(expected_prefix)] = expected_prefix
        np.testing.assert_allclose(params, expected, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Gate 1: 3-Level RNG Acceptance Suite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ntau", [0.0, 1.5], ids=["white", "coloured_ou"])
def test_rng_level1_mt19937_white_coloured_odd_draws_and_handback(ntau):
    """Verify bit-for-bit MT19937 parity on odd draw counts (1, 3, 1), split calls,
    configure_coloured initial _eta, and subsequent draws after handback."""
    n_part1 = 5  # 5 * 3 = 15 draws (odd => has_gauss == 1 at split boundary for white)
    n_part2 = 7  # 7 * 3 = 21 draws
    n_total = n_part1 + n_part2
    ic = np.array([[[[0.15], [-0.25], [0.4]]]], dtype=np.float64)

    def _build_sim():
        conn = _make_connectivity(delay_steps=np.zeros((3, 3)), weights=ASYM_WEIGHTS_3, dt=DT)
        nz = noise.Additive(
            nsig=np.array([0.04]),
            ntau=ntau,
            noise_seed=1337,
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.6])),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(dt=DT, noise=nz),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_total * DT,
        ).configure()

    sim_py = _build_sim()
    sim_ir = _build_sim()

    # Confirm initial MT19937 state (and configure_coloured initial _eta) match.
    _assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"initial state ntau={ntau}",
    )
    if ntau > 0.0:
        assert sim_py.integrator.noise._eta is not None
        assert sim_py.integrator.noise._eta.shape == (1, 3, 1)
        # configure_coloured drew 3 normals (odd), so has_gauss must already be 1!
        assert int(sim_py.integrator.noise.random_stream.get_state()[3]) == 1
        np.testing.assert_array_equal(
            sim_ir.integrator.noise._eta, sim_py.integrator.noise._eta
        )

    # Part 1: 5 steps.
    py_1 = sim_py.run(n_steps=n_part1)
    ir_1 = run_classic_slice(sim_ir, n_steps=n_part1, rng_mode="numpy")

    _assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"post-part1 state ntau={ntau}",
    )
    if ntau == 0.0:
        # 15 draws => cached Gaussian must be active at split boundary.
        assert int(sim_ir.integrator.noise.random_stream.get_state()[3]) == 1
    else:
        assert sim_ir.integrator.noise._eta.shape == (1, 3, 1)
        np.testing.assert_allclose(
            sim_ir.integrator.noise._eta,
            sim_py.integrator.noise._eta,
            rtol=1e-12,
            atol=1e-12,
        )

    # Part 2: 7 steps continuing from handed-back RNG state (+ _eta for coloured OU).
    py_2 = sim_py.run(n_steps=n_part2)
    ir_2 = run_classic_slice(sim_ir, n_steps=n_part2, rng_mode="numpy")

    _assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"post-part2 state ntau={ntau}",
    )
    if ntau > 0.0:
        np.testing.assert_allclose(
            sim_ir.integrator.noise._eta,
            sim_py.integrator.noise._eta,
            rtol=1e-12,
            atol=1e-12,
        )

    # Subsequent draws from handed-back RandomState must match bit-for-bit!
    next_py = sim_py.integrator.noise.random_stream.normal(size=5)
    next_ir = sim_ir.integrator.noise.random_stream.normal(size=5)
    np.testing.assert_array_equal(next_ir, next_py)

    # Combined trajectories must match classic Python tightly under identical draws.
    y_py = np.concatenate([py_1[0][1], py_2[0][1]], axis=0)
    y_ir = np.concatenate([ir_1[0][1], ir_2[0][1]], axis=0)
    t_py = np.concatenate([py_1[0][0], py_2[0][0]])
    t_ir = np.concatenate([ir_1[0][0], ir_2[0][0]])
    np.testing.assert_array_equal(t_ir, t_py)
    np.testing.assert_allclose(y_ir, y_py, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "integ_cls,gamma_val",
    [
        (integrators.EulerStochastic, -0.5),
        (integrators.HeunStochastic, -0.5),
        (integrators.IdentityStochastic, 0.55),
    ],
    ids=["euler_stoch", "heun_stoch", "identity_stoch"],
)
@pytest.mark.parametrize(
    "noise_kind",
    ["additive_per_node", "mult_linear", "mult_sigmoid"],
)
@pytest.mark.parametrize("ntau", [0.0, 2.0], ids=["white", "coloured"])
def test_rng_level2_stochastic_integrators_additive_and_multiplicative(
    integ_cls, gamma_val, noise_kind, ntau
):
    """Verify EulerStochastic, HeunStochastic, IdentityStochastic with Additive
    (per-node nsig) and Multiplicative (Linear & Sigmoid b(x)), white & coloured OU."""
    n_steps = 16
    ic = np.array([[[[0.3], [-0.45], [0.7]]]], dtype=np.float64)

    def _make_noise():
        if noise_kind == "additive_per_node":
            return noise.Additive(
                nsig=np.array([0.005, 0.025, 0.012]),
                ntau=ntau,
                noise_seed=2026,
            )
        if noise_kind == "mult_linear":
            return noise.Multiplicative(
                nsig=np.array([0.015]),
                ntau=ntau,
                b=equations.Linear(parameters={"a": 0.4, "b": 0.2}),
                noise_seed=2026,
            )
        return noise.Multiplicative(
            nsig=np.array([0.02]),
            ntau=ntau,
            b=equations.Sigmoid(
                parameters={"amp": 0.6, "radius": 0.2, "sigma": 0.75, "offset": 0.05}
            ),
            noise_seed=2026,
        )

    def _build_sim():
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=DT)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([gamma_val])),
            coupling=coupling.Linear(a=np.array([0.15]), b=np.array([0.01])),
            integrator=integ_cls(dt=DT, noise=_make_noise()),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * DT,
        ).configure()

    sim_py = _build_sim()
    sim_ir = _build_sim()

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps, rng_mode="numpy")

    np.testing.assert_array_equal(ir_out[0][0], py_out[0][0])
    np.testing.assert_allclose(
        ir_out[0][1],
        py_out[0][1],
        rtol=2e-4,
        atol=2e-5,
        err_msg=f"Mismatch for {integ_cls.__name__} / {noise_kind} / ntau={ntau}",
    )
    _assert_mt_state_equal(
        sim_ir.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"RNG state mismatch for {integ_cls.__name__} / {noise_kind} / ntau={ntau}",
    )


def test_rng_level3_philox_distributional_and_multirate_invariance():
    """Verify Philox4x32 vs NumPyMT19937 stationary mean & variance on a damped
    linear OU SDE, AND verify Philox4x32 slow-subnet noise trajectory is bitwise
    identical whether running alone or paired with an uncoupled faster subnet."""
    # Part A: Distributional equivalence on dX = -1.0 * X dt + sqrt(2 * 0.5) dW.
    # Stationary theoretical mean = 0.0, Euler variance = D / (gamma * (1 - 0.5*gamma*dt)).
    dt_sde = 0.05
    n_nodes = 4
    n_steps = 4000
    burn_in = 200
    gamma = -1.0
    nsig_val = 0.5
    theo_var = nsig_val / (abs(gamma) * (1.0 - 0.5 * abs(gamma) * dt_sde))

    def _run_sde(rng_mode: str) -> np.ndarray:
        conn = _make_connectivity(
            weights=np.zeros((n_nodes, n_nodes)),
            delay_steps=np.zeros((n_nodes, n_nodes)),
            dt=dt_sde,
        )
        sim = ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([gamma])),
            coupling=coupling.Linear(a=np.array([0.0]), b=np.array([0.0])),
            integrator=integrators.EulerStochastic(
                dt=dt_sde,
                noise=noise.Additive(nsig=np.array([nsig_val]), noise_seed=4242),
            ),
            initial_conditions=np.zeros((1, 1, n_nodes, 1), dtype=np.float64),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt_sde,
        ).configure()
        _, data = run_classic_slice(sim, n_steps=n_steps, rng_mode=rng_mode)[0]
        return data[burn_in:, 0, :, 0].astype(np.float64)

    samples_mt = _run_sde("numpy")
    samples_ph = _run_sde("philox")

    mean_mt = float(np.mean(samples_mt))
    mean_ph = float(np.mean(samples_ph))
    var_mt = float(np.var(samples_mt))
    var_ph = float(np.var(samples_ph))

    assert abs(mean_mt) < 0.15, f"MT19937 mean {mean_mt} out of margin"
    assert abs(mean_ph) < 0.15, f"Philox4x32 mean {mean_ph} out of margin"
    assert abs(var_mt - theo_var) / theo_var < 0.25, (
        f"MT19937 var {var_mt} too far from theoretical {theo_var}"
    )
    assert abs(var_ph - theo_var) / theo_var < 0.25, (
        f"Philox4x32 var {var_ph} too far from theoretical {theo_var}"
    )
    assert abs(var_ph - var_mt) / var_mt < 0.25, (
        f"Philox4x32 var {var_ph} differs too much from MT19937 var {var_mt}"
    )

    # Part B: Multi-rate invariance (K_fast=1, K_slow=4 => keyed on t1 / K_j).
    # Place `slow` at subnet index 0 in BOTH alone and paired networks so
    # (seed, subnet_idx=0, subnet_local_step=t1/K_slow) is identical.
    dt_fast = 0.05
    dt_slow = 0.2  # K_slow = 4
    n_slow_steps = 25
    n_master_steps = n_slow_steps * 4  # 100 master ticks
    x0_slow = np.array([[[0.2], [-0.3], [0.5]]], dtype=np.float32)
    x0_fast = np.array([[[0.1], [-0.2]]], dtype=np.float32)

    def _make_slow_subnet():
        sn = Subnetwork(
            name="slow",
            model=models.Linear(gamma=np.array([-0.5])),
            nnodes=3,
            scheme=integrators.EulerStochastic(
                dt=dt_slow,
                noise=noise.Additive(nsig=np.array([0.08]), noise_seed=777),
            ),
        )
        return sn

    def _make_fast_subnet():
        return Subnetwork(
            name="fast",
            model=models.Linear(gamma=np.array([-0.4])),
            nnodes=2,
            scheme=integrators.EulerStochastic(
                dt=dt_fast,
                noise=noise.Additive(nsig=np.array([0.12]), noise_seed=888),
            ),
        )

    ns_alone = NetworkSet(subnets=[_make_slow_subnet()], projections=[]).configure()
    ns_paired = NetworkSet(
        subnets=[_make_slow_subnet(), _make_fast_subnet()], projections=[]
    ).configure()

    out_alone = run_hybrid_slice(
        ns_alone,
        nstep=n_slow_steps,
        initial_states=[x0_slow.copy()],
        monitors=None,
        rng_mode="philox",
    )
    out_paired = run_hybrid_slice(
        ns_paired,
        nstep=n_master_steps,
        initial_states=[x0_slow.copy(), x0_fast.copy()],
        monitors=None,
        rng_mode="philox",
    )

    t_alone, y_alone = out_alone[0]
    t_paired_slow, y_paired_slow = out_paired[0]
    assert y_alone.shape == (n_slow_steps, 1, 3, 1)
    assert y_paired_slow.shape == (n_slow_steps, 1, 3, 1)
    np.testing.assert_allclose(t_paired_slow, t_alone, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(y_paired_slow, y_alone)


# ---------------------------------------------------------------------------
# Gate 2: Complete Integrator Contract Suite (RK4 & Identity*)
# ---------------------------------------------------------------------------


def test_rk4_stimulus_final_assembly_parity():
    """Verify RK4 applies StateDerivative stimulus ONLY at final assembly
    (never inside intermediate stages i1..i3), matching classic Python Simulator."""
    dt_rk = 0.1
    n_steps = 25

    # Part A: Analytic 1-step check on uncoupled Linear(gamma=-2.0), X0=0, constant S=10.
    # If stimulus is ONLY at final assembly: k1=k2=k3=k4=0 => X1 = dt * S = 1.0 exactly.
    # If stimulus leaked into i1..i3, k2 = -2 * (0.5*dt*S) != 0 => X1 != 1.0!
    conn_zero = _make_connectivity(
        weights=np.zeros((2, 2)), delay_steps=np.zeros((2, 2)), dt=dt_rk
    )
    const_stim = patterns.StimuliRegion(
        temporal=equations.Linear(parameters={"a": 0.0, "b": 10.0}),
        connectivity=conn_zero,
        weight=np.array([1.0, -0.5]),
    )
    sim_one = ClassicSimulator(
        connectivity=conn_zero,
        model=models.Linear(gamma=np.array([-2.0])),
        coupling=coupling.Linear(a=np.array([0.0]), b=np.array([0.0])),
        integrator=integrators.RungeKutta4thOrderDeterministic(dt=dt_rk),
        initial_conditions=np.zeros((1, 1, 2, 1), dtype=np.float64),
        stimulus=const_stim,
        monitors=[monitors.Raw()],
        simulation_length=dt_rk,
    ).configure()
    _, y_one = run_classic_slice(sim_one, n_steps=1)[0]
    np.testing.assert_allclose(
        y_one[0, 0, :, 0],
        np.array([dt_rk * 10.0, dt_rk * -5.0]),
        rtol=1e-6,
        atol=1e-6,
    )

    # Part B: Multi-step delayed parity with PulseTrain stimulus vs classic Python Simulator.
    ic = _make_ramp_ic(horizon=7, n_svar=1, n_nodes=3, n_modes=1)

    def _build_rk4():
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=dt_rk)
        pulse = equations.PulseTrain(
            parameters={"onset": 0.3, "tau": 0.8, "T": 1.6, "amp": 3.5}
        )
        stim = patterns.StimuliRegion(
            temporal=pulse,
            connectivity=conn,
            weight=np.array([1.0, -0.75, 0.5]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-1.2])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.RungeKutta4thOrderDeterministic(dt=dt_rk),
            initial_conditions=ic.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt_rk,
        ).configure()

    sim_py = _build_rk4()
    sim_ir = _build_rk4()
    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    np.testing.assert_array_equal(ir_out[0][0], py_out[0][0])
    np.testing.assert_allclose(ir_out[0][1], py_out[0][1], rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("stochastic", [False, True], ids=["deterministic", "stochastic"])
def test_identity_deterministic_and_stochastic_parity(stochastic):
    """Verify Identity and IdentityStochastic with active stimulus (no dt factor
    on dfun or stim) against classic Python Simulator."""
    dt_id = 0.25  # deliberately != 1.0 to expose any spurious dt scaling
    n_steps = 20
    ic = _make_ramp_ic(horizon=7, n_svar=1, n_nodes=3, n_modes=1)

    def _build_id():
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=dt_id)
        stim = patterns.StimuliRegion(
            temporal=equations.Sinusoid(parameters={"amp": 0.4, "frequency": 0.25}),
            connectivity=conn,
            weight=np.array([0.8, -0.4, 0.6]),
        )
        integ = (
            integrators.IdentityStochastic(
                dt=dt_id,
                noise=noise.Additive(nsig=np.array([0.03]), noise_seed=55),
            )
            if stochastic
            else integrators.Identity(dt=dt_id)
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([0.45])),
            coupling=coupling.Linear(a=np.array([0.12]), b=np.array([0.01])),
            integrator=integ,
            initial_conditions=ic.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt_id,
        ).configure()

    sim_py = _build_id()
    sim_ir = _build_id()

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    np.testing.assert_array_equal(ir_out[0][0], py_out[0][0])
    np.testing.assert_allclose(ir_out[0][1], py_out[0][1], rtol=2e-4, atol=2e-5)
    if stochastic:
        _assert_mt_state_equal(
            sim_ir.integrator.noise.random_stream.get_state(),
            sim_py.integrator.noise.random_stream.get_state(),
            msg="IdentityStochastic RNG state mismatch",
        )


# ---------------------------------------------------------------------------
# Gate 3: Complete Policy Monitor Suite
# ---------------------------------------------------------------------------


def test_afferent_coupling_post_step_vs_pre_step():
    """Verify classic AfferentCoupling & AfferentCouplingTemporalAverage
    (post_step=True + first-window zero-init phase) vs classic Python Simulator,
    plus hybrid post_step=False pre-step coupling semantics."""
    period = 4 * DT  # istep = 4
    n_steps = 20

    # Horizon = 7 => current_step starts at 6 (6 % 4 == 2, mid-window!).
    # First AfferentCouplingTemporalAverage window at step 8 includes initial zeros!
    ic_ramp = _make_ramp_ic(horizon=7, n_svar=1, n_nodes=3, n_modes=1)

    def _build_classic():
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=DT)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.4]), b=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=DT),
            initial_conditions=ic_ramp.copy(),
            monitors=[
                monitors.AfferentCoupling(),
                monitors.AfferentCouplingTemporalAverage(period=period),
            ],
            simulation_length=n_steps * DT,
        ).configure()

    sim_py = _build_classic()
    sim_ir = _build_classic()

    _, classic_mspecs, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    assert classic_mspecs[0].kind == ir.MonitorKind.AfferentCoupling
    assert classic_mspecs[0].post_step is True
    assert classic_mspecs[1].kind == ir.MonitorKind.AfferentCouplingTemporalAverage
    assert classic_mspecs[1].post_step is True

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape
        np.testing.assert_allclose(
            y_ir, y_py, rtol=1e-4, atol=1e-5, err_msg=f"Classic AfferentCoupling monitor {mi}"
        )
    np.testing.assert_allclose(
        sim_ir.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=1e-4, atol=1e-5
    )

    # Compare against hybrid post_step=False (pre-step coupling) on a zero-delay graph.
    x0 = np.array([[[0.25], [-0.4], [0.7]]], dtype=np.float64)
    w_zero_delay = ASYM_WEIGHTS_3.copy()
    proj = IntraProjection(
        source_cvar=np.array([0], dtype=np.int64),
        target_cvar=np.array([0], dtype=np.int64),
        weights=sp.csr_matrix(w_zero_delay),
        lengths=sp.csr_matrix(np.zeros((3, 3), dtype=np.float64)),
        cv=1.0,
        dt=DT,
        cfun=hybrid_coupling.Linear(a=np.array([0.4]), b=np.array([0.05])),
    )
    sn = Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.5])),
        nnodes=3,
        scheme=integrators.HeunDeterministic(dt=DT),
        projections=[proj],
    )
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    _, hyb_mspecs = lower_hybrid_network(
        ns,
        monitors=[
            monitors.AfferentCoupling(),
            monitors.AfferentCouplingTemporalAverage(period=period),
        ],
    )
    assert hyb_mspecs[0].post_step is False
    assert hyb_mspecs[1].post_step is False

    hyb_out = run_hybrid_slice(
        ns,
        nstep=12,
        initial_states=[x0.copy()],
        monitors=[
            monitors.AfferentCoupling(),
            monitors.AfferentCouplingTemporalAverage(period=period),
        ],
    )

    conn_zd = _make_connectivity(
        weights=w_zero_delay, delay_steps=np.zeros((3, 3)), dt=DT
    )
    sim_zd = ClassicSimulator(
        connectivity=conn_zd,
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.4]), b=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=DT),
        initial_conditions=x0[None, ...].copy(),
        monitors=[monitors.AfferentCoupling()],
        simulation_length=12 * DT,
    ).configure()
    classic_zd_out = run_classic_slice(sim_zd, n_steps=12)

    # Classic post_step=True emits coupling(step+1) at step k, whereas hybrid
    # post_step=False emits coupling(step) at step k => shifted by 1 step!
    c_classic_post = classic_zd_out[0][1]  # [c(2), c(3), ..., c(13)]
    c_hybrid_pre = hyb_out[0][1]  # [c(1), c(2), ..., c(12)]
    np.testing.assert_allclose(
        c_hybrid_pre[1:], c_classic_post[:-1], rtol=1e-4, atol=1e-5
    )
    # Confirm they genuinely differ at the same step index (post vs pre).
    assert np.max(np.abs(c_hybrid_pre - c_classic_post)) > 1e-3


def test_projection_eeg_meg_ieeg_obsnoise_and_spatial_average():
    """Verify synthetic EEG (ref_vec, non-finite/unusable sensor row, obsnoise,
    classic_truncate_period), MEG, iEEG, and SpatialAverage vs classic Python Simulator."""
    n_steps = 20
    # Non-integer period/dt = 3.7 => ClassicCompat truncates int(3.7) == 3!
    trunc_period = 3.7 * DT
    ic = np.array([[[[0.4], [-0.3], [0.65]], [[-0.2], [0.5], [-0.35]]]], dtype=np.float64)

    gain_eeg_raw = np.array(
        [
            [1.0, -0.5, 0.8],
            [0.3, np.nan, -0.4],  # non-finite entry => zeroed
            [0.9, 0.7, -0.2],  # unusable sensor row => zeroed
            [-0.6, 0.4, 1.1],
        ],
        dtype=np.float64,
    )
    gain_meg_raw = np.array(
        [
            [0.5, 0.25, -0.75],
            [-0.4, 0.85, 0.2],
            [0.3, -0.6, 0.9],
        ],
        dtype=np.float64,
    )
    gain_ieeg_raw = np.array(
        [
            [0.8, -0.1, 0.4],
            [-0.3, 0.9, -0.5],
        ],
        dtype=np.float64,
    )

    def _build_sim():
        np.random.seed(1234)
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=DT)
        rm = RegionMapping(array_data=np.array([0, 1, 2], dtype=np.int32))

        sens_eeg_1 = SensorsEEG(
            labels=np.array(["s0", "s1", "s2", "s3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, True, False, True]),
        )
        mon_eeg_ref_noise = monitors.EEG(
            period=trunc_period,
            sensors=sens_eeg_1,
            projection=ProjectionSurfaceEEG(projection_data=gain_eeg_raw.copy()),
            region_mapping=rm,
            reference="s0",
            obsnoise=noise.Additive(nsig=np.array([0.05]), noise_seed=101),
            variables_of_interest=np.array([0, 1]),
        )

        sens_eeg_2 = SensorsEEG(
            labels=np.array(["s0", "s1", "s2", "s3"]),
            locations=np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
            ),
            usable=np.array([True, True, False, True]),
        )
        mon_eeg_avg = monitors.EEG(
            period=4 * DT,
            sensors=sens_eeg_2,
            projection=ProjectionSurfaceEEG(projection_data=gain_eeg_raw.copy()),
            region_mapping=rm,
            reference="average",
            obsnoise=None,
            variables_of_interest=np.array([0]),
        )

        sens_meg = SensorsMEG(
            labels=np.array(["m0", "m1", "m2"]),
            locations=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            orientations=np.eye(3, dtype=np.float64),
        )
        mon_meg = monitors.MEG(
            period=4 * DT,
            sensors=sens_meg,
            projection=ProjectionSurfaceMEG(projection_data=gain_meg_raw.copy()),
            region_mapping=rm,
            obsnoise=noise.Additive(nsig=np.array([0.02]), noise_seed=202),
        )

        sens_ieeg = SensorsInternal(
            labels=np.array(["i0", "i1"]),
            locations=np.array([[0.2, 0.3, 0.4], [-0.2, 0.5, 0.1]]),
        )
        mon_ieeg = monitors.iEEG(
            period=5 * DT,
            sensors=sens_ieeg,
            projection=ProjectionSurfaceSEEG(projection_data=gain_ieeg_raw.copy()),
            region_mapping=rm,
            obsnoise=None,
        )

        mon_spatial = monitors.SpatialAverage(
            period=4 * DT,
            spatial_mask=np.array([0, 0, 1], dtype=np.int32),
        )

        return ClassicSimulator(
            connectivity=conn,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=DT),
            initial_conditions=ic.copy(),
            monitors=[mon_eeg_ref_noise, mon_eeg_avg, mon_meg, mon_ieeg, mon_spatial],
            simulation_length=n_steps * DT,
        ).configure()

    sim_py = _build_sim()
    sim_ir = _build_sim()

    _, mspecs, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    assert mspecs[0].kind == ir.MonitorKind.EEG
    assert mspecs[0].classic_truncate_period is True
    assert mspecs[2].kind == ir.MonitorKind.MEG
    assert mspecs[3].kind == ir.MonitorKind.iEEG
    assert mspecs[4].kind == ir.MonitorKind.SpatialAverage

    py_out = sim_py.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)

    # Confirm truncation: 20 // 3 == 6 emissions (not 20 // 4 == 5).
    assert len(ir_out[0][0]) == 6
    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, ir_out)):
        np.testing.assert_allclose(t_ir, t_py, rtol=0.0, atol=1e-12)
        assert y_ir.shape == y_py.shape
        assert np.all(np.isfinite(y_ir))
        np.testing.assert_allclose(
            y_ir,
            y_py,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"Monitor {mi} ({type(sim_py.monitors[mi]).__name__}) mismatch",
        )

    # Direct C++ plan_monitors sanitization check when raw NaN + unusable_sensors are passed.
    net_spec, _, _ = lower_classic_simulator(sim_ir, n_steps=6)
    cnet = ir.compile_network(net_spec)
    ms_direct = ir.MonitorSpec()
    ms_direct.kind = ir.MonitorKind.EEG
    ms_direct.scope = ir.MonitorScope.Global
    ms_direct.period = 3 * DT
    ms_direct.sample_mode = ir.SampleMode.WindowAverage
    ms_direct.mode_reduction = ir.ModeReduction.Sum
    ms_direct.n_sensors = 4
    ms_direct.gain = gain_eeg_raw.astype(np.float32).ravel()
    ms_direct.usable_sensors = np.array([1, 1, 0, 1], dtype=np.uint8)
    ms_direct.ref_vec = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    mplan = ir.plan_monitors(cnet, [ms_direct])
    runner = ir.IrRunner(cnet, mplan)
    runner.set_initial_state(0, ic[0].astype(np.float32))
    _, direct_data = runner.run(6)[0]
    assert np.all(np.isfinite(direct_data))


def test_bold_and_bold_region_roi_parity():
    """Verify Bold (FirstOrderVolterra & Gamma HRFs, 4 ms interim stock, endpoint
    timestamps) vs classic Python Simulator, plus surface BoldRegionROI verifying
    single VOI selection (no double-indexing bug) and exact ROI averaging."""
    # Part A: Regional Bold with FirstOrderVolterra and Gamma HRF kernels.
    dt_b = 1.0  # 4 ms interim => interim_istep = 4
    period_b = 20.0  # 20 steps per TR
    hrf_len_b = 40.0  # 10 stock entries => wraps within 60 steps
    n_steps_b = 60  # 3 TR emissions at t = 20, 40, 60 ms
    ic_reg = np.array([[[[0.2], [-0.35], [0.55]]]], dtype=np.float64)

    def _build_bold_reg():
        np.random.seed(404)
        conn = _make_connectivity(delay_steps=np.ones((3, 3)), weights=ASYM_WEIGHTS_3, dt=dt_b)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.05])),
            coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.01])),
            integrator=integrators.HeunDeterministic(dt=dt_b),
            initial_conditions=ic_reg.copy(),
            monitors=[
                monitors.Bold(
                    period=period_b,
                    hrf_length=hrf_len_b,
                    hrf_kernel=equations.FirstOrderVolterra(),
                ),
                monitors.Bold(
                    period=period_b,
                    hrf_length=hrf_len_b,
                    hrf_kernel=equations.Gamma(),
                ),
            ],
            simulation_length=n_steps_b * dt_b,
        ).configure()

    sim_py = _build_bold_reg()
    sim_ir = _build_bold_reg()

    py_out = sim_py.run(n_steps=n_steps_b)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps_b)

    for mi, label in enumerate(("FirstOrderVolterra", "Gamma")):
        t_py, y_py = py_out[mi]
        t_ir, y_ir = ir_out[mi]
        np.testing.assert_array_equal(t_ir, np.array([20.0, 40.0, 60.0]))
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape == (3, 1, 3, 1)
        np.testing.assert_allclose(
            y_ir, y_py, rtol=1e-4, atol=1e-5, err_msg=f"Bold ({label}) mismatch"
        )

    # Part B: Surface BoldRegionROI with non-zero VOI index [1] (exposes classic
    # double-indexing bug in monitors.py:1101) AND VOI [0] parity vs classic Python.
    n_steps_surf = 40  # 2 TRs at t = 20, 40 ms
    ic_surf = np.zeros((1, 2, 8, 1), dtype=np.float64)
    ic_surf[0, 0, :, 0] = np.linspace(-0.4, 0.6, 8)
    ic_surf[0, 1, :, 0] = np.linspace(0.5, -0.3, 8)

    def _build_bold_surf(voi_idx: int, include_vertex_bold: bool = False):
        np.random.seed(505)
        conn = _make_connectivity(
            weights=SURF_WEIGHTS_5, delay_steps=SURF_DELAY_STEPS_5, dt=dt_b
        )
        ctx = _make_synthetic_cortex(conn, coupling_strength=0.1)
        mons = []
        if include_vertex_bold:
            mons.append(
                monitors.Bold(
                    period=period_b,
                    hrf_length=hrf_len_b,
                    hrf_kernel=equations.FirstOrderVolterra(),
                    variables_of_interest=np.array([voi_idx]),
                )
            )
        mons.append(
            monitors.BoldRegionROI(
                period=period_b,
                hrf_length=hrf_len_b,
                hrf_kernel=equations.FirstOrderVolterra(),
                variables_of_interest=np.array([voi_idx]),
            )
        )
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.01]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt_b),
            initial_conditions=ic_surf.copy(),
            monitors=mons,
            simulation_length=n_steps_surf * dt_b,
        ).configure()

    # Non-zero VOI [1]: C++ applies VOI selection ONCE without double-indexing!
    sim_roi1 = _build_bold_surf(voi_idx=1, include_vertex_bold=True)
    out_roi1 = run_classic_slice(sim_roi1, n_steps=n_steps_surf)
    t_vert, y_vert = out_roi1[0]
    t_roi1, y_roi1 = out_roi1[1]

    np.testing.assert_array_equal(t_roi1, np.array([20.0, 40.0]))
    np.testing.assert_array_equal(t_roi1, t_vert)
    assert y_vert.shape == (2, 1, 8, 1)
    assert y_roi1.shape == (2, 1, 5, 1)

    rm_full = sim_roi1.surface.region_mapping
    expected_roi1 = np.stack(
        [y_vert[:, :, rm_full == r, :].mean(axis=2) for r in range(5)], axis=2
    )
    np.testing.assert_allclose(y_roi1, expected_roi1, rtol=1e-5, atol=1e-6)

    # VOI [0]: direct parity against classic Python Simulator.
    sim_roi0_py = _build_bold_surf(voi_idx=0, include_vertex_bold=False)
    sim_roi0_ir = _build_bold_surf(voi_idx=0, include_vertex_bold=False)
    py_roi0 = sim_roi0_py.run(n_steps=n_steps_surf)
    ir_roi0 = run_classic_slice(sim_roi0_ir, n_steps=n_steps_surf)
    np.testing.assert_array_equal(ir_roi0[0][0], py_roi0[0][0])
    np.testing.assert_allclose(ir_roi0[0][1], py_roi0[0][1], rtol=1e-4, atol=1e-5)


def test_balloon_windkessel_ir_monitor():
    """Verify BalloonWindkessel via IrRunner matches CppHybridBackend and the
    independent float64 reference solver."""
    dt_bw = 2.5  # divides 10 ms (4 steps per 10 ms window)
    nstep = 80  # 200 ms => 10 emissions at period=20 ms
    initial = np.array([[0.25, -0.5, 1.0], [2.0, -1.0, 0.5]], dtype=np.float64)[..., None]
    slope = np.array(
        [[0.0, 1.0 / 256.0, -1.0 / 128.0], [1.0 / 128.0, -1.0 / 256.0, 1.0 / 64.0]],
        dtype=np.float64,
    )[..., None]
    baseline = 1.25
    scale = -0.25

    params = dict.fromkeys(("alpha", "beta", "b", "c", "e", "f", "g"), [0.0])
    params.update(d=[1.0], tau=[1.0], gamma=[1.0], I=slope[0, :, 0], a=slope[1, :, 0])
    model = models.Generic2dOscillator(
        variables_of_interest=("W", "V"),
        **{k: np.array(v) for k, v in params.items()},
    )
    ns = NetworkSet(
        subnets=[
            Subnetwork(
                name="regions",
                model=model,
                scheme=integrators.EulerDeterministic(dt=dt_bw),
                nnodes=3,
                node_indices=np.array([0, 1, 2], dtype=np.int64),
            )
        ]
    ).configure()
    bw_mon = monitors.BalloonWindkessel(
        period=20.0,
        variables_of_interest=np.array([0]),
        drive_baseline=baseline,
        drive_scale=scale,
    )

    # Layer 1-3 IR execution.
    ir_out = run_hybrid_slice(
        ns, nstep=nstep, initial_states=[initial.copy()], monitors=[bw_mon]
    )
    t_ir, y_ir = ir_out[0]

    # Existing CppHybridBackend reference.
    cpp_out = CppHybridBackend().compile(ns).run(
        nstep, initial_states=[initial.copy()], monitors=[bw_mon]
    )
    t_cpp, y_cpp = cpp_out[0][0]

    # Independent float64 reference solver.
    post_step = initial[1, :, 0] + dt_bw * np.arange(1, nstep + 1)[:, None] * slope[1, :, 0]
    t_ref, _, y_ref = solve_averaged_drive(
        post_step,
        neural_dt_ms=dt_bw,
        hemo_dt_ms=5,
        baseline=baseline,
        gain_per_s2_per_observation=scale,
    ).windowed_bold(20.0)

    assert y_ir.shape == (10, 1, 3, 1)
    np.testing.assert_array_equal(t_ir, t_cpp)
    np.testing.assert_array_equal(t_ir, t_ref)
    np.testing.assert_allclose(y_ir, y_cpp, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(y_ir[:, 0, :, 0], y_ref, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# Gate 4: Streaming, Early Stop, Progress Cancellation, Checkpoint v2 & H5
# ---------------------------------------------------------------------------


def test_streaming_early_stop_and_progress_cancellation():
    """Verify one-shot run(), chunked stream_classic_slice (full & early break
    after 7 steps), progress_cb returning False at step 5, and progress_cb
    raising RuntimeError at step 5 with exact committed t_abs == 5."""
    n_total = 20
    period = 4 * DT
    ic = np.array([[[[0.25], [-0.35], [0.55]]]], dtype=np.float64)

    def _build_sim():
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=DT)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.25]), b=np.array([0.01])),
            integrator=integrators.HeunStochastic(
                dt=DT, noise=noise.Additive(nsig=np.array([0.02]), noise_seed=909)
            ),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=n_total * DT,
        ).configure()

    # 1. One-shot reference.
    sim_ref = _build_sim()
    ref_out = run_classic_slice(sim_ref, n_steps=n_total)
    assert sim_ref.current_step == n_total

    # 2. Full chunked stream (chunk_steps=3) matches one-shot bitwise.
    sim_chunked = _build_sim()
    chunks = list(stream_classic_slice(sim_chunked, n_steps=n_total, chunk_steps=3))
    assert len(chunks) == 7  # 3*6 + 2 = 20
    combined = [
        (
            np.concatenate([c[mi][0] for c in chunks]),
            np.concatenate([c[mi][1] for c in chunks], axis=0),
        )
        for mi in range(2)
    ]
    for mi in range(2):
        np.testing.assert_array_equal(combined[mi][0], ref_out[mi][0])
        np.testing.assert_array_equal(combined[mi][1], ref_out[mi][1])
    assert sim_chunked.current_step == sim_ref.current_step
    np.testing.assert_array_equal(sim_chunked.current_state, sim_ref.current_state)
    np.testing.assert_array_equal(sim_chunked.history.buffer, sim_ref.history.buffer)
    np.testing.assert_array_equal(sim_chunked.monitors[1]._stock, sim_ref.monitors[1]._stock)
    _assert_mt_state_equal(
        sim_chunked.integrator.noise.random_stream.get_state(),
        sim_ref.integrator.noise.random_stream.get_state(),
        msg="chunked stream RNG state",
    )

    # 3. Early break after 7 steps syncs authoritative sim state & resumes bitwise.
    sim_early = _build_sim()
    early_chunks = []
    with contextlib.closing(
        stream_classic_slice(sim_early, n_steps=n_total, chunk_steps=1)
    ) as gen:
        for idx, ch in enumerate(gen, start=1):
            early_chunks.append(ch)
            if idx == 7:
                break

    assert sim_early.current_step == 7
    np.testing.assert_allclose(
        sim_early.current_state,
        ref_out[0][1][6],
        rtol=0.0,
        atol=1e-7,
    )
    tail_out = run_classic_slice(sim_early, n_steps=n_total - 7)
    assert sim_early.current_step == n_total
    early_raw = np.concatenate([c[0][1] for c in early_chunks] + [tail_out[0][1]], axis=0)
    early_tavg = np.concatenate([c[1][1] for c in early_chunks] + [tail_out[1][1]], axis=0)
    np.testing.assert_array_equal(early_raw, ref_out[0][1])
    np.testing.assert_array_equal(early_tavg, ref_out[1][1])

    # 4. progress_cb returning False at step 5 commits exact t_abs == 5.
    sim_cancel = _build_sim()
    cb_calls = {"n": 0}

    def _stop_at_5(*_args):
        cb_calls["n"] += 1
        return cb_calls["n"] < 5

    cancel_out = run_classic_slice(sim_cancel, n_steps=n_total, progress_cb=_stop_at_5)
    assert cb_calls["n"] == 5
    assert sim_cancel.current_step == 5
    assert len(cancel_out[0][0]) == 5
    np.testing.assert_array_equal(cancel_out[0][1], ref_out[0][1][:5])
    assert len(cancel_out[1][0]) == 1  # window 1 closed at step 4
    np.testing.assert_array_equal(cancel_out[1][1], ref_out[1][1][:1])

    # 5. progress_cb raising RuntimeError at step 5 commits t_abs == 5 with intact drain.
    sim_err = _build_sim()
    net_spec, mon_specs, _ = lower_classic_simulator(sim_err, n_steps=n_total)
    cnet = ir.compile_network(net_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)
    runner = ir.IrRunner(cnet, mplan)
    runner.set_initial_history(
        0,
        np.ascontiguousarray(sim_err.history.buffer, dtype=np.float32),
        np.ascontiguousarray(sim_err.current_state, dtype=np.float32),
        int(sim_err.current_step),
        stim_step_init=0,
        hist_is_cvars_only=True,
        classic_circular=True,
    )
    runner.set_monitor_classic_stock(
        1, np.ascontiguousarray(sim_err.monitors[1]._stock, dtype=np.float32), 0
    )

    err_calls = {"n": 0}

    def _raise_at_5(*_args):
        err_calls["n"] += 1
        if err_calls["n"] == 5:
            raise RuntimeError("stop-at-step-5")
        return True

    with pytest.raises(RuntimeError, match="stop-at-step-5"):
        runner.advance(n_total, progress_cb=_raise_at_5)

    assert err_calls["n"] == 5
    assert int(runner.t_abs) == 5
    drained = runner.drain()
    assert len(drained[0][0]) == 5
    np.testing.assert_array_equal(drained[0][1], ref_out[0][1][:5])
    assert len(drained[1][0]) == 1
    np.testing.assert_array_equal(drained[1][1], ref_out[1][1][:1])


def test_checkpoint_v2_full_state_and_truncated_rejection():
    """Verify IrCheckpoint v2 round-trip with NumPyMT19937 + coloured OU +
    Bold + BalloonWindkessel + EEG(obsnoise) matches unsplit bitwise, AND
    verify truncated/corrupt/mismatched checkpoints throw without mutating runner."""
    dt_ck = 2.0  # divides both 4 ms (Bold interim_istep=2) and 10 ms (BW drive_steps=5)
    n_total = 30  # 60 ms => 3 Bold TRs, 3 BW TRs, 6 EEG windows
    n_split = 13  # mid-window for ALL monitors (13%2==1, 13%5==3, 13%10==3)

    def _build_plan(gamma: float = -0.05, eeg_period: float = 10.0):
        sn = ir.SubnetSpec()
        sn.name = "full"
        sn.model_name = "Linear"
        sn.n_nodes = 3
        sn.n_modes = 1
        sn.dt = dt_ck
        sn.integrator = ir.IntegratorKind.HeunStochastic
        sn.params = np.full(3, gamma, dtype=np.float32)

        nz = ir.NoiseSpec()
        nz.kind = ir.NoiseKind.Additive
        nz.rng_kind = ir.RngKind.NumPyMT19937
        nz.seed = 2027
        nz.ntau = 5.0  # coloured OU
        nz.nsig = np.full(3, 0.004, dtype=np.float32)
        sn.noise = nz

        proj = ir.ProjectionSpec()
        proj.name = "intra"
        proj.src_subnet = 0
        proj.tgt_subnet = 0
        proj.weights = np.array([0.15, 0.25, 0.2], dtype=np.float32)
        proj.indices = np.array([1, 2, 0], dtype=np.int32)
        proj.indptr = np.array([0, 1, 2, 3], dtype=np.int32)
        proj.idelays = np.array([1, 2, 3], dtype=np.int32)
        proj.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        proj.coupling_kind = ir.CouplingKind.Linear
        proj.coupling_params = np.array([0.04, 0.0], dtype=np.float32)
        proj.scale = 1.0

        nspec = ir.NetworkSpec()
        nspec.subnets = [sn]
        nspec.projections = [proj]
        nspec.coupling_schedule = ir.CouplingStageMode.OncePerStep
        nspec.profile = ir.ScientificProfile.UnifiedV2
        cnet = ir.compile_network(nspec)

        m_raw = ir.MonitorSpec()
        m_raw.kind = ir.MonitorKind.Raw
        m_raw.scope = ir.MonitorScope.Global
        m_raw.sample_mode = ir.SampleMode.Point
        m_raw.mode_reduction = ir.ModeReduction.Preserve

        m_bold = ir.MonitorSpec()
        m_bold.kind = ir.MonitorKind.Bold
        m_bold.scope = ir.MonitorScope.Global
        m_bold.period = 20.0
        m_bold.sample_mode = ir.SampleMode.Point
        m_bold.mode_reduction = ir.ModeReduction.Preserve
        m_bold.interim_istep = 2
        m_bold.hrf_first_order = True
        m_bold.hrf_k1_v0 = 5.6 * 0.02
        t_hrf = np.arange(0.0, 0.04, 0.004, dtype=np.float64)
        m_bold.hrf_kernel = np.ascontiguousarray(
            equations.FirstOrderVolterra().evaluate(t_hrf)[::-1], dtype=np.float64
        )

        m_bw = ir.MonitorSpec()
        m_bw.kind = ir.MonitorKind.BalloonWindkessel
        m_bw.scope = ir.MonitorScope.Global
        m_bw.period = 20.0
        m_bw.voi_indices = [0]
        m_bw.sample_mode = ir.SampleMode.WindowAverage
        m_bw.mode_reduction = ir.ModeReduction.Sum
        m_bw.bw_drive_baseline = 0.0
        m_bw.bw_drive_scale = 0.05

        m_eeg = ir.MonitorSpec()
        m_eeg.kind = ir.MonitorKind.EEG
        m_eeg.scope = ir.MonitorScope.Global
        m_eeg.period = eeg_period
        m_eeg.sample_mode = ir.SampleMode.WindowAverage
        m_eeg.mode_reduction = ir.ModeReduction.Sum
        m_eeg.n_sensors = 2
        m_eeg.gain = np.array([[1.0, -0.5, 0.25], [-0.2, 0.8, 0.6]], dtype=np.float32).ravel()
        m_eeg.ref_vec = np.array([0.5, 0.5], dtype=np.float32)
        obs = ir.NoiseSpec()
        obs.kind = ir.NoiseKind.Additive
        obs.rng_kind = ir.RngKind.NumPyMT19937
        obs.seed = 606
        obs.ntau = 4.0
        obs.nsig = np.array([0.01], dtype=np.float32)
        m_eeg.obsnoise = obs

        mplan = ir.plan_monitors(cnet, [m_raw, m_bold, m_bw, m_eeg])
        return cnet, mplan

    cnet, mplan = _build_plan()
    x0 = np.array([[[0.2], [-0.15], [0.3]]], dtype=np.float32)

    # Unsplit reference.
    r_ref = ir.IrRunner(cnet, mplan)
    r_ref.set_initial_state(0, x0)
    ref_out = r_ref.run(n_total)
    ref_state = r_ref.state(0).copy()
    ref_mt = r_ref.get_mt_state(0)
    ref_eta = np.asarray(r_ref.get_ou_eta(0), dtype=np.float64).copy()

    # Split at step 13 via canonical bytes.
    r1 = ir.IrRunner(cnet, mplan)
    r1.set_initial_state(0, x0)
    part1 = r1.run(n_split)

    blob = r1.snapshot().to_bytes()
    assert isinstance(blob, (bytes, bytearray))
    assert len(blob) > 64

    ckpt_loaded = ir.IrCheckpoint.from_bytes(blob)
    r2 = ir.IrRunner(cnet, mplan)
    r2.restore(ckpt_loaded)
    assert int(r2.t_abs) == n_split
    part2 = r2.run(n_total - n_split)

    assert int(r2.t_abs) == n_total
    np.testing.assert_array_equal(r2.state(0), ref_state)
    np.testing.assert_array_equal(
        np.asarray(r2.get_ou_eta(0), dtype=np.float64), ref_eta
    )
    r2_mt = r2.get_mt_state(0)
    np.testing.assert_array_equal(r2_mt.key, ref_mt.key)
    assert int(r2_mt.pos) == int(ref_mt.pos)
    assert int(r2_mt.has_gauss) == int(ref_mt.has_gauss)
    assert float(r2_mt.cached_gauss) == float(ref_mt.cached_gauss)

    for mi, ((t_ref, y_ref), o1, o2) in enumerate(zip(ref_out, part1, part2)):
        t_split = np.concatenate([o1[0], o2[0]])
        y_split = np.concatenate([o1[1], o2[1]], axis=0)
        np.testing.assert_array_equal(t_split, t_ref, err_msg=f"monitor {mi} times")
        np.testing.assert_array_equal(y_split, y_ref, err_msg=f"monitor {mi} data")

    # Truncated / corrupt payloads must raise ValueError.
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"")
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"XXXX" + blob[4:])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(blob[:-1])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(blob[: len(blob) // 2])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(blob + b"\x00")

    # Mismatched network_hash / plan_hash must throw and leave runner state & future
    # trajectory 100% untouched!
    cnet_diff, mplan_diff_net = _build_plan(gamma=-0.09)
    _, mplan_diff_mon = _build_plan(gamma=-0.05, eeg_period=20.0)

    for bad_net, bad_plan, label in (
        (cnet_diff, mplan_diff_net, "network_hash"),
        (cnet, mplan_diff_mon, "plan_hash"),
    ):
        r_target = ir.IrRunner(bad_net, bad_plan)
        r_twin = ir.IrRunner(bad_net, bad_plan)
        x_init = np.array([[[0.5], [-0.25], [0.1]]], dtype=np.float32)
        r_target.set_initial_state(0, x_init)
        r_twin.set_initial_state(0, x_init)
        r_target.advance(4)
        r_twin.advance(4)

        with pytest.raises(ValueError):
            r_target.restore(ckpt_loaded)

        # Verify state, RNG, OU _eta, AND future trajectory are 100% identical to twin.
        assert int(r_target.t_abs) == int(r_twin.t_abs) == 4
        np.testing.assert_array_equal(r_target.state(0), r_twin.state(0))
        np.testing.assert_array_equal(
            np.asarray(r_target.get_ou_eta(0), dtype=np.float64),
            np.asarray(r_twin.get_ou_eta(0), dtype=np.float64),
        )
        fut_target = r_target.run(10)
        fut_twin = r_twin.run(10)
        for mi, ((tt, yt), (tw, yw)) in enumerate(zip(fut_target, fut_twin)):
            np.testing.assert_array_equal(tt, tw, err_msg=f"{label} future monitor {mi} t")
            np.testing.assert_array_equal(yt, yw, err_msg=f"{label} future monitor {mi} y")


def test_stochastic_simulation_history_h5_round_trip(tmp_path):
    """Delayed stochastic HeunStochastic (Additive white noise) + TemporalAverage
    split mid-window -> written to HDF5 with history, current_state, current_step,
    monitor._stock, and integrator_noise_rng_state_* -> reloaded into fresh
    Simulator -> continued -> matches unsplit classic Python tightly AND matches
    unsplit run_classic_slice bitwise."""
    n_part1 = 13  # mid-window (13 % 8 == 5) AND odd draws (13 * 3 = 39 => has_gauss == 1)
    n_part2 = 19
    n_total = n_part1 + n_part2  # 32 steps = 4 full TemporalAverage windows
    total_len = n_total * DT

    conn_probe = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=DT)
    conn_probe.set_idelays(DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 7

    ic_main = _make_ramp_ic(horizon=horizon, n_svar=1, n_nodes=3, n_modes=1)
    ic_decoy = np.full((horizon, 1, 3, 1), -7.25, dtype=np.float64)

    def _build_sim(ic_arr, noise_seed: int):
        conn = _make_connectivity(delay_steps=DELAY_STEPS_3, weights=ASYM_WEIGHTS_3, dt=DT)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.45])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.HeunStochastic(
                dt=DT,
                noise=noise.Additive(nsig=np.array([0.03]), noise_seed=noise_seed),
            ),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=PERIOD)],
            simulation_length=total_len,
        ).configure()

    # Unsplit references: classic Python oracle and unsplit IR run.
    sim_py_ref = _build_sim(ic_main, noise_seed=31415)
    py_ref_out = sim_py_ref.run(n_steps=n_total)

    sim_ir_unsplit = _build_sim(ic_main, noise_seed=31415)
    ir_unsplit_out = run_classic_slice(sim_ir_unsplit, n_steps=n_total)

    # Part 1 via run_classic_slice.
    sim_a = _build_sim(ic_main, noise_seed=31415)
    part1_out = run_classic_slice(sim_a, n_steps=n_part1)
    assert sim_a.current_step == (horizon - 1) + n_part1

    rng_algo, rng_keys, rng_pos, rng_has_gauss, rng_cached_gauss = (
        sim_a.integrator.noise.random_stream.get_state()
    )
    assert rng_algo == "MT19937"
    assert int(rng_has_gauss) == 1  # 39 odd draws => Marsaglia cache populated

    # Write authoritative attributes to HDF5 (matching SimulationHistoryH5 schema).
    h5_path = tmp_path / "stochastic_sim_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        monitor_names = []
        for idx, mon in enumerate(sim_a.monitors):
            h5f.create_dataset(f"monitor_stock_{idx + 1}", data=np.asarray(mon._stock))
            monitor_names.append(type(mon).__name__)
        h5f.attrs["monitor_names"] = json.dumps(monitor_names)
        h5f.create_dataset(
            "integrator_noise_rng_state_keys",
            data=np.ascontiguousarray(rng_keys, dtype=np.uint32),
        )
        h5f.attrs["integrator_noise_rng_state_algo"] = str(rng_algo)
        h5f.attrs["integrator_noise_rng_state_pos"] = int(rng_pos)
        h5f.attrs["integrator_noise_rng_state_has_gauss"] = int(rng_has_gauss)
        h5f.attrs["integrator_noise_rng_state_cached_gauss"] = float(rng_cached_gauss)

    # Reload strictly from HDF5 into a fresh Simulator with decoy IC & decoy seed.
    sim_b = _build_sim(ic_decoy, noise_seed=99999)
    with h5py.File(h5_path, "r") as h5f:
        sim_b.history.initialize(np.asarray(h5f["history"][()]))
        sim_b.current_step = int(h5f.attrs["current_step"])
        sim_b.current_state = np.asarray(h5f["current_state"][()]).copy()
        loaded_names = json.loads(h5f.attrs["monitor_names"])
        assert loaded_names == [type(m).__name__ for m in sim_b.monitors]
        for idx, mon in enumerate(sim_b.monitors):
            mon._stock = np.asarray(h5f[f"monitor_stock_{idx + 1}"][()]).copy()
        sim_b.integrator.noise.random_stream.set_state(
            (
                str(h5f.attrs["integrator_noise_rng_state_algo"]),
                np.ascontiguousarray(
                    h5f["integrator_noise_rng_state_keys"][()], dtype=np.uint32
                ),
                int(h5f.attrs["integrator_noise_rng_state_pos"]),
                int(h5f.attrs["integrator_noise_rng_state_has_gauss"]),
                float(h5f.attrs["integrator_noise_rng_state_cached_gauss"]),
            )
        )

    part2_out = run_classic_slice(sim_b, n_steps=n_part2)
    assert sim_b.current_step == sim_ir_unsplit.current_step

    combined_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_out)
    ]

    # Bitwise match against unsplit run_classic_slice.
    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(ir_unsplit_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_u, err_msg=f"H5 monitor {mi} time vs unsplit IR")
        np.testing.assert_array_equal(y_c, y_u, err_msg=f"H5 monitor {mi} data vs unsplit IR")
    np.testing.assert_array_equal(sim_b.current_state, sim_ir_unsplit.current_state)
    np.testing.assert_array_equal(sim_b.history.buffer, sim_ir_unsplit.history.buffer)
    np.testing.assert_array_equal(
        sim_b.monitors[1]._stock, sim_ir_unsplit.monitors[1]._stock
    )
    _assert_mt_state_equal(
        sim_b.integrator.noise.random_stream.get_state(),
        sim_ir_unsplit.integrator.noise.random_stream.get_state(),
        msg="H5 final RNG state vs unsplit IR",
    )

    # Tight float32 match + bit-for-bit RNG parity against unsplit classic Python oracle.
    for mi, ((t_py, y_py), (t_c, y_c)) in enumerate(zip(py_ref_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_py)
        np.testing.assert_allclose(
            y_c, y_py, rtol=1e-4, atol=1e-5, err_msg=f"H5 monitor {mi} vs classic Python"
        )
    _assert_mt_state_equal(
        sim_b.integrator.noise.random_stream.get_state(),
        sim_py_ref.integrator.noise.random_stream.get_state(),
        msg="H5 final RNG state vs classic Python",
    )

    # Also test tvb_framework SimulationHistory / SimulationHistoryH5 directly if available.
    try:
        from tvb.core.entities.file.simulator.simulation_history_h5 import (
            SimulationHistory,
            SimulationHistoryH5,
        )
    except ImportError:
        return

    fw_h5_path = str(tmp_path / "stochastic_sim_history_fw.h5")
    sim_hist_out = SimulationHistory()
    sim_hist_out.populate_from(sim_a)
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.store(sim_hist_out)

    sim_hist_in = SimulationHistory()
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.load_into(sim_hist_in)

    sim_c = _build_sim(ic_decoy, noise_seed=99999)
    sim_hist_in.fill_into(sim_c)
    part2_fw_out = run_classic_slice(sim_c, n_steps=n_part2)
    combined_fw_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_fw_out)
    ]
    for mi, ((t_u, y_u), (t_f, y_f)) in enumerate(zip(ir_unsplit_out, combined_fw_out)):
        np.testing.assert_array_equal(t_f, t_u)
        np.testing.assert_array_equal(y_f, y_u)
    _assert_mt_state_equal(
        sim_c.integrator.noise.random_stream.get_state(),
        sim_ir_unsplit.integrator.noise.random_stream.get_state(),
        msg="Framework H5 final RNG state vs unsplit IR",
    )
