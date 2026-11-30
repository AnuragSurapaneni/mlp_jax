"""Analytic checks independently exercise each differential/constitutive branch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mlp_jax import CompressibleNS, IncompressibleNS, ReferenceScales


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("unsteady", [False, True])
@pytest.mark.parametrize("compressible", [False, True])
def test_uniform_flow_is_an_exact_solution(dim, unsteady, compressible):
    eq = (CompressibleNS if compressible else IncompressibleNS)(dim=dim, unsteady=unsteady)
    q = ([1.2] if compressible else []) + [0.2] * dim + [2.0]
    points = jnp.ones((2, dim + int(unsteady)))
    residual = jax.jit(lambda x: eq.residuals(lambda _: jnp.array(q), x))(points)
    for value in residual.values():
        np.testing.assert_allclose(value, 0, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_incompressible_advection_pressure_and_viscous_diffusion(dim):
    eq = IncompressibleNS(dim=dim, density=2, viscosity=0.3)

    def field(point):
        x, y = point[:2]
        return jnp.array([x * x, -2 * x * y] + ([0.0] if dim == 3 else []) + [x + 2 * y])

    point = jnp.array([0.3, 0.4] + ([0.2] if dim == 3 else []))
    expected = [0, 2 * point[0] ** 3 + 0.5 - 0.3, 2 * point[0] ** 2 * point[1] + 1]
    if dim == 3:
        expected.append(0)
    np.testing.assert_allclose(eq.point_residual(field, point), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_incompressible_time_derivative_balances_pressure(dim):
    eq = IncompressibleNS(dim=dim, unsteady=True, density=2)

    def field(x):
        return jnp.concatenate([x[dim : dim + 1], jnp.zeros(dim - 1), (-2 * x[0])[None]])

    np.testing.assert_allclose(eq.point_residual(field, jnp.ones(dim + 1)), 0, atol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("unsteady", [False, True])
def test_compressible_shear_includes_viscous_energy_work(dim, unsteady):
    eq = CompressibleNS(dim=dim, unsteady=unsteady, viscosity=0.3, conductivity=0)

    def field(x):
        return jnp.concatenate([jnp.ones(1), (2 * x[1])[None], jnp.zeros(dim - 1), jnp.ones(1) * 3])

    expected = np.zeros(dim + 2)
    expected[-1] = -0.3 * 4
    np.testing.assert_allclose(
        eq.point_residual(field, jnp.ones(dim + int(unsteady))), expected, atol=2e-6, rtol=2e-6
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("unsteady", [False, True])
def test_compressible_heat_conduction_and_pressure_gradient(dim, unsteady):
    eq = CompressibleNS(dim=dim, unsteady=unsteady, gas_constant=2, conductivity=0.4)

    def field(x):
        return jnp.concatenate([jnp.ones(1), jnp.zeros(dim), (3 + jnp.sum(x[:dim] ** 2))[None]])

    point = jnp.ones(dim + int(unsteady)) * 0.2
    expected = [0] + [0.4] * dim + [-0.4 * dim]
    np.testing.assert_allclose(eq.point_residual(field, point), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_compressible_conservative_transport_with_variable_density(dim):
    eq = CompressibleNS(dim=dim, viscosity=0, conductivity=0)

    def field(x):
        return jnp.concatenate(
            [(1 + x[0])[None], jnp.array([2.0] + [0.0] * (dim - 1)), jnp.ones(1) * 3]
        )

    expected = [2, 4] + [0] * (dim - 1) + [4]
    np.testing.assert_allclose(
        eq.point_residual(field, jnp.ones(dim) * 0.2), expected, atol=2e-6, rtol=2e-6
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_compressible_unsteady_conserved_energy(dim):
    eq = CompressibleNS(dim=dim, unsteady=True, gamma=1.5)

    def field(x):
        return jnp.concatenate([jnp.ones(1), jnp.zeros(dim), (3 + x[dim])[None]])

    expected = np.zeros(dim + 2)
    expected[-1] = 2
    np.testing.assert_allclose(eq.point_residual(field, jnp.ones(dim + 1)), expected, atol=1e-6)


def test_planar_stokes_stress_retains_three_dimensional_bulk_correction():
    eq = CompressibleNS(viscosity=0.3, conductivity=0)

    # u=x, v=y: div(u)=2, so tau_xx=tau_yy=(2/3)*mu, not zero.
    def field(x):
        return jnp.array([1.0, x[0], x[1], 3.0])

    point = jnp.array([0.2, 0.4])
    # div((E+p)u)=2*(E+p)+|u|²; div(tau.u)=4*mu/3.
    energy = 3 / 0.4 + 0.5 * jnp.sum(point**2)
    expected_energy = 2 * (energy + 3) + jnp.sum(point**2) - 4 * 0.3 / 3
    np.testing.assert_allclose(
        eq.point_residual(field, point)[-1], expected_energy, atol=4e-6, rtol=2e-6
    )


@pytest.mark.parametrize("compressible", [False, True])
def test_reference_scaling_preserves_equations(compressible):
    scales = ReferenceScales(length=3, velocity=2, density=4, temperature=5)
    eq = (
        CompressibleNS(gas_constant=2, conductivity=0.4)
        if compressible
        else IncompressibleNS(density=4)
    )
    nondim = scales.equations(eq)
    field = (
        (lambda x: jnp.array([4.0, 0.0, 0.0, 8 + x[0] ** 2 + x[1] ** 2]))
        if compressible
        else (lambda x: jnp.array([x[1] ** 2, 0.0, x[0]]))
    )
    point = jnp.array([0.2, 0.4])

    def converted(x):
        return scales.primitives(field(x * scales.length), eq)

    actual = nondim.point_residual(converted, point / scales.length)
    factors = (
        ([4 * 2 / 3] + [4 * 4 / 3] * 2 + [4 * 8 / 3]) if compressible else ([2 / 3] + [4 / 3] * 2)
    )
    np.testing.assert_allclose(
        actual, eq.point_residual(field, point) / jnp.array(factors), atol=2e-6, rtol=2e-6
    )


def test_material_and_coordinate_validation():
    with pytest.raises(ValueError):
        CompressibleNS(gamma=1)
    with pytest.raises(ValueError):
        IncompressibleNS(density=0)
    with pytest.raises(ValueError):
        IncompressibleNS(dim=1)
    with pytest.raises(ValueError):
        ReferenceScales(velocity=-1)
    with pytest.raises(ValueError):
        IncompressibleNS(unsteady=True).residuals(lambda x: x, jnp.ones((2, 2)))


@pytest.mark.parametrize("dim", [2, 3])
def test_compressible_unsteady_mass_and_momentum(dim):
    eq = CompressibleNS(dim=dim, unsteady=True)
    velocity = jnp.arange(1, dim + 1, dtype=jnp.float32)

    def field(point):
        return jnp.concatenate([(1 + point[dim])[None], velocity, jnp.ones(1) * 3])

    expected = jnp.concatenate([jnp.ones(1), velocity, (0.5 * jnp.sum(velocity**2))[None]])
    np.testing.assert_allclose(
        eq.point_residual(field, jnp.ones(dim + 1)), expected, atol=2e-6, rtol=2e-6
    )


@pytest.mark.parametrize("compressible", [False, True])
def test_analytic_parameter_gradient_through_viscous_residual(compressible):
    mu = 0.3
    eq = (
        CompressibleNS(viscosity=mu, conductivity=0)
        if compressible
        else IncompressibleNS(viscosity=mu)
    )

    def objective(amplitude):
        def field(point):
            if compressible:
                return jnp.array([1.0, amplitude * point[1], 0.0, 3.0])
            return jnp.array([amplitude * point[1] ** 2, 0.0, 0.0])

        return jnp.sum(eq.point_residual(field, jnp.array([0.2, 0.4])) ** 2)

    amplitude = 0.7
    # Compressible shear: energy residual=-mu*a². Incompressible quadratic
    # shear: x-momentum residual=-2*mu*a. Both have zero advection.
    expected = 4 * mu**2 * amplitude**3 if compressible else 8 * mu**2 * amplitude
    np.testing.assert_allclose(jax.grad(objective)(amplitude), expected, atol=2e-6, rtol=2e-6)
