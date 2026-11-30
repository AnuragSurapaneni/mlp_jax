"""Case-agnostic pointwise Navier--Stokes residuals, differentiable in model parameters.

Coordinates: (x, y[, z][, t], operating_conditions...). Primitive fields:
(u, v[, w], p) or (rho, u, v[, w], p). All values must use one consistent
system of dimensional or nondimensional units. 2D means planar 3D physics,
not axisymmetry; the compressible Stokes stress therefore retains 2/3.
"""

from dataclasses import asdict, dataclass
import jax
import jax.numpy as jnp
import numpy as np


def _validate(dim, values, nonnegative=()):
    if dim not in (2, 3):
        raise ValueError("Spatial dimension must be 2 or 3")
    for name, value in values.items():
        if not np.isfinite(value) or value < 0 or (value == 0 and name not in nonnegative):
            raise ValueError(f"Invalid physical parameter: {name}")


@dataclass(frozen=True)
class _Equations:
    dim: int = 2
    unsteady: bool = False

    @property
    def equations(self):
        raise NotImplementedError

    def point_residual(self, field, point):
        raise NotImplementedError

    @property
    def coordinates(self):
        return (*("x", "y", "z")[: self.dim], *(("t",) if self.unsteady else ()))

    def residuals(self, field, points, source=None):
        """Return named arrays; optional source(point) follows equation ordering."""
        points = jnp.asarray(points)
        if points.ndim != 2 or not len(points) or points.shape[1] < len(self.coordinates):
            raise ValueError("Expected nonempty coordinate rows with optional trailing conditions")
        values = jax.vmap(lambda point: self.point_residual(field, point))(points)
        if source is not None:
            forcing = jax.vmap(source)(points)
            if forcing.shape != values.shape:
                raise ValueError("Source must match residual equation count")
            values = values - forcing
        return dict(zip(self.equations, values.T))

    def get_config(self):
        return {"type": type(self).__name__, **asdict(self)}


@dataclass(frozen=True)
class IncompressibleNS(_Equations):
    dim: int = 2
    unsteady: bool = False
    density: float = 1.0
    viscosity: float = 0.01

    def __post_init__(self):
        _validate(self.dim, {"density": self.density, "viscosity": self.viscosity}, ("viscosity",))

    @property
    def fields(self):
        return (*("u", "v", "w")[: self.dim], "p")

    @property
    def equations(self):
        return ("continuity", *(f"momentum_{x}" for x in ("x", "y", "z")[: self.dim]))

    def point_residual(self, field, point):
        q = field(point)
        if q.shape != (self.dim + 1,):
            raise ValueError("Incompressible field must return velocity components then pressure")
        jac = jax.jacfwd(field)(point)
        hess = jax.jacfwd(jax.jacfwd(field))(point)
        grad_u = jac[: self.dim, : self.dim]
        lap_u = jnp.trace(hess[: self.dim, : self.dim, : self.dim], axis1=1, axis2=2)
        dt = jac[: self.dim, self.dim] if self.unsteady else jnp.zeros_like(q[: self.dim])
        momentum = (
            dt
            + grad_u @ q[: self.dim]
            + jac[self.dim, : self.dim] / self.density
            - self.viscosity / self.density * lap_u
        )
        return jnp.concatenate([jnp.trace(grad_u)[None], momentum])


@dataclass(frozen=True)
class CompressibleNS(_Equations):
    dim: int = 2
    unsteady: bool = False
    gamma: float = 1.4
    gas_constant: float = 287.05
    viscosity: float = 1.8e-5
    conductivity: float = 0.025

    def __post_init__(self):
        _validate(
            self.dim,
            {
                "gas_constant": self.gas_constant,
                "viscosity": self.viscosity,
                "conductivity": self.conductivity,
            },
            ("viscosity", "conductivity"),
        )
        if not np.isfinite(self.gamma) or self.gamma <= 1:
            raise ValueError("gamma must be finite and greater than one")

    @property
    def fields(self):
        return ("rho", *("u", "v", "w")[: self.dim], "p")

    @property
    def equations(self):
        return ("continuity", *(f"momentum_{x}" for x in ("x", "y", "z")[: self.dim]), "energy")

    def conserved(self, q):
        rho, u, p = q[0], q[1 : 1 + self.dim], q[-1]
        energy = p / (self.gamma - 1) + 0.5 * rho * jnp.dot(u, u)
        return jnp.concatenate([rho[None], rho * u, energy[None]])

    def flux(self, field, point):
        q = field(point)
        rho, u, p = q[0], q[1 : 1 + self.dim], q[-1]
        grad = jax.jacfwd(field)(point)[:, : self.dim]
        grad_u = grad[1 : 1 + self.dim]
        stress = self.viscosity * (
            grad_u + grad_u.T - (2 / 3) * jnp.trace(grad_u) * jnp.eye(self.dim, dtype=q.dtype)
        )
        grad_temperature = (grad[-1] / rho - p * grad[0] / rho**2) / self.gas_constant
        energy = self.conserved(q)[-1]
        momentum_flux = rho * jnp.outer(u, u) + p * jnp.eye(self.dim) - stress
        energy_flux = (energy + p) * u - stress @ u - self.conductivity * grad_temperature
        return jnp.concatenate([(rho * u)[None], momentum_flux, energy_flux[None]], axis=0)

    def point_residual(self, field, point):
        q = field(point)
        if q.shape != (self.dim + 2,):
            raise ValueError("Compressible field must return density, velocity, pressure")
        jac_flux = jax.jacfwd(lambda x: self.flux(field, x))(point)
        divergence = jnp.einsum("ijj->i", jac_flux[:, :, : self.dim])
        if self.unsteady:
            divergence = (
                divergence + jax.jacfwd(lambda x: self.conserved(field(x)))(point)[:, self.dim]
            )
        return divergence


def equations_from_config(config):
    config = dict(config)
    kind = config.pop("type")
    choices = {"IncompressibleNS": IncompressibleNS, "CompressibleNS": CompressibleNS}
    if kind not in choices:
        raise ValueError(f"Unknown equation type: {kind}")
    return choices[kind](**config)


@dataclass(frozen=True)
class ReferenceScales:
    """Physical reference scales, independent of statistical network normalization.

    Pressure scale is rho*U**2 and time scale L/U. Temperature scale is explicit.
    Convert data with coordinates(), primitives(); convert material constants
    with equations(). Both conversions must be applied together.
    """

    length: float = 1.0
    velocity: float = 1.0
    density: float = 1.0
    temperature: float = 1.0

    def __post_init__(self):
        _validate(2, asdict(self))

    def coordinates(self, points, dim=2, unsteady=False):
        _validate(dim, {})
        factors = [self.length] * dim + ([self.length / self.velocity] if unsteady else [])
        points = jnp.asarray(points)
        if points.shape[-1] < len(factors):
            raise ValueError("Missing coordinate columns")
        factors += [1.0] * (points.shape[-1] - len(factors))
        return points / jnp.asarray(factors)

    def primitives(self, values, equations):
        factors = [self.density] if isinstance(equations, CompressibleNS) else []
        factors += [self.velocity] * equations.dim + [self.density * self.velocity**2]
        if jnp.shape(values)[-1] != len(factors):
            raise ValueError("Primitive field count does not match equations")
        return jnp.asarray(values) / jnp.asarray(factors)

    def equations(self, equations):
        config = equations.get_config()
        config["viscosity"] /= self.density * self.velocity * self.length
        if isinstance(equations, CompressibleNS):
            config["gas_constant"] *= self.temperature / self.velocity**2
            config["conductivity"] *= self.temperature / (
                self.density * self.velocity**3 * self.length
            )
        else:
            config["density"] /= self.density
        return equations_from_config(config)
