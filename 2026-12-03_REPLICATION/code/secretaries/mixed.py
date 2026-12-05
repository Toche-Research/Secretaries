"""The symmetric mixed equilibrium, as a shooting problem.

With F the common atomless distribution of thresholds, an employer who plays z earns

    Pi(z | F) = z A(z) - ln(z) B(z),   A(z) = int_z^1 (1-F(w))/w dw,   B(z) = int_0^z F(w) dw,

the first term for the orders in which the opponent's threshold is above z (so the player leads)
and the second for those in which it is below (so the player follows). Differentiating,

    Pi'(z) = A(z) - (1 - F(z)) - B(z)/z - ln(z) F(z),                                        (*)

and differentiating again, with A'(z) = -(1-F(z))/z and B'(z) = F(z), removes both integrals:

    F'(z) = [ (1 + F(z))/z - B(z)/z^2 ] / (1 - ln z),      B'(z) = F(z).

On an interval support [a, b] the conditions at the lower endpoint are F(a) = B(a) = 0, which make
F'(a) = 1/(a(1 - ln a)); the second-order system then carries one free constant, the endpoint a
itself. Evaluating (*) at z = a kills the constant: Pi'(a) = 0 requires A(a) = 1, that is

    int_a^b (1 - F(w))/w dw = 1.                                                            (**)

So the construction is a one-dimensional shooting problem: integrate from a to the b where F
reaches 1, and move a until (**) holds.

Two facts fall out and are worth stating. The equilibrium payoff is Pi(a) = a A(a) = a, so the
value of the game to each employer is the lower endpoint of the support. And since Pi' vanishes
identically on [a,b], Pi(b) = -ln(b) B(b) = b (ln b)^2 must equal a as well, with B(b) = -b ln b;
neither is imposed by the shooting, so both are reported as residuals.

Off the support the payoff is available in closed form, which settles the inequality the
equilibrium needs without any numerical search:

    z <= a:  F = 0 below z, so B(z) = 0 and A(z) = ln(a/z) + 1, giving Pi(z) = z(1 + ln(a/z)),
             whose derivative is ln(a/z) > 0: Pi climbs to a and is strictly below it;
    z >= b:  F = 1 above b, so A(z) = 0 and B(z) = -b ln b + z - b, giving
             Pi(z) = -ln(z) (z - b - b ln b), with Pi'(b) = 0.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def _rhs(z, u):
    F, B = u
    return [((1.0 + F) / z - B / (z * z)) / (1.0 - math.log(z)), F]


def shoot(a, zmax=0.999999, rtol=1e-12, atol=1e-14):
    """Integrate the system from the lower endpoint a to where F reaches 1.

    Returns (b, solution object). The event is F = 1; if F never reaches 1 before zmax the
    returned b is None.
    """
    def hit_one(z, u):
        return u[0] - 1.0
    hit_one.terminal = True
    hit_one.direction = 1.0
    sol = solve_ivp(_rhs, (a, zmax), [0.0, 0.0], events=hit_one, rtol=rtol, atol=atol,
                    dense_output=True, max_step=(zmax - a) / 50.0)
    b = float(sol.t_events[0][0]) if len(sol.t_events[0]) else None
    return b, sol


def residual(a, n=200001):
    """A(a) - 1: the shooting residual of condition (**)."""
    b, sol = shoot(a)
    if b is None:
        return None, None, None
    w = np.linspace(a, b, n)
    F = np.clip(sol.sol(w)[0], 0.0, 1.0)
    A = np.trapezoid((1.0 - F) / w, w)
    return A - 1.0, b, sol


def solve(lo=1e-4, hi=0.30, n=200001):
    """Find a by bisection on the residual of (**), and return everything the note needs."""
    def g(a):
        r, _, _ = residual(a, n)
        if r is None:
            raise RuntimeError('F never reached 1 for a = %g' % a)
        return r
    a = brentq(g, lo, hi, xtol=1e-14, rtol=1e-15)
    res, b, sol = residual(a, n)
    zs = np.linspace(a, b, n)
    F = np.clip(sol.sol(zs)[0], 0.0, 1.0)
    B = sol.sol(zs)[1]
    f = np.array([_rhs(z, (Fz, Bz))[0] for z, Fz, Bz in zip(zs, F, B)])
    return dict(a=a, b=b, residual=res, z=zs, F=F, B=B, f=f, sol=sol)


def pi_on_support(res, n=20001):
    """Pi(z) on [a,b] from the integral definition, to test that it really is constant."""
    a, b, sol = res['a'], res['b'], res['sol']
    zs = np.linspace(a, b, n)
    out = np.empty(n)
    fine = np.linspace(a, b, 200001)
    Ff = np.clip(sol.sol(fine)[0], 0.0, 1.0)
    for i, z in enumerate(zs):
        # A(z) = int_z^b (1-F)/w dw, since F = 1 above b
        m = fine >= z
        A = np.trapezoid((1.0 - Ff[m]) / fine[m], fine[m]) if m.sum() > 1 else 0.0
        B = float(sol.sol(z)[1])
        out[i] = z * A - math.log(z) * B
    return zs, out


def pi_off_support(res, zs):
    """Pi(z) for z outside [a,b], in closed form."""
    a, b = res['a'], res['b']
    Bb = -b * math.log(b)
    out = np.empty_like(zs)
    for i, z in enumerate(zs):
        if z <= a:
            out[i] = z * (1.0 + math.log(a / z))
        elif z >= b:
            out[i] = -math.log(z) * (Bb + z - b)
        else:
            out[i] = math.nan
    return out


def pi_against(z, res):
    """Pi(z | F) for any z in (0,1), support or not."""
    a, b, sol = res['a'], res['b'], res['sol']
    if z <= a:
        return z * (1.0 + math.log(a / z))
    if z >= b:
        return -math.log(z) * (-b * math.log(b) + z - b)
    fine = np.linspace(z, b, 100001)
    F = np.clip(sol.sol(fine)[0], 0.0, 1.0)
    A = np.trapezoid((1.0 - F) / fine, fine)
    return z * A - math.log(z) * float(sol.sol(z)[1])


def cdf(res, z):
    """F evaluated anywhere in [0,1]."""
    a, b, sol = res['a'], res['b'], res['sol']
    z = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.where(z <= a, 0.0, 1.0)
    m = (z > a) & (z < b)
    if m.any():
        out[m] = np.clip(sol.sol(z[m])[0], 0.0, 1.0)
    return out
