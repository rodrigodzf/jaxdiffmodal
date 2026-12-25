"""Discrete derivatives for free, mirrored-delta modal releases."""

import jax
import jax.numpy as jnp


def _second(h, sign, singular, force, tangent):
    def linearise(state, params):
        q, delta, outgoing = state
        loss, curvature, b, offset, c, d, strength = params
        safe = jnp.where(singular, 1, b)
        x = sign * q + delta
        f = force(x)
        kick = -h * (strength * f)
        change = loss * delta - curvature * x + sign * b * kick
        y = sign * (delta + change)
        incoming = c * q + d * outgoing
        ratio = (y - offset * x) / safe
        v = jnp.where(singular, incoming + kick / 2, ratio - kick / 2)

        def push(ds, dp):
            dq, dd, do = ds
            dl, dk, db, da, dc, de, dw = dp
            dx = sign * dq + dd
            du = -h * (dw * f + strength * tangent(x, dx))
            dy = sign * (
                dd
                + (
                    dl * delta
                    + loss * dd
                    - dk * x
                    - curvature * dx
                    + sign * (db * kick + b * du)
                )
            )
            di = dc * q + c * dq + de * outgoing + d * do
            dr = (dy - da * x - offset * dx - ratio * db) / safe
            dv = jnp.where(singular, di + du / 2, dr - du / 2)
            return (dx, dy, di + du), (dx, dv)

        return ((x, y, incoming + kick), (x, v)), push

    return linearise


def _fourth(h, sign, singular, force, tangent):
    def linearise(state, params):
        q, v, delta, f = state
        loss, curvature, b, offset, c, d, strength, a_half, b_half, d_half = params
        safe = jnp.where(singular, 1, b)
        start = -(h / 6) * f
        outgoing = v + start
        mid = a_half * q + b_half * outgoing
        shifted = mid - (h**2 / 24) * (strength * force(mid))
        kick = -(2 * h / 3) * (strength * force(shifted))
        xq, xv = b_half * kick, d_half * kick
        u = delta + b * start
        free = sign * q + u
        inc = sign * (u + (loss * u - curvature * free))
        x = free + xq
        next_f = strength * force(x)
        end = -(h / 6) * next_f
        y = inc + (offset * xq + b * (xv + end))
        ratio = (inc - offset * free) / safe
        velocity = jnp.where(singular, d * outgoing + c * q, ratio) + xv + end

        def push(ds, dp):
            dq, dv, dd, df = ds
            dl, dk, db, da, dc, de, dw, dah, dbh, ddh = dp

            def df_at(position, direction):
                return dw * force(position) + strength * tangent(position, direction)

            ds0 = -(h / 6) * df
            do = dv + ds0
            dm = dah * q + a_half * dq + dbh * outgoing + b_half * do
            dz = dm - (h**2 / 24) * df_at(mid, dm)
            du_mid = -(2 * h / 3) * df_at(shifted, dz)
            dxq = dbh * kick + b_half * du_mid
            dxv = ddh * kick + d_half * du_mid
            du = dd + db * start + b * ds0
            dfree = sign * dq + du
            di = sign * (du + (dl * u + loss * du - dk * free - curvature * dfree))
            dx = dfree + dxq
            dn = df_at(x, dx)
            dend = -(h / 6) * dn
            dy = di + (da * xq + offset * dxq + db * (xv + end) + b * (dxv + dend))
            dr = (di - da * free - offset * dfree - ratio * db) / safe
            direct = de * outgoing + d * do + dc * q + c * dq
            velocity_dot = jnp.where(singular, direct, dr) + dxv + dend
            return (dx, velocity_dot, dy, dn), (dx, velocity_dot)

        return ((x, velocity, y, next_f), (x, velocity)), push

    return linearise


def _adjoint_scan(linearise, initial, params, count, unroll):
    """Transpose the explicit tangent map, recomputing stages from saved states."""

    def run(state, coefficients):
        def step(s, _):
            (new, output), _ = linearise(s, coefficients)
            return new, (s, output)

        _, (history, outputs) = jax.lax.scan(step, state, None, count, unroll=unroll)
        return outputs, (history, coefficients)

    @jax.custom_vjp
    def solve(state, coefficients):
        return run(state, coefficients)[0]

    def backward(residual, cotangents):
        history, coefficients = residual

        def reverse(carry, inputs):
            state_bar, total = carry
            state, output_bar = inputs
            _, push = linearise(state, coefficients)
            pull = jax.linear_transpose(push, state, coefficients)
            previous, contribution = pull((state_bar, output_bar))
            return (previous, jax.tree.map(jnp.add, total, contribution)), None

        zero = jax.tree.map(jnp.zeros_like, (initial, coefficients))
        return jax.lax.scan(
            reverse, zero, (history, cotangents), reverse=True, unroll=unroll
        )[0]

    solve.defvjp(run, backward)
    return solve(initial, params)
