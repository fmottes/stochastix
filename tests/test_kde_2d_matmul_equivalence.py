import importlib

import jax.numpy as jnp
import pytest

kde_2d_module = importlib.import_module('stochastix.analysis.kde_2d')


def _probs_reference_old(
    x1_data: jnp.ndarray,
    x2_data: jnp.ndarray,
    grid1_data: jnp.ndarray,
    grid2_data: jnp.ndarray,
    w_data: jnp.ndarray | None,
    grid_step1_data: jnp.ndarray,
    grid_step2_data: jnp.ndarray,
    bw_data: jnp.ndarray,
    alpha_eff_data: jnp.ndarray,
    *,
    density: bool,
    kernel_fn,
) -> jnp.ndarray:
    x1_b = x1_data[:, None]
    grid1_b = grid1_data[None, :]
    x2_b = x2_data[:, None]
    grid2_b = grid2_data[None, :]

    scale1 = grid_step1_data * bw_data
    dist1 = jnp.abs(x1_b - grid1_b) / scale1
    kernel_vals1 = kernel_fn(dist1, grid1_data.dtype)

    scale2 = grid_step2_data * bw_data
    dist2 = jnp.abs(x2_b - grid2_b) / scale2
    kernel_vals2 = kernel_fn(dist2, grid2_data.dtype)

    row_sum1 = jnp.sum(kernel_vals1, axis=1, keepdims=True)
    row_sum1 = jnp.where(
        row_sum1 > 0,
        row_sum1,
        jnp.asarray(1.0, dtype=kernel_vals1.dtype),
    )
    kernel_vals1 = kernel_vals1 / row_sum1

    row_sum2 = jnp.sum(kernel_vals2, axis=1, keepdims=True)
    row_sum2 = jnp.where(
        row_sum2 > 0,
        row_sum2,
        jnp.asarray(1.0, dtype=kernel_vals2.dtype),
    )
    kernel_vals2 = kernel_vals2 / row_sum2

    joint_kernel = kernel_vals1[:, :, None] * kernel_vals2[:, None, :]
    if w_data is None:
        counts = jnp.sum(joint_kernel, axis=0)
    else:
        counts = jnp.sum(joint_kernel * w_data[:, None, None], axis=0)

    if not density:
        return counts

    n_eff = jnp.sum(counts)
    alpha = jnp.asarray(alpha_eff_data, dtype=counts.dtype)
    n_bins = jnp.asarray(counts.size, dtype=counts.dtype)
    denom = n_eff + alpha * n_bins
    denom = jnp.where(denom > 0, denom, jnp.asarray(1.0, dtype=counts.dtype))
    pmf_smoothed = (counts + alpha) / denom
    return pmf_smoothed / (grid_step1_data * grid_step2_data)


@pytest.mark.parametrize('kernel', ['triangular', 'gaussian', 'wendland_c2'])
@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('weighted', [False, True])
def test_kde_2d_probs_matches_old_broadcast_reference(
    kernel: str, density: bool, weighted: bool
):
    x1 = jnp.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=jnp.float32)
    x2 = jnp.array([3.0, 2.5, 1.0, 0.5, -1.0], dtype=jnp.float32)
    w = jnp.array([1.0, 0.2, 3.0, 0.5, 2.0], dtype=jnp.float32) if weighted else None
    grid1 = jnp.linspace(-1.0, 6.0, 17, dtype=jnp.float32)
    grid2 = jnp.linspace(-2.0, 4.0, 13, dtype=jnp.float32)
    grid_step1 = jnp.maximum(grid1[1] - grid1[0], jnp.asarray(1e-6, dtype=grid1.dtype))
    grid_step2 = jnp.maximum(grid2[1] - grid2[0], jnp.asarray(1e-6, dtype=grid2.dtype))
    bw = jnp.asarray(1.0, dtype=jnp.float32)
    alpha = jnp.asarray(0.1 / float(grid1.size * grid2.size), dtype=jnp.float32)
    kernel_fn = kde_2d_module._resolve_kernel_function(kernel)

    got = kde_2d_module._probs(
        x1_data=x1,
        x2_data=x2,
        grid1_data=grid1,
        grid2_data=grid2,
        w_data=w,
        grid_step1_data=grid_step1,
        grid_step2_data=grid_step2,
        bw_data=bw,
        alpha_eff_data=alpha,
        density=density,
        kernel_fn=kernel_fn,
    )
    expected = _probs_reference_old(
        x1_data=x1,
        x2_data=x2,
        grid1_data=grid1,
        grid2_data=grid2,
        w_data=w,
        grid_step1_data=grid_step1,
        grid_step2_data=grid_step2,
        bw_data=bw,
        alpha_eff_data=alpha,
        density=density,
        kernel_fn=kernel_fn,
    )

    assert jnp.allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('kernel', ['triangular', 'wendland_c2'])
@pytest.mark.parametrize('bw', [0.8, 1.0, 1.5, 2.3])
@pytest.mark.parametrize('weighted', [False, True])
def test_compact_local_stencil_matches_dense_values_and_grads(
    kernel: str, bw: float, weighted: bool
):
    import jax

    kde_1d_module = importlib.import_module('stochastix.analysis.kde_1d')

    # Include interior, boundary, exact grid points, and out-of-bounds samples
    x1 = jnp.array([-5.0, 0.0, 0.3, 4.7, 10.0, 15.0, 25.0, 40.0], dtype=jnp.float32)
    x2 = jnp.array([25.0, 19.9, 10.0, 5.2, 0.0, -3.0, 12.5, 7.1], dtype=jnp.float32)
    w = (
        jnp.array([1.0, 0.5, 2.0, 1.5, 0.8, 1.2, 0.4, 3.0], dtype=jnp.float32)
        if weighted
        else None
    )
    grid1 = jnp.linspace(0.0, 20.0, 41, dtype=jnp.float32)
    grid2 = jnp.linspace(0.0, 20.0, 35, dtype=jnp.float32)
    gs1 = grid1[1] - grid1[0]
    gs2 = grid2[1] - grid2[0]
    bw_arr = jnp.asarray(bw, dtype=jnp.float32)
    alpha = jnp.asarray(0.05, dtype=jnp.float32)
    kfn = kde_1d_module._resolve_kernel_function(kernel)
    radius = kde_1d_module._local_stencil_radius(kernel, bw)
    assert radius is not None

    with jax.debug_nans(True):
        # 1D parity (values + grads)
        v1_dense = kde_1d_module._probs(
            x1, grid1, w, gs1, bw_arr, alpha, density=True, kernel_fn=kfn
        )
        v1_local = kde_1d_module._probs_local(
            x1,
            grid1,
            w,
            gs1,
            bw_arr,
            alpha,
            density=True,
            radius=radius,
            kernel_fn=kfn,
        )
        assert jnp.allclose(v1_local, v1_dense, rtol=1e-5, atol=1e-6)

        probe1 = jnp.linspace(0.1, 1.0, grid1.size, dtype=jnp.float32)
        g1_dense = jax.grad(
            lambda z: jnp.dot(
                kde_1d_module._probs(
                    z, grid1, w, gs1, bw_arr, alpha, density=True, kernel_fn=kfn
                ),
                probe1,
            )
        )(x1)
        g1_local = jax.grad(
            lambda z: jnp.dot(
                kde_1d_module._probs_local(
                    z,
                    grid1,
                    w,
                    gs1,
                    bw_arr,
                    alpha,
                    density=True,
                    radius=radius,
                    kernel_fn=kfn,
                ),
                probe1,
            )
        )(x1)
        assert jnp.allclose(g1_local, g1_dense, rtol=1e-4, atol=1e-5)

        # 2D parity (values + grads)
        v2_dense = kde_2d_module._probs(
            x1,
            x2,
            grid1,
            grid2,
            w,
            gs1,
            gs2,
            bw_arr,
            alpha,
            density=True,
            kernel_fn=kfn,
        )
        v2_local = kde_2d_module._probs_local(
            x1,
            x2,
            grid1,
            grid2,
            w,
            gs1,
            gs2,
            bw_arr,
            alpha,
            density=True,
            radius=radius,
            kernel_fn=kfn,
        )
        assert jnp.allclose(v2_local, v2_dense, rtol=1e-5, atol=1e-6)

        probe2 = jnp.linspace(
            0.1, 1.0, grid1.size * grid2.size, dtype=jnp.float32
        ).reshape(grid1.size, grid2.size)
        g2_dense = jax.grad(
            lambda z: jnp.sum(
                kde_2d_module._probs(
                    z[0],
                    z[1],
                    grid1,
                    grid2,
                    w,
                    gs1,
                    gs2,
                    bw_arr,
                    alpha,
                    density=True,
                    kernel_fn=kfn,
                )
                * probe2
            )
        )((x1, x2))
        g2_local = jax.grad(
            lambda z: jnp.sum(
                kde_2d_module._probs_local(
                    z[0],
                    z[1],
                    grid1,
                    grid2,
                    w,
                    gs1,
                    gs2,
                    bw_arr,
                    alpha,
                    density=True,
                    radius=radius,
                    kernel_fn=kfn,
                )
                * probe2
            )
        )((x1, x2))
        assert jnp.allclose(g2_local[0], g2_dense[0], rtol=1e-4, atol=1e-5)
        assert jnp.allclose(g2_local[1], g2_dense[1], rtol=1e-4, atol=1e-5)


def test_wendland_c2_propagates_nan_and_handles_inf():
    kde_1d_module = importlib.import_module('stochastix.analysis.kde_1d')

    _, vals_nan = kde_1d_module.kde(
        jnp.array([1.0, jnp.nan, 3.0]),
        n_grid_points=20,
        min_max_vals=(0.0, 10.0),
        kernel='wendland_c2',
    )
    assert jnp.all(jnp.isnan(vals_nan))

    _, vals_inf = kde_1d_module.kde(
        jnp.array([1.0, jnp.inf, -jnp.inf, 3.0]),
        n_grid_points=20,
        min_max_vals=(0.0, 10.0),
        kernel='wendland_c2',
    )
    assert jnp.all(jnp.isfinite(vals_inf))


def test_kde_shifted_and_collapsed_float32_grids():
    kde_1d_module = importlib.import_module('stochastix.analysis.kde_1d')
    kde_common = importlib.import_module('stochastix.analysis._kde_common')

    # Shifted float32 grid where grid[1] - grid[0] suffers catastrophic cancellation
    x_shifted = jnp.array([1000.1, 1000.4, 1000.7, 1000.9], dtype=jnp.float32)
    grid, vals = kde_1d_module.kde(
        x_shifted,
        n_grid_points=1000,
        min_max_vals=(1000.0, 1001.0),
        kernel='triangular',
        bw_multiplier=1.5,
        density=False,
    )
    grid_step = (grid[-1] - grid[0]) / jnp.asarray(999, dtype=grid.dtype)
    dense = kde_1d_module._probs(
        x_shifted,
        grid,
        jnp.ones_like(x_shifted),
        grid_step,
        jnp.asarray(1.5, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        density=False,
        kernel_fn=kde_common._resolve_kernel_function('triangular'),
    )
    assert jnp.allclose(vals, dense, rtol=1e-4, atol=1e-5)
    assert jnp.isclose(jnp.sum(vals), 4.0, atol=1e-4)

    # Collapsed float32 grid where max_val > min_val in float64 but identical in float32
    _, vals_collapsed = kde_1d_module.kde(
        jnp.array([1e8], dtype=jnp.float32),
        n_grid_points=5,
        min_max_vals=(1e8, 1e8 + 1e-3),
        kernel='triangular',
        density=False,
    )
    assert jnp.allclose(vals_collapsed, jnp.full((5,), 0.2, dtype=jnp.float32))
