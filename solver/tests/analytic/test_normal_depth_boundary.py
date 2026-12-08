"""Normal-depth outflow boundary (DamAstra): a uniform channel strip fed at a constant unit discharge must settle
at Manning's normal depth h_n = (q n / sqrt(S))^(3/5), with the downstream normal-depth boundary holding it there.
Twin test: NumPy reference and Metal (MLX) must agree and both must reach h_n."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest
from damastra.core.backends import get_array_backend
from damastra.core.config import BackendConfig
from damastra.core.triangular_backend import (TriangularSurfaceForcing, TriangularSurfaceState,
    build_triangular_surface_topology, stable_triangular_timestep_s, step_triangular_surface,
    triangular_topology_to_backend, BOUNDARY_NORMAL_DEPTH)

L, W, DX = 1000.0, 100.0, 20.0
S0, N_MAN, Q = 0.002, 0.03, 2.0          # bed slope, Manning n, unit discharge m2/s


def _run(backend_name, seconds=3600.0, east_code=BOUNDARY_NORMAL_DEPTH, h0_factor=2.0):
    backend = get_array_backend(BackendConfig(name=backend_name)); xp = backend.xp
    xs = np.arange(0.0, L + 1e-9, DX); ys = np.arange(0.0, W + 1e-9, DX)
    X, Y = np.meshgrid(xs, ys, indexing='ij'); nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    cen = nodes[tris].mean(axis=1); bed = 10.0 - S0 * cen[:, 0]
    th = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=bed, manning_n=N_MAN, boundary_mode='closed'), spatial_order=1)
    code = np.array(th.boundary_code).copy(); bnd = np.nonzero(np.asarray(th.edge_right_cell) < 0)[0]
    east = bnd[np.asarray(th.edge_normal_x)[bnd] > 0.5]; code[east] = east_code
    th = replace(th, boundary_code=code)
    k = np.zeros(code.shape[0], np.float32); k[east] = np.sqrt(S0) / N_MAN
    topo = triangular_topology_to_backend(th, backend)
    area = np.asarray(th.cell_area_m2, np.float64)
    inflow_cells = cen[:, 0] < DX                                           # first column of cells receives q * W
    rate = np.where(inflow_cells, Q * W / area[inflow_cells].sum(), 0.0).astype(np.float32)
    h_n = (Q * N_MAN / np.sqrt(S0)) ** 0.6
    z = xp.zeros((tris.shape[0],), dtype=xp.float32)
    st = TriangularSurfaceState(h_m=xp.array(np.full(tris.shape[0], h0_factor * h_n, np.float32)), hu_m2ps=z, hv_m2ps=z)
    forcing = TriangularSurfaceForcing(rainfall_rate_mps=xp.array(rate), boundary_stage_m=xp.array(k))
    t = 0.0; n = 0
    while t < seconds:
        dt = min(float(stable_triangular_timestep_s(topo, st, cfl=0.45)), 2.0)
        st, _ = step_triangular_surface(st, topo, forcing, timestep_s=dt); t += dt; n += 1
        if backend_name == 'mlx' and n % 200 == 0: xp.eval(st.h_m)
    h = np.array(st.h_m); east_cells = cen[:, 0] > L - 2 * DX
    return h_n, float(h[east_cells].mean()), float(h[cen[:, 0] > L / 2].mean())


def test_normal_depth_numpy():
    h_n, h_east, h_mid = _run('numpy')
    assert abs(h_east - h_n) / h_n < 0.03 and abs(h_mid - h_n) / h_n < 0.03


def test_normal_depth_metal_twin():
    pytest.importorskip('mlx.core')
    h_n, h_east, h_mid = _run('mlx')
    h_np = _run('numpy')[1]
    assert abs(h_east - h_n) / h_n < 0.03
    assert abs(h_east - h_np) < 0.02          # Metal and NumPy agree


def test_negative_control_transmissive_does_not_hold_normal_depth():
    """Starting from 2 x h_n, a plain transmissive boundary must NOT settle at the normal depth here, so the
    test above can fail when the normal-depth boundary is wrong (it is not a check that cannot fail)."""
    h_n, h_east, _ = _run('numpy', east_code=1)
    assert abs(h_east - h_n) / h_n > 0.05
