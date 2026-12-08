"""Level-dependent (subgrid) cell storage: lake at rest over bumpy ground, mass conservation, NumPy/Metal twin."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest
from damastra.core.backends import get_array_backend
from damastra.core.config import BackendConfig
from damastra.core.triangular_backend import (TriangularSurfaceForcing, TriangularSurfaceState,
    build_triangular_surface_topology, stable_triangular_timestep_s, step_triangular_surface, triangular_topology_to_backend)
from damastra.subgrid import curves_from_tables, to_backend, step_subgrid

NX, NY, DX = 12, 8, 60.0


def _setup(seed=3):
    rng = np.random.default_rng(seed)
    xs = np.arange(NX + 1) * DX; ys = np.arange(NY + 1) * DX
    X, Y = np.meshgrid(xs, ys, indexing='ij'); nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]).astype(np.int64)
    ncell = NX * NY; tri_cell = np.concatenate([np.arange(ncell), np.arange(ncell)])
    sub = 5.0 + rng.uniform(0.0, 1.2, (ncell, 64)) + 0.002 * np.repeat(np.arange(NX), NY)[:, None] * 0      # bumpy 5.0-6.2 m
    zlow = sub.min(axis=1)
    tables = []
    for i in range(ncell):
        E = np.linspace(zlow[i], 7.5, 40); V = np.array([np.maximum(e - sub[i], 0.0).mean() * DX * DX for e in E]); tables.append((E, V))
    cell_area = np.full(ncell, DX * DX)
    return nodes, tris, tri_cell, zlow, tables, cell_area


def _run(backend_name, level, steps=600):
    backend = get_array_backend(BackendConfig(name=backend_name)); xp = backend.xp
    nodes, tris, tri_cell, zlow, tables, cell_area = _setup()
    cur = to_backend(curves_from_tables(tables, zlow, cell_area), xp)
    # per-triangle curves = parent cell's curves
    from damastra.subgrid import SubgridCurves
    cur = SubgridCurves(*(a[xp.array(tri_cell.astype(np.int32))] for a in (cur.w_lo, cur.dw, cur.slope, cur.slope_top, cur.w_top)))
    th = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=zlow[tri_cell], manning_n=0.04, boundary_mode='closed'), spatial_order=2)
    topo = triangular_topology_to_backend(th, backend)
    H0 = np.maximum(level - zlow[tri_cell], 0.0)
    cur_h = SubgridCurves(*(np.array(a) for a in (cur.w_lo, cur.dw, cur.slope, cur.slope_top, cur.w_top)))
    w0 = cur_h.w_of_H_host(H0)
    z = xp.zeros((tris.shape[0],), dtype=xp.float32)
    st = TriangularSurfaceState(h_m=xp.array(w0.astype(np.float32)), hu_m2ps=z, hv_m2ps=z)
    zlow_d = xp.array(zlow[tri_cell].astype(np.float32))
    area = np.asarray(th.cell_area_m2, np.float64); vol0 = float((w0 * area).sum())
    forcing = TriangularSurfaceForcing()
    for n in range(steps):
        dt = min(float(stable_triangular_timestep_s(topo, st, cfl=0.45)), 2.0)
        st, Hn, _ = step_subgrid(st, topo, forcing, dt, cur, zlow_d, xp, lambda s, t, f, d: step_triangular_surface(s, t, f, d))
        if backend_name == 'mlx' and n % 50 == 0: xp.eval(st.h_m, st.hu_m2ps)
    w = np.array(st.h_m, np.float64); H = np.array(cur.H_of_w(st.h_m, xp), np.float64)
    wet = H > 1e-4
    eta = zlow[tri_cell] + H
    return dict(vol_rel=float((w * area).sum() / vol0 - 1.0), eta_spread=float(np.ptp(eta[wet])), eta_mean=float(eta[wet].mean()),
                speed=float(np.abs(np.array(st.hu_m2ps)).max()), n_wet=int(wet.sum()), n=int(wet.size), H=H, eta=eta, w=w)


@pytest.mark.parametrize("level", [7.0, 5.7])        # fully wet, and partly wet (only the low cells hold water)
def test_lake_at_rest_numpy(level):
    r = _run('numpy', level)
    assert abs(r['vol_rel']) < 1e-6
    assert r['eta_spread'] < 2e-3 and r['speed'] < 5e-3


def test_lake_at_rest_metal_twin():
    pytest.importorskip('mlx.core')
    a = _run('numpy', 5.7); b = _run('mlx', 5.7)
    assert abs(b['vol_rel']) < 5e-6 and b['eta_spread'] < 3e-3
    assert abs(a['eta_mean'] - b['eta_mean']) < 2e-3


def test_negative_control_constant_bed_is_not_level_equivalent():
    """A plain tank (slope 1: w = H) holds a different volume at the same level than the subgrid table does; if the tables were
    ignored the conserved volume would come out wrong, so this checks that the curve is really being used."""
    r = _run('numpy', 5.7)
    nodes, tris, tri_cell, zlow, tables, cell_area = _setup()
    tank_vol = float((np.maximum(5.7 - zlow[tri_cell], 0.0) * (DX * DX / 2.0)).sum())
    sub_vol = float((r['w'] * (DX * DX / 2.0)).sum())
    assert abs(tank_vol - sub_vol) / sub_vol > 0.03


def _pour(backend_name, steps=1500, q_m3s=40.0):
    """Dry bumpy ground, a source in one cell, closed walls: the stored volume must equal the injected volume."""
    backend = get_array_backend(BackendConfig(name=backend_name)); xp = backend.xp
    nodes, tris, tri_cell, zlow, tables, cell_area = _setup()
    from damastra.subgrid import SubgridCurves
    cur = to_backend(curves_from_tables(tables, zlow, cell_area), xp)
    cur = SubgridCurves(*(a[xp.array(tri_cell.astype(np.int32))] for a in (cur.w_lo, cur.dw, cur.slope, cur.slope_top, cur.w_top)))
    th = replace(build_triangular_surface_topology(nodes, tris, bed_elevation_m=zlow[tri_cell], manning_n=0.04, boundary_mode='closed'), spatial_order=2)
    topo = triangular_topology_to_backend(th, backend)
    area = np.asarray(th.cell_area_m2, np.float64)
    rate = np.zeros(tris.shape[0], np.float32); rate[0] = q_m3s / area[0]
    zlow_d = xp.array(zlow[tri_cell].astype(np.float32))
    z = xp.zeros((tris.shape[0],), dtype=xp.float32)
    st = TriangularSurfaceState(h_m=z, hu_m2ps=z, hv_m2ps=z)
    forcing = TriangularSurfaceForcing(rainfall_rate_mps=xp.array(rate)); t = 0.0
    for n in range(steps):
        dt = min(float(stable_triangular_timestep_s(topo, st, cfl=0.45)), 2.0)
        st, Hn, _ = step_subgrid(st, topo, forcing, dt, cur, zlow_d, xp, lambda s, tt, f, d: step_triangular_surface(s, tt, f, d)); t += dt
        if backend_name == 'mlx' and n % 50 == 0: xp.eval(st.h_m)
    w = np.array(st.h_m, np.float64)
    return float((w * area).sum()), q_m3s * t, float(w.min()), int((np.array(Hn) > 0.01).sum())


def test_pour_onto_dry_ground_conserves_volume_numpy():
    v, injected, wmin, nwet = _pour('numpy')
    assert abs(v - injected) / injected < 1e-4 and wmin >= 0.0 and nwet > 3


def test_pour_onto_dry_ground_conserves_volume_metal():
    pytest.importorskip('mlx.core')
    v, injected, wmin, nwet = _pour('mlx')
    assert abs(v - injected) / injected < 2e-4 and wmin >= 0.0
