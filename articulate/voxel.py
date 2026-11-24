"""Solid voxelisation by per-column ray parity (exact for closed meshes)."""
from __future__ import annotations

import numpy as np


class Grid:
    def __init__(self, lo, pitch, shape):
        self.lo = np.asarray(lo, float)
        self.pitch = float(pitch)
        self.shape = tuple(int(s) for s in shape)

    def centers(self, idx=None):
        if idx is None:
            ii = np.indices(self.shape).reshape(3, -1).T
        else:
            ii = np.asarray(idx)
        return self.lo + (ii + 0.5) * self.pitch

    def axis(self, k):
        return self.lo[k] + (np.arange(self.shape[k]) + 0.5) * self.pitch

    def to_index(self, P):
        return np.floor((np.asarray(P) - self.lo) / self.pitch).astype(int)


def make_grid(bounds, pitch, pad=6):
    lo = bounds[0] - pad * pitch
    hi = bounds[1] + pad * pitch
    shape = np.ceil((hi - lo) / pitch).astype(int)
    return Grid(lo, pitch, shape)


def voxelize_solid(vertices, faces, grid: Grid):
    """Occupancy of voxel centres: cast +Z rays through each (x,y) column
    centre, collect crossings, fill by parity."""
    V = np.asarray(vertices, float)
    F = np.asarray(faces)
    tri = V[F]  # (n,3,3)
    xs, ys, zs = grid.axis(0), grid.axis(1), grid.axis(2)
    # tiny jitter avoids rays hitting edges/vertices exactly
    jx, jy = 1.37e-5 * grid.pitch, 2.71e-5 * grid.pitch
    x0, y0 = xs[0] + jx, ys[0] + jy
    p = grid.pitch
    tmin = tri[:, :, :2].min(1)
    tmax = tri[:, :, :2].max(1)
    i0 = np.ceil((tmin[:, 0] - x0) / p).astype(int)
    i1 = np.floor((tmax[:, 0] - x0) / p).astype(int)
    j0 = np.ceil((tmin[:, 1] - y0) / p).astype(int)
    j1 = np.floor((tmax[:, 1] - y0) / p).astype(int)
    ni = np.maximum(i1 - i0 + 1, 0)
    nj = np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    keep = cnt > 0
    tri, i0, j0, ni, nj, cnt = tri[keep], i0[keep], j0[keep], ni[keep], nj[keep], cnt[keep]
    # expand candidate (triangle, column) pairs
    t_idx = np.repeat(np.arange(len(tri)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ci = i0[t_idx] + off // nj[t_idx]
    cj = j0[t_idx] + off % nj[t_idx]
    px = x0 + ci * p
    py = y0 + cj * p
    a, b, c = tri[t_idx, 0], tri[t_idx, 1], tri[t_idx, 2]
    # barycentric in xy
    v0 = b[:, :2] - a[:, :2]
    v1 = c[:, :2] - a[:, :2]
    v2 = np.stack([px, py], 1) - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-18
    den = np.where(ok, den, 1)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    inside = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    ci, cj, z = ci[inside], cj[inside], z[inside]
    valid = (ci >= 0) & (ci < grid.shape[0]) & (cj >= 0) & (cj < grid.shape[1])
    ci, cj, z = ci[valid], cj[valid], z[valid]
    # crossing count below each voxel centre via cumulative sum over z
    kz = np.clip(np.floor((z - zs[0]) / p).astype(int) + 1, 0, grid.shape[2])
    hist = np.zeros((grid.shape[0], grid.shape[1], grid.shape[2] + 1), np.int32)
    np.add.at(hist, (ci, cj, kz), 1)
    crossings = np.cumsum(hist, axis=2)[:, :, : grid.shape[2]]
    return (crossings % 2) == 1
