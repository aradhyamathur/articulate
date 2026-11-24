"""Loading / repair / conversion between trimesh and manifold3d."""
from __future__ import annotations

import numpy as np
import trimesh
import manifold3d as m3


def to_manifold(mesh: trimesh.Trimesh) -> m3.Manifold:
    M = m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32),
                            tri_verts=np.asarray(mesh.faces, np.uint32)))
    if M.status() != m3.Error.NoError:
        raise ValueError(f"manifold conversion failed: {M.status()}")
    return M


def to_trimesh(M: m3.Manifold, separate_kissing=False, eps=None) -> trimesh.Trimesh:
    mm = M.to_mesh()
    V = np.asarray(mm.vert_properties)[:, :3].astype(np.float64)
    F = np.asarray(mm.tri_verts).astype(np.int64)
    if separate_kissing:
        V = _separate_kissing(V, F, eps)
    return trimesh.Trimesh(V, F, process=False)


def _separate_kissing(V, F, eps=None):
    """Manifold keeps sheets that touch at a point/edge as distinct vertices
    at identical positions; STL writers/readers weld them into non-manifold
    edges.  Nudge every such duplicate a hair toward its own one-ring so the
    printed geometry is unchanged but the file is strictly 2-manifold."""
    q = np.round(V / 1e-6).astype(np.int64)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    dup = np.flatnonzero(cnt[inv] > 1)
    if len(dup) == 0:
        return V
    if eps is None:
        eps = 2e-4 * max(np.ptp(V, 0).max(), 1.0) / 50.0
    # one-ring centroid for duplicated vertices
    acc = np.zeros_like(V)
    n = np.zeros(len(V))
    for k in range(3):
        for o in (1, 2):
            np.add.at(acc, F[:, k], V[F[:, (k + o) % 3]])
            np.add.at(n, F[:, k], 1)
    V = V.copy()
    ring = acc[dup] / np.maximum(n[dup], 1)[:, None]
    d = ring - V[dup]
    L = np.linalg.norm(d, axis=1, keepdims=True)
    V[dup] += d / np.maximum(L, 1e-12) * np.minimum(eps, 0.25 * L)
    return V


def load_solid(path, log=None):
    """Load a mesh and make it a valid closed 2-manifold solid."""
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    try:
        M = to_manifold(mesh)
    except ValueError:
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        try:
            M = to_manifold(mesh)
        except ValueError:
            M = _pymeshlab_repair(mesh, log)
    # union with itself resolves self-intersections into a clean solid
    M = M + m3.Manifold()
    comps = M.decompose()
    if len(comps) > 1:
        vols = [c.volume() for c in comps]
        keep = [c for c, v in zip(comps, vols) if v > 1e-4 * max(vols)]
        if log:
            log(f"solid has {len(comps)} shells; keeping {len(keep)} non-trivial")
        M = m3.Manifold.batch_boolean(keep, m3.OpType.Add) if len(keep) > 1 else keep[0]
    if M.volume() < 0:
        raise ValueError("inverted mesh")
    if log:
        log(f"solid: {M.num_tri()} tris, volume {M.volume():.1f}, genus {M.genus()}")
    return M, mesh


def _pymeshlab_repair(mesh, log=None):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=1000)
    ms.meshing_re_orient_faces_coherently()
    m = ms.current_mesh()
    t = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix())
    if log:
        log("repaired with pymeshlab")
    return to_manifold(t)


def decimate(mesh: trimesh.Trimesh, target_faces: int, preserve_boundary=True, quality=0.3):
    """Quadric edge-collapse decimation (pymeshlab)."""
    import pymeshlab

    if len(mesh.faces) <= target_faces:
        return mesh.copy()
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target_faces), qualitythr=quality, preserveboundary=preserve_boundary,
        preservenormal=True, preservetopology=True, optimalplacement=True, planarquadric=True)
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
