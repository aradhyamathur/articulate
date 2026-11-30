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
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    try:
        M = to_manifold(mesh)
    except ValueError:
        if log:
            log(f"input not manifold ({topology(mesh)}); repairing")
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


def topology(mesh: trimesh.Trimesh) -> dict:
    """Quick defect counts used by the UI and the repair log."""
    u, c = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    return dict(tris=len(mesh.faces), watertight=bool(mesh.is_watertight),
                winding_consistent=bool(mesh.is_winding_consistent),
                boundary_edges=int((c == 1).sum()), non_manifold_edges=int((c > 2).sum()))


def _pml_clean(ms, log=None, rounds=4):
    """pymeshlab clean-up; every filter is optional (some refuse on bad input)."""
    def tryf(name, **kw):
        try:
            getattr(ms, name)(**kw)
            return True
        except Exception as e:  # filter refused: carry on with the next one
            if log:
                log(f"  repair: {name} skipped ({str(e).splitlines()[-1][:80]})")
            return False

    for _ in range(rounds):
        tryf("meshing_remove_duplicate_faces")
        tryf("meshing_remove_duplicate_vertices")
        tryf("meshing_remove_null_faces")
        tryf("meshing_remove_unreferenced_vertices")
        tryf("meshing_repair_non_manifold_edges", method=0)      # remove faces
        tryf("meshing_repair_non_manifold_vertices")             # split vertices
        topo = ms.get_topological_measures()
        if topo["non_two_manifold_edges"] == 0 and topo["non_two_manifold_vertices"] == 0:
            break
    for size in (100, 1000, 30000):
        if ms.get_topological_measures()["boundary_edges"] == 0:
            break
        tryf("meshing_close_holes", maxholesize=size, newfaceselected=False, selfintersection=False)
        tryf("meshing_repair_non_manifold_edges", method=0)
        tryf("meshing_repair_non_manifold_vertices")
    tryf("meshing_re_orient_faces_coherently")


def _pymeshlab_repair(mesh, log=None):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)))
    _pml_clean(ms, log)
    m = ms.current_mesh()
    t = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
    trimesh.repair.fix_normals(t)
    if log:
        log(f"repaired with pymeshlab: {topology(t)}")
    try:
        return to_manifold(t)
    except ValueError:
        pass
    # local surgery: cut out the faces around the remaining bad edges (growing
    # ring) and let hole closing re-cap them; keeps all detail elsewhere
    for ring in range(1, 6):
        u, inv, c = np.unique(t.edges_sorted, axis=0, return_inverse=True, return_counts=True)
        bad_v = np.unique(u[c != 2])
        if len(bad_v) == 0:
            break
        bad = np.zeros(len(t.vertices), bool)
        bad[bad_v] = True
        for _ in range(ring):  # grow the region
            fm = bad[t.faces].any(1)
            bad[t.faces[fm].ravel()] = True
        keep = ~bad[t.faces].any(1)
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(np.asarray(t.vertices, float), np.asarray(t.faces[keep], np.int32)))
        _pml_clean(ms)
        m = ms.current_mesh()
        t = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
        trimesh.repair.fix_normals(t)
        try:
            M = to_manifold(t)
            if log:
                log(f"  local re-cap of bad edges (ring {ring}) -> manifold")
            return M
        except ValueError:
            continue
    # open shells left (holes that would not close): drop open shells that are
    # tiny, keep the closed ones
    parts = t.split(only_watertight=False)
    closed = [p for p in parts if p.is_watertight]
    if closed and sum(p.area for p in closed) > 0.98 * t.area:
        if log:
            log(f"  dropped {len(parts) - len(closed)} open crumbs")
        return to_manifold(trimesh.util.concatenate(closed))
    return _voxel_remesh(t, log)


def _voxel_remesh(mesh, log=None, res=420):
    """Last resort: rebuild the surface from a solid voxelisation (closes any
    hole smaller than ~2 voxels; detail below the voxel size is smoothed)."""
    from scipy import ndimage as ndi
    from skimage.measure import marching_cubes

    lo, hi = mesh.bounds
    pitch = float((hi - lo).max()) / res
    vg = mesh.voxelized(pitch)
    occ = np.pad(vg.matrix, 3)
    occ = ndi.binary_closing(occ, iterations=1)
    occ = ndi.binary_fill_holes(occ)
    v, f, _, _ = marching_cubes(occ.astype(np.float32), 0.5)
    v = (v - 3) * pitch + vg.translation  # voxel centres -> model space
    t = trimesh.Trimesh(v, f[:, ::-1], process=True)
    if t.volume < 0:
        t.invert()
    if log:
        log(f"WARNING mesh rebuilt by voxel remesh (pitch {pitch:.3f}); fine detail smoothed")
    return to_manifold(t)


def make_manifold(mesh: trimesh.Trimesh, log=None) -> trimesh.Trimesh:
    """Repair any mesh into a closed 2-manifold solid (same path as loading)."""
    m = mesh.copy()
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    try:
        M = to_manifold(m)
    except ValueError:
        M = _pymeshlab_repair(m, log)
    M = M + m3.Manifold()  # resolve self-intersections
    return to_trimesh(M, separate_kissing=True)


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
