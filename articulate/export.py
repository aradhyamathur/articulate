"""Write printable parts, assembly, rig description, URDF, report + previews."""
from __future__ import annotations

import colorsys
import json
import shutil
import time
import os

import numpy as np
import trimesh

from .meshio import to_trimesh


def palette(n):
    return [colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.55, 0.92) for i in range(n)]


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_urdf(job, path):
    """Hinges -> revolute; ball joints -> 3 revolute DOFs via massless links.
    Limits from the measured ROM. Meshes are in world coordinates, so every
    link frame sits at its joint centre and visuals are offset back."""
    rep = job.report["joints"]
    origin = {name: np.zeros(3) for name in job.parts}
    lines = ['<?xml version="1.0"?>', '<robot name="articulated_figure">']

    def link(name, mesh=None, off=np.zeros(3)):
        lines.append(f'  <link name="{name}">')
        if mesh:
            o = " ".join(f"{-x:.5f}" for x in off)
            for tag in ("visual", "collision"):
                lines.append(f'    <{tag}><origin xyz="{o}"/><geometry><mesh filename="{mesh}" scale="0.001 0.001 0.001"/></geometry></{tag}>')
            lines.append('    <inertial><mass value="0.01"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>')
        lines.append("  </link>")

    for js in job.specs:
        origin[js.child] = js.c
    for name in job.parts:
        link(name, f"parts/{name}.stl", origin[name])
    for js in job.specs:
        po, co = origin[js.parent], origin[js.child]
        rel = (co - po) / 1000.0
        rr = rep[js.name]["rom"]
        if js.kind in ("hinge", "peg"):
            dof = "flex" if js.kind == "hinge" else "twist"
            ax = js.a if js.kind == "hinge" else js.n
            lo, hi = np.radians(rr[dof]["min_deg"]), np.radians(rr[dof]["max_deg"])
            lines.append(f'  <joint name="{js.name}" type="revolute"><parent link="{js.parent}"/><child link="{js.child}"/>'
                         f'<origin xyz="{rel[0]:.5f} {rel[1]:.5f} {rel[2]:.5f}"/><axis xyz="{ax[0]:.5f} {ax[1]:.5f} {ax[2]:.5f}"/>'
                         f'<limit lower="{lo:.4f}" upper="{hi:.4f}" effort="1" velocity="1"/></joint>')
        else:
            prev = js.parent
            for k, dof in enumerate(("tilt_a", "tilt_b", "twist")):
                ax = np.array(rr[dof]["axis"])
                lo, hi = np.radians(rr[dof]["min_deg"]), np.radians(rr[dof]["max_deg"])
                child = js.child if k == 2 else f"{js.name}_{dof}_link"
                if k < 2:
                    link(child)
                xyz = rel if k == 0 else np.zeros(3)
                lines.append(f'  <joint name="{js.name}_{dof}" type="revolute"><parent link="{prev}"/><child link="{child}"/>'
                             f'<origin xyz="{xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f}"/><axis xyz="{ax[0]:.5f} {ax[1]:.5f} {ax[2]:.5f}"/>'
                             f'<limit lower="{lo:.4f}" upper="{hi:.4f}" effort="1" velocity="1"/></joint>')
                prev = child
    lines.append("</robot>")
    open(path, "w").write("\n".join(lines))


def render_previews(job, path):
    from PIL import Image

    from .pose2d import fit_view
    from .render import Renderer, sphere_views

    names = list(job.parts) + list(job.extras)
    meshes = [to_trimesh(m) for m in list(job.parts.values()) + list(job.extras.values())]
    cols = palette(len(job.parts)) + [(0.2, 0.2, 0.2)] * len(job.extras)
    allv = np.concatenate([m.vertices[::50] for m in meshes])
    c = allv.mean(0)
    up = job.frame["up"]
    fwd = job.frame["forward"]
    R = Renderer(meshes[0], 640)
    # exploded view: push each part away from the pelvis along its joint chain
    expl = []
    depth = {}
    for js in job.specs:
        depth[js.child] = js
    for name, m in zip(names, meshes):
        mm = m.copy()
        if name in depth:
            off = np.zeros(3)
            cur = name
            while cur in depth:
                js = depth[cur]
                off += js.n * js.Rk * 1.2
                cur = js.parent
            mm.apply_translation(off)
        expl.append(mm)
    ims = []
    for meshset in (meshes, expl):
        R.set_meshes(meshset, cols)
        for az in (0, 90, 180):
            a = np.radians(az)
            left = np.cross(up, fwd)
            d = np.cos(a) * fwd + np.sin(a) * left
            from .render import OrthoView, look_at

            T = look_at(c + d * 200, c, up)
            v = fit_view(OrthoView(T, 50, 640), np.concatenate([m.vertices[::50] for m in meshset]))
            ims.append(R.render(v))
    R.close()
    rows = [np.concatenate(ims[:3], 1), np.concatenate(ims[3:], 1)]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


def verify_stl(path):
    """Re-load an exported STL and confirm it is a printable closed 2-manifold."""
    import manifold3d as m3

    tm = trimesh.load(path, force="mesh")  # merges STL's duplicated vertices
    edges = tm.edges_sorted
    _, counts = np.unique(edges, axis=0, return_counts=True)
    res = dict(watertight=bool(tm.is_watertight), winding_consistent=bool(tm.is_winding_consistent),
               edge_manifold=bool(np.all(counts == 2)), volume=float(tm.volume),
               faces=int(len(tm.faces)))
    try:
        M = m3.Manifold(m3.Mesh(vert_properties=np.asarray(tm.vertices, np.float32),
                                tri_verts=np.asarray(tm.faces, np.uint32)))
        res["manifold3d"] = str(M.status())
        ok_m = M.status() == m3.Error.NoError
    except Exception as e:  # pragma: no cover
        res["manifold3d"] = str(e)
        ok_m = False
    res["printable"] = bool(res["watertight"] and res["winding_consistent"] and res["edge_manifold"]
                            and res["volume"] > 0 and ok_m)
    return res


def timestamped_dir(out):
    """OUT/exports/YYYYmmdd-HHMMSS (suffixed if that second is already taken)."""
    base = os.path.join(out, "exports", time.strftime("%Y%m%d-%H%M%S"))
    d, i = base, 1
    while os.path.exists(d):
        d, i = f"{base}_{i}", i + 1
    os.makedirs(d)
    return d


def write_snapshot(job, pdir, snap):
    """Copy every exported part STL (flat) + report/rig/preview into snap."""
    names = [f for f in sorted(os.listdir(pdir)) if f.endswith(".stl")]
    for f in names:
        shutil.copy2(os.path.join(pdir, f), os.path.join(snap, f))
    for f in ("rig.json", "report.json", "figure.urdf", "preview.png", "joints.json"):
        if os.path.exists(os.path.join(job.out, f)):
            shutil.copy2(os.path.join(job.out, f), os.path.join(snap, f))
    pins = {js.name: 2 * js.hw["pin_r"] for js in job.specs if "pin_r" in js.hw}
    with open(os.path.join(snap, "PARTS.txt"), "w") as fh:
        fh.write(f"source: {os.path.abspath(job.mesh_path)}\n")
        fh.write(f"exported: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"checks passed: {job.report.get('pass')}\n")
        fh.write(f"relief: {job.cfg.relief}\n\n")
        for f in names:
            n = f[:-4]
            what = "hinge pin" if n in job.extras else "body part"
            extra = ""
            if n.startswith("pin_") and n[4:] in pins:
                extra = f" (diameter {pins[n[4:]]:.2f} mm; or use rod/filament of that size)"
            fh.write(f"{f:28s} {what}{extra}\n")
    return names


def export_all(job):
    out = job.out
    pdir = os.path.join(out, "parts")
    os.makedirs(pdir, exist_ok=True)
    # stale STLs from an earlier build with other joints must not linger
    for f in os.listdir(pdir):
        if f.endswith(".stl") and f[:-4] not in job.parts and f[:-4] not in job.extras:
            os.remove(os.path.join(pdir, f))
    snap = timestamped_dir(out) if getattr(job.cfg, "export_timestamped", True) else None
    if snap:
        job.report["export_dir"] = os.path.abspath(snap)
    cols = palette(len(job.parts))
    scene = trimesh.Scene()
    for (name, M), col in zip(job.parts.items(), cols):
        tm = to_trimesh(M, separate_kissing=True)
        tm.export(os.path.join(pdir, f"{name}.stl"))
        tm.visual.face_colors = (np.array([*col, 1.0]) * 255).astype(np.uint8)
        scene.add_geometry(tm, node_name=name, geom_name=name)
    for name, M in job.extras.items():
        tm = to_trimesh(M, separate_kissing=True)
        tm.export(os.path.join(pdir, f"{name}.stl"))
        tm.visual.face_colors = [60, 60, 60, 255]
        scene.add_geometry(tm, node_name=name, geom_name=name)
    scene.export(os.path.join(out, "assembly.glb"))
    # verify every exported STL independently
    checks = {}
    for f in sorted(os.listdir(pdir)):
        if f.endswith(".stl"):
            checks[f] = verify_stl(os.path.join(pdir, f))
    bad = [f for f, c in checks.items() if not c["printable"]]
    job.report["stl_checks"] = checks
    job.report["summary"]["non_manifold_stl"] = bad
    job.report["pass"] = bool(job.report["pass"] and not bad)
    job.log(f"STL check: {len(checks) - len(bad)}/{len(checks)} parts watertight 2-manifold" +
            (f"; FAILED: {bad}" if bad else ""))
    rig = dict(
        source=os.path.abspath(job.mesh_path),
        config=job.cfg.to_dict(),
        frame={k: v.tolist() for k, v in job.frame.items()},
        landmarks={k: np.asarray(v).tolist() for k, v in job.L.items()},
        parts=list(job.parts), pins=list(job.extras),
        joints=[js.to_dict() for js in job.specs],
    )
    json.dump(_jsonable(rig), open(os.path.join(out, "rig.json"), "w"), indent=1)
    json.dump(_jsonable(job.report), open(os.path.join(out, "report.json"), "w"), indent=1)
    write_urdf(job, os.path.join(out, "figure.urdf"))
    try:
        render_previews(job, os.path.join(out, "preview.png"))
    except Exception as e:  # previews are optional
        job.log(f"preview failed: {e}")
    if snap:
        names = write_snapshot(job, pdir, snap)
        job.log(f"{len(names)} part STLs written to {snap}")
    job.log(f"exported to {out}")
