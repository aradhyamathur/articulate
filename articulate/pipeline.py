"""End-to-end articulation pipeline.

stages: load -> joints (detect, cached in joints.json; editable) -> segment
        -> build (cut + hardware) -> validate -> export
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import trimesh

from .config import Config
from .meshio import decimate, load_solid, to_trimesh


def _log_to(path):
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()

    return log


class Job:
    def __init__(self, mesh_path, out_dir, cfg: Config | None = None, log=None):
        self.mesh_path = mesh_path
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.cfg = cfg or Config()
        self.log = log or _log_to(os.path.join(out_dir, "log.txt"))
        self.solid = None

    # ------------------------------------------------------------------
    def load(self, proxy_faces=300_000):
        t = time.time()
        M, _ = load_solid(self.mesh_path, log=self.log)
        self.scale = 1.0
        if self.cfg.target_height:
            tm = to_trimesh(M)
            s = self.cfg.target_height / tm.extents.max()
            M = M.scale([s, s, s])
            self.scale = float(s)
            self.log(f"scaled by {s:.3f}")
        self.solid = M
        self.solid_tm = to_trimesh(M)
        self.proxy = decimate(self.solid_tm, proxy_faces) if len(self.solid_tm.faces) > proxy_faces else self.solid_tm
        self.log(f"loaded in {time.time()-t:.1f}s: {len(self.solid_tm.faces)} tris (proxy {len(self.proxy.faces)})")

    # ------------------------------------------------------------------
    def detect_joints(self, force=False):
        path = os.path.join(self.out, "joints.json")
        if os.path.exists(path) and not force:
            d = json.load(open(path))
            f = getattr(self, "scale", 1.0) / d.get("scale", 1.0)  # joints follow a rescale
            self.L = {k: np.array(v) * f for k, v in d["landmarks"].items()}
            self.quality = d.get("quality")
            self.suspect = d.get("suspect", {}) if not d.get("edited") else {}
            self.log("joints: loaded from joints.json (edit it or use the UI to correct)")
            return self.L
        from .joints3d import (body_frame, derive_landmarks, refine_landmarks, skeleton_quality,
                               snap_inside, synchronise_flips, triangulate)
        from .pose2d import PoseDetector, detect_multiview
        from .render import Renderer, sphere_views
        from .voxel import make_grid, voxelize_solid

        mesh = self.proxy
        c = mesh.bounds.mean(0)
        r = np.linalg.norm(mesh.extents) / 2
        cg = make_grid(mesh.bounds, mesh.extents.max() / 128, pad=2)
        cocc = voxelize_solid(mesh.vertices, mesh.faces, cg)

        def inside_fn(P):
            i = cg.to_index(P)
            ok = np.all((i >= 0) & (i < cg.shape), 1)
            res = np.zeros(len(P), bool)
            res[ok] = cocc[i[ok, 0], i[ok, 1], i[ok, 2]]
            return res

        R = Renderer(mesh, self.cfg.render_size)
        det = PoseDetector(mode=self.cfg.pose_mode)
        sub = mesh.vertices[:: max(1, len(mesh.vertices) // 20000)]

        def solve(up, rolls, n_az, elev):
            views = sphere_views(c, r, up, n_az=n_az, elevations=elev)
            dets = detect_multiview(R, views, sub, det, rolls=rolls)
            if len(dets) < 4:
                return None
            flips = synchronise_flips(dets)
            X, info = triangulate(dets, flips)
            L = derive_landmarks(X)
            return dict(dets=dets, flips=flips, X=X, info=info, L=L,
                        quality=skeleton_quality(L, inside_fn, info), up=up, rolls=rolls)

        t = time.time()
        # orientation hypotheses: generated meshes are usually Z-up (STL) or
        # Y-up (OBJ/GLB); 'any roll' handles lying / inverted poses.
        if self.cfg.up_axis:
            ups = [np.asarray(self.cfg.up_axis, float)]
        else:
            ups = [np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])]
        hyps = []
        for up in ups:
            h = solve(up, (0,), 8, (0, 25))
            if h:
                hyps.append(h)
                self.log(f"  hypothesis up={up.tolist()} upright: {h['quality']}")
        if hyps:
            best = max(hyps, key=lambda h: h["quality"]["q"])
            h = solve(best["up"], (0, 90, 270, 180), 8, (0, 25))
            if h:
                hyps.append(h)
                self.log(f"  hypothesis up={best['up'].tolist()} any-roll: {h['quality']}")
        if not hyps:
            raise RuntimeError("pose detector found no humanoid in the renders")
        best = max(hyps, key=lambda h: h["quality"]["q"])
        # final solve with the full view set under the chosen hypothesis
        h = solve(best["up"], best["rolls"], self.cfg.n_views_az, self.cfg.view_elevations)
        if h and h["quality"]["q"] >= 0.8 * best["quality"]["q"]:
            best = h
        self.log(f"joints: up={best['up'].tolist()} rolls={best['rolls']} quality={best['quality']} "
                 f"({len(best['dets'])} views, {time.time()-t:.0f}s)")
        if best["quality"]["inside"] < 0.6:
            self.log("  WARNING: low skeleton confidence — check/correct joints in the UI (Joints tab)")
        dets, info, L = best["dets"], best["info"], best["L"]
        self.quality = best["quality"]
        limb = [f"{s}_{n}" for s in "lr" for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "hand", "toe")]
        L, moved = snap_inside(L, cg, cocc, limb + ["neck", "head", "chest", "hip", "waist"])
        if moved:
            self.log("  snapped inside solid: " + ", ".join(f"{k} {v:.2f}" for k, v in moved.items()))
        fr = body_frame(L)
        from .joints3d import limb_sanity
        self.suspect = limb_sanity(L, inside_fn)
        if self.suspect:
            self.log("  SUSPECT landmarks (review / annotate manually): " +
                     "; ".join(f"{k}: {v}" for k, v in self.suspect.items()))
        joints_all = list(self.cfg.joints) + ["l_ankle", "r_ankle"]
        L, radii = refine_landmarks(mesh, L, fr, joints_all, log=self.log)
        self.L = L
        json.dump(dict(landmarks={k: np.asarray(v).tolist() for k, v in L.items()},
                       keypoint_info=info, n_views=len(dets),
                       quality=best["quality"], up=best["up"].tolist(), scale=self.scale,
                       suspect=self.suspect),
                  open(path, "w"), indent=1)
        R.close()
        self.dets = dets
        return L

    def set_landmarks(self, L, complete=True):
        """Use externally supplied (e.g. hand-annotated) landmarks."""
        if complete:
            from .joints3d import complete_landmarks

            L = complete_landmarks(L)
        self.L = {k: np.asarray(v, float) for k, v in L.items()}
        path = os.path.join(self.out, "joints.json")
        d = json.load(open(path)) if os.path.exists(path) else {}
        d["landmarks"] = {k: np.asarray(v).tolist() for k, v in self.L.items()}
        d["scale"] = getattr(self, "scale", 1.0)
        d["edited"] = True
        d["source"] = d.get("source", "manual")
        json.dump(d, open(path, "w"), indent=1)

    # ------------------------------------------------------------------
    def segment(self):
        from .joints3d import body_frame
        from .rig import build_specs
        from .segment import Segmentation, segment_map

        t = time.time()
        L = self.L
        self.frame = body_frame(L)
        seg = Segmentation(self.proxy, L, self.cfg, log=self.log)
        part_of = segment_map(self.cfg.joints)
        specs = build_specs(L, self.frame, seg, part_of, self.cfg, log=self.log)
        seg.watershed(part_of, specs)
        seg.apply_joint_zones(specs)
        from .rig import _safe_cone
        for js in specs:
            if js.stem_dir is not None and js.hw.get("type") == "ball_peg":
                js.hw["cone_half_angle_deg"] = _safe_cone(seg, js.c, js.stem_dir,
                                                          js.hw["carve_len"] + self.cfg.min_wall)
        seg.cleanup()
        seg.region_fields(specs)
        seg.ensure_links_at_cut_level(specs)
        for js in specs:
            if js.stem_dir is not None and js.hw.get("type") == "ball_peg":
                js.hw["cone_half_angle_deg"] = _safe_cone(seg, js.c, js.stem_dir,
                                                          js.hw["carve_len"] + self.cfg.min_wall)
        self.seg, self.specs, self.part_of = seg, specs, part_of
        self.log(f"segmentation done in {time.time()-t:.1f}s: parts {seg.part_names}")

    def build(self):
        from .build import build_parts

        t = time.time()
        self.parts, self.extras, self.dropped = build_parts(self.seg, self.specs, self.solid, self.cfg, log=self.log)
        self.log(f"build done in {time.time()-t:.1f}s")

    def validate(self):
        from .validate import validate

        t = time.time()
        self.report, self.vscene = validate(self.parts, self.extras, self.specs, self.seg, self.cfg, log=self.log)
        self.report["dropped_strays"] = self.dropped
        from .validate import fidelity
        self.report["fidelity"] = fidelity(self.solid, self.solid_tm, self.parts, self.extras,
                                           self.specs, self.vscene, self.cfg, log=self.log)
        self.report["summary"]["fidelity_ok"] = self.report["fidelity"]["ok"]
        self.report["summary"]["lost_feature_volume"] = self.report["fidelity"]["lost_breakdown"]["lost_feature"]
        self.report["summary"]["uncovered_surface_pct"] = 100 * self.report["fidelity"]["uncovered_surface_fraction"]
        self.report["pass"] = bool(self.report["pass"] and self.report["fidelity"]["ok"])
        self.log(f"validation done in {time.time()-t:.1f}s: pass={self.report['pass']}")
        s = self.report["summary"]
        self.log(f"  summary: {json.dumps(s)}")

    # ------------------------------------------------------------------
    def export(self):
        from .export import export_all

        export_all(self)

    def run(self, force_detect=False):
        self.load()
        self.detect_joints(force=force_detect)
        self.segment()
        self.build()
        self.validate()
        self.export()
        return self.report
