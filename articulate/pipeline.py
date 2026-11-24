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
        if self.cfg.target_height:
            tm = to_trimesh(M)
            s = self.cfg.target_height / tm.extents.max()
            M = M.scale([s, s, s])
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
            self.L = {k: np.array(v) for k, v in d["landmarks"].items()}
            self.log("joints: loaded from joints.json (edit it or use the UI to correct)")
            return self.L
        from .joints3d import (body_frame, derive_landmarks, refine_landmarks,
                               synchronise_flips, triangulate)
        from .pose2d import PoseDetector, detect_multiview
        from .render import Renderer, sphere_views

        mesh = self.proxy
        c = mesh.bounds.mean(0)
        r = np.linalg.norm(mesh.extents) / 2
        up = np.eye(3)[np.argmax(mesh.extents)] if mesh.extents.max() > 1.25 * np.sort(mesh.extents)[1] else np.array([0, 0, 1.0])
        R = Renderer(mesh, self.cfg.render_size)
        views = sphere_views(c, r, up, n_az=self.cfg.n_views_az, elevations=self.cfg.view_elevations)
        t = time.time()
        dets = detect_multiview(R, views, mesh.vertices[:: max(1, len(mesh.vertices) // 20000)], PoseDetector())
        self.log(f"2D detection on {len(views)} views: {len(dets)} hits in {time.time()-t:.1f}s")
        if len(dets) < 4:
            raise RuntimeError("pose detector found no humanoid in the renders")
        flips = synchronise_flips(dets, log=self.log)
        X, info = triangulate(dets, flips)
        L = derive_landmarks(X)
        fr = body_frame(L)
        joints_all = list(self.cfg.joints) + ["l_ankle", "r_ankle"]
        L, radii = refine_landmarks(mesh, L, fr, joints_all, log=self.log)
        self.L = L
        json.dump(dict(landmarks={k: np.asarray(v).tolist() for k, v in L.items()},
                       keypoint_info=info, n_views=len(dets)),
                  open(path, "w"), indent=1)
        R.close()
        self.dets = dets
        return L

    def set_landmarks(self, L):
        self.L = {k: np.asarray(v, float) for k, v in L.items()}
        path = os.path.join(self.out, "joints.json")
        d = json.load(open(path)) if os.path.exists(path) else {}
        d["landmarks"] = {k: np.asarray(v).tolist() for k, v in self.L.items()}
        d["edited"] = True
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
        seg.watershed(part_of)
        specs = build_specs(L, self.frame, seg, part_of, self.cfg, log=self.log)
        seg.apply_joint_zones(specs)
        seg.cleanup()
        seg.region_fields(specs)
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
