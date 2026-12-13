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


def _detect_child(mesh_path, out, cfg, V, F, scale):
    """Joint detection in a child process (see Job.detect_joints)."""
    job = Job(mesh_path, out, cfg)
    job.proxy = trimesh.Trimesh(V, F, process=False)
    job.scale = scale
    job.detect_joints(force=True, in_process=True)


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
    def detect_joints(self, force=False, in_process=None):
        """Landmarks from joints.json (cached) or multi-view pose detection.

        Detection runs in a child process by default (cfg.detect_subprocess):
        the pose network's CUDA / cuDNN runtime (~1 GB resident, cannot be
        unloaded) and the renders are gone when it exits, so segmentation,
        build and validation start from the loaded mesh only.  The child
        writes joints.json, which is then loaded like a cached result."""
        path = os.path.join(self.out, "joints.json")
        if in_process is None:
            in_process = not getattr(self.cfg, "detect_subprocess", True)
        if (force or not os.path.exists(path)) and not in_process:
            import multiprocessing as mp

            self.log("joints: detecting in a child process ...")
            stale = os.path.getmtime(path) if os.path.exists(path) else None
            proc = mp.get_context("spawn").Process(
                target=_detect_child,
                args=(self.mesh_path, self.out, self.cfg, np.asarray(self.proxy.vertices),
                      np.asarray(self.proxy.faces), getattr(self, "scale", 1.0)))
            proc.start()
            proc.join()
            fresh = os.path.exists(path) and os.path.getmtime(path) != stale
            if proc.exitcode == 0 and fresh:
                return self.detect_joints(force=False, in_process=True)
            self.log(f"  WARNING detection child failed (exit {proc.exitcode}); detecting in-process")
            in_process = True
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
        det = PoseDetector(mode=self.cfg.pose_mode, device=self.cfg.device, log=self.log)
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
        # the pose network (CUDA / CPU sessions) and the hypothesis renders are
        # not needed after detection; free them before segmentation
        det = hyps = best = h = None
        import gc
        gc.collect()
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
        self.report["relief_built"] = {js.name: js.hw.get("relief_deg") for js in self.specs}
        # the voxelised parts are only needed inside validation; holding them
        # (one occupancy grid per part) across auto-relief rounds costs GBs
        self.vscene = None
        import gc
        gc.collect()
        self.log(f"validation done in {time.time()-t:.1f}s: pass={self.report['pass']}")
        s = self.report["summary"]
        self.log(f"  summary: {json.dumps(s)}")

    # ------------------------------------------------------------------
    def _short_dofs(self, js):
        """DOFs of a joint that are below target and stopped by the joint's own
        parent (cup rim / seam) -> candidates for an egg-cup trim."""
        rom = self.report["joints"].get(js.name, {}).get("rom", {})
        if js.kind == "hinge":
            dofs, target = ["flex"], self.cfg.rom_target_hinge_deg
        elif js.kind == "ball":
            dofs, target = ["tilt_a", "tilt_b"], self.cfg.rom_target_ball_deg
        else:
            return {}
        out = {}
        for k in dofs:
            r = rom.get(k)
            if not r:
                continue
            span = r["max_deg"] - r["min_deg"]
            blk = [b["part"] for b in (r.get("blocked_by_max"), r.get("blocked_by_min")) if b]
            if span < target and js.parent in blk:
                out[k] = span
        return out

    def _spans(self, js):
        rom = self.report["joints"].get(js.name, {}).get("rom", {})
        return sum(v["max_deg"] - v["min_deg"] for k, v in rom.items()
                   if isinstance(v, dict) and k != "twist")

    def _rebuild(self):
        from .rig import _safe_cone

        seg = self.seg
        seg.region_fields(self.specs)
        seg.ensure_links_at_cut_level(self.specs)
        for js in self.specs:
            if js.stem_dir is not None and js.hw.get("type") == "ball_peg":
                js.hw["cone_half_angle_deg"] = _safe_cone(seg, js.c, js.stem_dir,
                                                          js.hw["carve_len"] + self.cfg.min_wall)
        self.build()
        self.validate()

    def auto_relief(self):
        """Egg-cup trim: chamfer the cup rim of joints whose motion is stopped by
        their own parent, growing the angle per round; keep a change only where
        it widens the range and no check that passed starts to fail."""
        import copy

        cfg = self.cfg
        exhausted = set()
        for rnd in range(cfg.auto_relief_rounds):
            cand = {}
            for js in self.specs:
                if js.name in exhausted or not self._short_dofs(js):
                    continue
                cur = js.hw.get("relief_deg") or (cfg.relief_angle_deg if cfg.relief else None)
                new = cfg.auto_relief_start_deg if cur is None else cur + cfg.auto_relief_step_deg
                if new > cfg.auto_relief_max_deg:
                    exhausted.add(js.name)
                    continue
                cand[js.name] = new
            if not cand:
                break
            saved = dict(parts=self.parts, extras=self.extras, dropped=self.dropped, report=self.report,
                         hw={js.name: copy.deepcopy(js.hw) for js in self.specs},
                         stem={js.name: js.stem_dir for js in self.specs})
            before = {js.name: self._spans(js) for js in self.specs}
            self.log(f"auto relief round {rnd + 1}: " +
                     ", ".join(f"{k} {v:.0f} deg ({', '.join(f'{d} {s:.0f}' for d, s in self._short_dofs(next(j for j in self.specs if j.name == k)).items())})"
                               for k, v in cand.items()))
            for js in self.specs:
                if js.name in cand:
                    js.hw["relief_deg"] = cand[js.name]
            self._rebuild()
            import gc
            gc.collect()
            worse = bool(saved["report"]["pass"]) and not self.report["pass"]
            gained = {js.name: self._spans(js) - before[js.name] for js in self.specs if js.name in cand}
            if worse or not any(g > 0 for g in gained.values()):
                self.log(f"  auto relief round {rnd + 1} reverted ({'a check failed' if worse else 'no ROM gain'})")
                self.parts, self.extras, self.dropped = saved["parts"], saved["extras"], saved["dropped"]
                self.report = saved["report"]
                for js in self.specs:
                    js.hw, js.stem_dir = saved["hw"][js.name], saved["stem"][js.name]
                exhausted |= set(cand)
                continue
            for jn, g in gained.items():
                self.log(f"  {jn}: tilt/flex range {'+' if g >= 0 else ''}{g:.0f} deg")
                if g <= 0:  # no gain for this joint: undo its notch next rebuild
                    js = next(j for j in self.specs if j.name == jn)
                    js.hw["relief_deg"] = saved["hw"][jn].get("relief_deg")
                    exhausted.add(jn)
        # notches that were undone but are still in the built parts
        if self.report.get("relief_built") != {js.name: js.hw.get("relief_deg") for js in self.specs}:
            self._rebuild()
        self.report["auto_relief"] = {js.name: js.hw["relief_deg"] for js in self.specs if js.hw.get("relief_deg")}

    def export(self):
        from .export import export_all

        export_all(self)

    def run(self, force_detect=False):
        self.load()
        self.detect_joints(force=force_detect)
        self.segment()
        self.build()
        self.validate()
        if self.cfg.auto_relief:
            self.auto_relief()
        self.export()
        return self.report
