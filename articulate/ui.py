"""Browser UI (viser) for the articulation engine.

Tabs
  Mesh     : load a mesh, inspect it, decimate (quadric), save the result
  Joints   : choose a joint preset, auto-detect joints, drag landmarks to fix
  Build    : clearances / walls / resolution, run segmentation + build + checks
  Assembly : part visibility, explode, pose every joint with sliders (limited
             to the measured range of motion), report + fidelity summary
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback

import numpy as np
import trimesh
import viser

from .config import Config
from .export import palette
from .meshio import decimate
from .skeleton import PRESET_LABELS, PRESETS


def quat_from_R(R):
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def rotmat(axis, deg):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def display_mesh(tm, budget):
    if len(tm.faces) <= budget:
        return tm
    try:
        return decimate(tm, budget, preserve_boundary=False)
    except Exception:
        return tm


class App:
    def __init__(self, port=8080, mesh=None, out=None, data_dirs=()):
        self.server = viser.ViserServer(port=port, label="Articulate")
        self.server.scene.set_up_direction("+z")
        self.cfg = Config()
        self.mesh_path = None
        self.mesh = None          # current working mesh (maybe decimated)
        self.mesh_orig = None
        self.job = None
        self.out_dir = out
        self.busy = False
        self.landmark_handles = {}
        self.part_nodes = {}
        self.rig = None
        self.data_dirs = list(data_dirs)
        self._build_gui()
        self.server.scene.on_click()(self._on_scene_click)
        self._frame = None
        self.server.on_client_connect(lambda client: self._fit_camera(client))
        if mesh:
            self.load_mesh(mesh)
        if out and os.path.exists(os.path.join(out, "rig.json")):
            self.open_result(out)

    # ------------------------------------------------------------------ GUI
    def _candidates(self):
        files = []
        for d in self.data_dirs:
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith((".stl", ".obj", ".ply", ".glb", ".off")):
                        files.append(os.path.join(d, f))
        return files or [""]

    def _build_gui(self):
        g = self.server.gui
        self.status = g.add_markdown("**Ready.**")
        self.progress = g.add_progress_bar(100.0, animated=True, visible=False)
        self._notes = []
        tabs = g.add_tab_group()

        # ---------------- Mesh tab
        t = tabs.add_tab("Mesh", viser.Icon.CUBE)
        with t:
            self.in_file = g.add_dropdown("File", options=self._candidates())
            self.in_path = g.add_text("…or path", initial_value="")
            b = g.add_button("Load mesh", icon=viser.Icon.UPLOAD)
            b.on_click(lambda _: self._bg(self.load_mesh, self.in_path.value.strip() or self.in_file.value))
            self.mesh_info = g.add_markdown("")
            bm = g.add_button("Make manifold", icon=viser.Icon.TOOL,
                              hint="repair into a closed 2-manifold solid: remove duplicate / non-manifold "
                                   "faces and vertices, close holes, fix orientation, resolve self-intersections")
            bm.on_click(lambda _: self._bg(self.do_make_manifold))
            with g.add_folder("Decimation"):
                self.dec_target = g.add_number("Target triangles", initial_value=200_000, min=1000, step=1000)
                self.dec_ratio = g.add_slider("…or ratio", min=0.01, max=1.0, step=0.01, initial_value=1.0)
                self.dec_quality = g.add_slider("Quality threshold", min=0.0, max=1.0, step=0.05, initial_value=0.3)
                self.dec_boundary = g.add_checkbox("Preserve boundary", initial_value=True)
                bd = g.add_button("Decimate", icon=viser.Icon.ARROWS_MINIMIZE)
                bd.on_click(lambda _: self._bg(self.do_decimate))
                br = g.add_button("Revert to original", icon=viser.Icon.ARROW_BACK_UP)
                br.on_click(lambda _: self._bg(self.revert_mesh))
                bs = g.add_button("Save mesh as…", icon=viser.Icon.DEVICE_FLOPPY)
                self.save_path = g.add_text("Save path", initial_value="")
                bs.on_click(lambda _: self._bg(self.save_mesh))
                self.use_decimated = g.add_checkbox("Use working mesh for articulation", initial_value=True)
            self.show_input = g.add_checkbox("Show input mesh", initial_value=True)
            self.show_input.on_update(lambda _: self._set_visible("/input", self.show_input.value))
            self.wire = g.add_checkbox("Wireframe", initial_value=False)
            self.wire.on_update(lambda _: self._show_input_mesh())

        # ---------------- Joints tab
        t = tabs.add_tab("Joints", viser.Icon.BONE)
        with t:
            self.preset = g.add_dropdown("Joint preset", options=[PRESET_LABELS[k] for k in PRESETS],
                                         initial_value=PRESET_LABELS["12"])
            self.out_path = g.add_text("Output dir", initial_value=self.out_dir or "")
            self.height = g.add_number("Rescale to height (mm, 0=keep)", initial_value=0.0, min=0.0, step=1.0)
            from .device import cuda_available
            self.device = g.add_dropdown("Pose network device", options=["auto", "cuda", "cpu"],
                                         initial_value=self.cfg.device,
                                         hint="auto: GPU (CUDA) if usable, else CPU"
                                              f" — CUDA {'available' if cuda_available() else 'NOT available'} here")
            bdet = g.add_button("Detect joints", icon=viser.Icon.SCAN)
            bdet.on_click(lambda _: self._bg(self.detect, True))
            bload = g.add_button("Load cached joints", icon=viser.Icon.FILE_IMPORT)
            bload.on_click(lambda _: self._bg(self.detect, False))
            self.edit_joints = g.add_checkbox("Edit landmarks (drag gizmos)", initial_value=False)
            self.edit_joints.on_update(lambda _: self._show_landmarks())
            bsave = g.add_button("Save edited joints", icon=viser.Icon.DEVICE_FLOPPY)
            bsave.on_click(lambda _: self._bg(self.save_landmarks))
            self.joint_info = g.add_markdown("")
            with g.add_folder("Manual annotation (fallback)"):
                from .joints3d import MANUAL_OPTIONAL, MANUAL_REQUIRED

                self.ann_names = MANUAL_REQUIRED + MANUAL_OPTIONAL
                g.add_markdown("Pick a landmark, tick **Click to place**, then click the mesh. "
                               "The joint is put mid-way through the limb along your view ray. "
                               "Optional ones are derived if left empty.")
                self.ann_name = g.add_dropdown("Landmark", options=self.ann_names)
                self.ann_on = g.add_checkbox("Click to place", initial_value=False)
                self.ann_depth = g.add_dropdown("Placement", options=["inside limb (mid-thickness)", "on surface"])
                self.ann_auto = g.add_checkbox("Auto-advance to next missing", initial_value=True)
                b1 = g.add_button("Start empty annotation", icon=viser.Icon.PENCIL)
                b1.on_click(lambda _: self._bg(self.start_annotation, True))
                b1b = g.add_button("Annotate on top of current joints", icon=viser.Icon.PENCIL_PLUS)
                b1b.on_click(lambda _: self._bg(self.start_annotation, False))
                b2 = g.add_button("Remove selected landmark", icon=viser.Icon.ERASER)
                b2.on_click(lambda _: self._remove_landmark())
                b3 = g.add_button("Finish & save annotation", icon=viser.Icon.CHECK)
                b3.on_click(lambda _: self._bg(self.finish_annotation))
                self.ann_md = g.add_markdown("")

        # ---------------- Build tab
        t = tabs.add_tab("Build", viser.Icon.TOOL)
        with t:
            c = self.cfg
            self.p_gap = g.add_number("Gap (mm)", initial_value=c.gap, step=0.05, min=0.05)
            self.p_clear = g.add_number("Hardware clearance (mm)", initial_value=c.hw_clearance, step=0.05, min=0.0)
            self.p_wall = g.add_number("Min wall (mm)", initial_value=c.min_wall, step=0.1, min=0.2)
            self.p_knob = g.add_slider("Knob factor", min=1.0, max=2.0, step=0.05, initial_value=c.knob_factor)
            self.p_snap = g.add_slider("Snap ratio", min=0.7, max=0.98, step=0.01, initial_value=c.snap_ratio)
            self.p_vox = g.add_slider("Voxels (long axis)", min=120, max=400, step=10, initial_value=c.voxels_long_axis)
            with g.add_folder("Joint relief (G.I. Joe style)"):
                self.p_relief = g.add_checkbox("Enable relief", initial_value=c.relief,
                                               hint="V-notch / chamfer at joint seams + thin skin near joints")
                self.p_relief_ang = g.add_slider("Notch half-angle (°)", min=5.0, max=35.0, step=1.0,
                                                 initial_value=c.relief_angle_deg)
                self.p_relief_thin = g.add_slider("Skin thinning (mm)", min=0.0, max=1.0, step=0.05,
                                                  initial_value=c.relief_thin)
            with g.add_folder("Fit, lock-in & test prints"):
                self.p_limb = g.add_checkbox("Limb-bounded cuts", initial_value=c.limb_bound,
                                             hint="limb joints stop at a plane beside the limb, so arms/legs "
                                                  "resting against the body never take torso")
                self.p_autorel = g.add_checkbox("Egg-cup trim (auto relief)", initial_value=c.auto_relief,
                                                hint="chamfer the cup rim of joints whose motion is blocked by "
                                                     "their parent; kept only where the range improves")
                self.p_lock = g.add_checkbox("Lock-in nubs", initial_value=c.lock,
                                             hint="tiny bumps on ball pegs / hinge tongues that press into the "
                                                  "mating surface so joints hold a pose")
                self.p_lock_i = g.add_number("Nub interference (mm)", initial_value=c.lock_interference,
                                             step=0.02, min=0.0, max=0.3)
                self.p_jtests = g.add_checkbox("Export joint test coupons", initial_value=c.joint_tests,
                                               hint="each joint cut out as a small parent/child(/pin) set in "
                                                    "OUT/joint_tests/ for a quick fit test print")
            self.p_tsexport = g.add_checkbox("Timestamped STL export", initial_value=c.export_timestamped,
                                             hint="also write every part + pin as its own STL to "
                                                  "OUT/exports/YYYYmmdd-HHMMSS/")
            bb = g.add_button("Build articulated parts", icon=viser.Icon.PLAYER_PLAY)
            bb.on_click(lambda _: self._bg(self.build))
            self.open_path = g.add_text("Open result dir", initial_value="")
            bo = g.add_button("Open result", icon=viser.Icon.FOLDER_OPEN)
            bo.on_click(lambda _: self._bg(self.open_result, self.open_path.value.strip()))
            self.log_md = g.add_markdown("")

        # ---------------- Assembly tab
        t = tabs.add_tab("Assembly", viser.Icon.PUZZLE)
        with t:
            self.explode = g.add_slider("Explode", min=0.0, max=3.0, step=0.05, initial_value=0.0)
            self.explode.on_update(lambda _: self._pose())
            self.ignore_lim = g.add_checkbox("Ignore ROM limits", initial_value=False)
            self.show_markers = g.add_checkbox("Show joint markers", initial_value=True)
            self.show_markers.on_update(lambda _: self._pose())
            self.show_arrows = g.add_checkbox("Assembly arrows (exploded)", initial_value=True)
            self.show_arrows.on_update(lambda _: self._pose())
            breset = g.add_button("Reset pose", icon=viser.Icon.REFRESH)
            breset.on_click(lambda _: self._reset_pose())
            self.parts_folder = g.add_folder("Parts")
            self.joints_folder = g.add_folder("Joints")
            self.report_md = g.add_markdown("")
        self.tabs = tabs

    # ------------------------------------------------------------- helpers
    def _bg(self, fn, *a):
        if self.busy:
            self._status("busy — wait for the current task")
            return

        label = {"load_mesh": "Loading mesh", "do_decimate": "Decimating", "revert_mesh": "Reverting mesh",
                 "do_make_manifold": "Making manifold",
                 "save_mesh": "Saving mesh", "detect": "Detecting joints", "build": "Building articulated parts",
                 "open_result": "Opening result", "start_annotation": "Preparing annotation",
                 "finish_annotation": "Saving annotation", "save_landmarks": "Saving joints"}.get(fn.__name__, "Working")

        def run():
            self.busy = True
            self._busy_ui(True, label)
            failed = None
            try:
                fn(*a)
            except Exception as e:
                traceback.print_exc()
                failed = e
                self._status(f"**Error:** `{e}`")
            finally:
                self.busy = False
                self._busy_ui(False, label, failed)

        threading.Thread(target=run, daemon=True).start()

    def _set_frame(self, vertices):
        lo, hi = vertices.min(0), vertices.max(0)
        self._frame = ((lo + hi) / 2, float(np.linalg.norm(hi - lo)))
        for c in self.server.get_clients().values():
            self._fit_camera(c)

    def _fit_camera(self, client):
        if self._frame is None:
            return
        c, size = self._frame
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = tuple(c + np.array([0.35, -1.0, 0.25]) * size * 1.3)
        client.camera.look_at = tuple(c)
        client.camera.near = size * 0.005
        client.camera.far = size * 20

    def _busy_ui(self, on, label, failed=None):
        """Animated progress bar + a loading toast in every open browser tab."""
        self.progress.visible = on
        for n in self._notes:
            try:
                n.remove()
            except Exception:
                pass
        self._notes = []
        for c in self.server.get_clients().values():
            if on:
                self._notes.append(c.add_notification(label + " …", "This can take a while for large meshes.",
                                                      loading=True, with_close_button=False))
            elif failed is not None:
                c.add_notification(label + " failed", str(failed)[:200], color="red", auto_close_seconds=8.0)
            else:
                c.add_notification(label + " — done", "", color="green", auto_close_seconds=2.5)

    def _status(self, msg):
        self.status.content = msg

    def _set_visible(self, name, vis):
        h = self.part_nodes.get(name)
        if h is not None:
            h.visible = vis

    # ----------------------------------------------------------------- mesh
    def load_mesh(self, path):
        if not path or not os.path.exists(path):
            self._status(f"file not found: `{path}`")
            return
        self._status(f"loading `{os.path.basename(path)}` …")
        self._clear_result()
        tm = trimesh.load(path, force="mesh")
        tm.merge_vertices()
        self.mesh_path = path
        self.mesh_orig = tm
        self.mesh = tm
        base = os.path.splitext(os.path.basename(path))[0]
        if not self.out_path.value:
            self.out_path.value = os.path.join(os.getcwd(), "out", base[:40])
        self.save_path.value = os.path.join(os.path.dirname(path), base + "_decimated.stl")
        self.dec_target.value = int(min(len(tm.faces), 200_000))
        if path in self.in_file.options:
            self.in_file.value = path
        self._set_frame(tm.vertices)
        self.job = None  # a new mesh invalidates any previous job / joints
        self.out_path.value = os.path.join(os.getcwd(), "out", base[:40])
        self._mesh_info()
        self.show_input.value = True
        self._show_input_mesh()
        self._status(f"loaded **{os.path.basename(path)}** ({len(tm.faces):,} triangles)")

    def _clear_result(self):
        """Remove a previously opened assembly (parts, markers, arrows,
        landmarks, joint sliders) from the scene."""
        sc = self.server.scene
        for k in list(self.part_nodes):
            if k.startswith("/parts"):
                self.part_nodes[k].remove()
                del self.part_nodes[k]
        for name in ("/markers", "/arrows", "/landmarks", "/landmarks_lbl"):
            try:
                sc.remove_by_name(name)
            except Exception:
                pass
        for h in self.landmark_handles.values():
            try:
                h.remove()
            except Exception:
                pass
        self.landmark_handles = {}
        self._arrow_names = []
        for h in getattr(self, "_dyn", []):
            h.remove()
        self._dyn = []
        self.sliders = {}
        self.rig = None
        self.report_md.content = ""

    def _mesh_info(self):
        tm = self.mesh
        edges = tm.edges_sorted
        _, cnt = np.unique(edges, axis=0, return_counts=True)
        self.mesh_info.content = (
            f"| | |\n|---|---|\n| triangles | {len(tm.faces):,} (orig {len(self.mesh_orig.faces):,}) |\n"
            f"| vertices | {len(tm.vertices):,} |\n| extents | {np.round(tm.extents, 2).tolist()} |\n"
            f"| watertight | {tm.is_watertight} |\n| boundary edges | {int((cnt == 1).sum())} |\n"
            f"| non-manifold edges | {int((cnt > 2).sum())} |\n"
            f"| 2-manifold solid | {'yes' if tm.is_watertight and (cnt == 2).all() else '**no** — use *Make manifold*'} |\n| shells | {len(tm.split(only_watertight=False)) if len(tm.faces) < 600000 else 'n/a'} |")

    def _show_job_mesh(self):
        """Show the job's (repaired / rescaled) solid so clicks and landmarks align."""
        dm = display_mesh(self.job.proxy, 400_000)
        self.part_nodes["/input"] = self.server.scene.add_mesh_simple(
            "/input", dm.vertices.astype(np.float32), dm.faces.astype(np.int32), color=(190, 190, 200),
            wireframe=self.wire.value, visible=True)
        self.show_input.value = True

    def _show_input_mesh(self):
        if self.mesh is None:
            return
        dm = display_mesh(self.mesh, 400_000)
        self.part_nodes["/input"] = self.server.scene.add_mesh_simple(
            "/input", dm.vertices.astype(np.float32), dm.faces.astype(np.int32), color=(190, 190, 200),
            wireframe=self.wire.value, flat_shading=False, visible=self.show_input.value)

    def do_decimate(self):
        if self.mesh_orig is None:
            return
        n0 = len(self.mesh_orig.faces)
        target = int(self.dec_target.value)
        if self.dec_ratio.value < 1.0:
            target = int(n0 * self.dec_ratio.value)
        self._status(f"decimating {n0:,} → {target:,} …")
        t = time.time()
        self.mesh = decimate(self.mesh_orig, target, preserve_boundary=self.dec_boundary.value,
                             quality=self.dec_quality.value)
        # geometric error estimate (sampled one-sided distance)
        err = ""
        try:
            P, _ = trimesh.sample.sample_surface(self.mesh_orig, 20000, seed=0)
            _, d, _ = trimesh.proximity.closest_point(self.mesh, P)
            err = f", deviation mean {d.mean():.4f} / max {d.max():.4f}"
        except Exception:
            pass
        self._mesh_info()
        self._show_input_mesh()
        self._status(f"decimated to {len(self.mesh.faces):,} tris in {time.time()-t:.1f}s{err}")

    def do_make_manifold(self):
        from .meshio import make_manifold, topology

        if self.mesh is None:
            return
        before = topology(self.mesh)
        t = time.time()
        msgs = []
        self.mesh = make_manifold(self.mesh, log=msgs.append)
        after = topology(self.mesh)
        self._mesh_info()
        self._show_input_mesh()
        ok = after["watertight"] and after["non_manifold_edges"] == 0
        self._status(f"make manifold ({time.time()-t:.1f}s): boundary edges {before['boundary_edges']} → "
                     f"{after['boundary_edges']}, non-manifold edges {before['non_manifold_edges']} → "
                     f"{after['non_manifold_edges']}, tris {before['tris']:,} → {after['tris']:,} — "
                     + ("**manifold**" if ok else "still NOT manifold")
                     + ("" if not msgs else "  \n" + "  \n".join(m.strip() for m in msgs if "skipped" not in m)))

    def revert_mesh(self):
        self.mesh = self.mesh_orig
        self._mesh_info()
        self._show_input_mesh()
        self._status("reverted to original mesh")

    def save_mesh(self):
        p = self.save_path.value.strip()
        self.mesh.export(p)
        self._status(f"saved `{p}`")

    # --------------------------------------------------------------- joints
    def _make_job(self):
        from .pipeline import Job

        c = self.cfg
        key = [k for k, v in PRESET_LABELS.items() if v == self.preset.value][0]
        c.joints = list(PRESETS[key])
        c.gap, c.hw_clearance, c.min_wall = self.p_gap.value, self.p_clear.value, self.p_wall.value
        c.knob_factor, c.snap_ratio = self.p_knob.value, self.p_snap.value
        c.voxels_long_axis = int(self.p_vox.value)
        c.relief = bool(self.p_relief.value)
        c.relief_angle_deg = float(self.p_relief_ang.value)
        c.relief_thin = float(self.p_relief_thin.value)
        c.export_timestamped = bool(self.p_tsexport.value)
        c.limb_bound = bool(self.p_limb.value)
        c.auto_relief = bool(self.p_autorel.value)
        c.lock = bool(self.p_lock.value)
        c.lock_interference = float(self.p_lock_i.value)
        c.joint_tests = bool(self.p_jtests.value)
        c.target_height = self.height.value or None
        c.device = str(self.device.value)
        out = self.out_path.value.strip()
        path = self.mesh_path
        if self.use_decimated.value and self.mesh is not self.mesh_orig:
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, "input_decimated.stl")
            self.mesh.export(path)

        lines = []

        def log(msg):
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            lines.append(line)
            with open(os.path.join(out, "log.txt"), "a") as f:
                f.write(line + "\n")
            self.log_md.content = "```\n" + "\n".join(lines[-18:]) + "\n```"
            self._status(msg[:120])

        os.makedirs(out, exist_ok=True)
        job = Job(path, out, c, log=log)
        return job

    def detect(self, force):
        if self.mesh is None:
            self._status("load a mesh first")
            return
        job = self._make_job()
        job.load()
        self.job = job
        self._show_job_mesh()
        job.detect_joints(force=force)
        self._show_landmarks()
        q = getattr(job, "quality", None)
        sus = getattr(job, "suspect", {}) or {}
        if sus:
            self.joint_info.content = ("⚠️ **Suspect landmarks** — fix with *Edit landmarks* or annotate:\n\n" +
                                       "\n".join(f"- `{k}`: {v}" for k, v in sus.items()))
            self._status(f"{len(sus)} suspect landmark(s) — please review")
            return
        if q is not None and q.get("inside", 1) < 0.6:
            self.joint_info.content = ("⚠️ **Low confidence** in the detected skeleton "
                                       f"(bones inside solid: {100*q['inside']:.0f}%). Fix with *Edit landmarks* "
                                       "or use **Manual annotation** below.")
            self._status("low-confidence skeleton — please review / annotate manually")
            return
        self._status("joints ready — review them (enable *Edit landmarks* to drag), then Build")

    def _show_landmarks(self):
        sc = self.server.scene
        for h in self.landmark_handles.values():
            h.remove()
        self.landmark_handles = {}
        if self.job is None or not hasattr(self.job, "L"):
            return
        L = self.job.L
        ext = self.job.solid_tm.extents.max()
        important = ["neck", "head", "chest", "hip", "waist"] + [f"{s}_{n}" for s in "lr" for n in
                                                               ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "hand", "toe")]
        edit = self.edit_joints.value
        for k in important:
            p = np.asarray(L.get(k, [np.nan] * 3), float)
            if not np.all(np.isfinite(p)):
                continue
            col = (230, 60, 60) if k.startswith("l_") else (60, 90, 230) if k.startswith("r_") else (40, 170, 60)
            if edit:
                h = sc.add_transform_controls(f"/landmarks/{k}", scale=ext * 0.06, position=p,
                                              disable_rotations=True, depth_test=False)

                def cb(_, k=k, h=h):
                    self.job.L[k] = np.array(h.position, float)
                h.on_update(cb)
                self.landmark_handles[k + "_ctl"] = h
            s = sc.add_icosphere(f"/landmarks/{k}/dot" if edit else f"/landmarks/{k}", radius=ext * 0.008,
                                 color=col, position=(0, 0, 0) if edit else p)
            self.landmark_handles[k] = s
            lbl = sc.add_label(f"/landmarks/{k}/label" if edit else f"/landmarks_lbl/{k}", k,
                               position=(0, 0, 0) if edit else p)
            self.landmark_handles[k + "_lbl"] = lbl
        self.joint_info.content = "Green: spine, red: left, blue: right (character's own sides)."

    # ------------------------------------------------------ manual annotation
    def _ensure_job_loaded(self):
        if self.mesh is None:
            raise RuntimeError("load a mesh first")
        if self.job is None or getattr(self.job, "solid", None) is None:
            job = self._make_job()
            job.load()
            self.job = job
            self._show_job_mesh()
        if not hasattr(self.job, "L"):
            self.job.L = {}

    def start_annotation(self, empty):
        self._ensure_job_loaded()
        if empty:
            self.job.L = {}
        self._intersector = None
        self.ann_on.value = True
        self.edit_joints.value = False
        self._next_missing()
        self._show_landmarks()
        self._ann_progress()
        self._status("annotation: click on the mesh to place **" + self.ann_name.value + "**")

    def _missing(self):
        from .joints3d import MANUAL_REQUIRED

        L = self.job.L if self.job is not None else {}
        return [k for k in MANUAL_REQUIRED if k not in L or not np.all(np.isfinite(L[k]))]

    def _next_missing(self):
        m = self._missing()
        if m:
            self.ann_name.value = m[0]

    def _ann_progress(self):
        from .joints3d import MANUAL_REQUIRED

        m = self._missing()
        done = len(MANUAL_REQUIRED) - len(m)
        self.ann_md.content = (f"**{done}/{len(MANUAL_REQUIRED)}** required placed." +
                               (f" Missing: {', '.join(m)}" if m else " All required placed — *Finish & save*."))

    def _raycast(self, o, d):
        tm = self.job.proxy
        if getattr(self, "_intersector", None) is None:
            self._intersector = trimesh.ray.ray_triangle.RayMeshIntersector(tm)
        locs, ri, ti = self._intersector.intersects_location([o], [d], multiple_hits=True)
        if len(locs) == 0:
            return None
        t = (locs - o) @ d
        order = np.argsort(t)
        locs, t, ti = locs[order], t[order], ti[order]
        if self.ann_depth.value.startswith("on surface") or len(locs) < 2:
            return locs[0]
        # first exit after the entry: the next hit whose face normal points along the ray
        n = tm.face_normals[ti]
        for k in range(1, len(locs)):
            if n[k] @ d > 0:
                return (locs[0] + locs[k]) / 2
        return locs[0]

    def _on_scene_click(self, ev):
        if not self.ann_on.value or self.job is None or self.busy:
            return
        o = np.array(ev.ray_origin, float)
        d = np.array(ev.ray_direction, float)
        d /= np.linalg.norm(d)
        p = self._raycast(o, d)
        if p is None:
            self._status("missed the mesh — click on the model")
            return
        name = self.ann_name.value
        self.job.L[name] = p
        self._status(f"placed **{name}** at {np.round(p, 2).tolist()}")
        if self.ann_auto.value:
            self._next_missing()
        self._show_landmarks()
        self._ann_progress()

    def _remove_landmark(self):
        if self.job is not None and self.ann_name.value in self.job.L:
            del self.job.L[self.ann_name.value]
            self._show_landmarks()
            self._ann_progress()

    def finish_annotation(self):
        m = self._missing()
        if m:
            self._status(f"still missing: {', '.join(m)}")
            return
        core = {k: v for k, v in self.job.L.items() if k in self.ann_names}
        self.job.set_landmarks(core, complete=True)
        self.ann_on.value = False
        self._show_landmarks()
        self._status("annotation saved to joints.json — go to **Build**")

    def save_landmarks(self):
        if self.job is None:
            return
        # keep derived landmarks consistent with edits
        L = dict(self.job.L)
        for k in ("hip", "chest"):  # re-derive from the (possibly moved) primaries
            L.pop(k, None)
        self.job.set_landmarks(L, complete=True)
        self._status("landmarks saved to joints.json")

    # ---------------------------------------------------------------- build
    def build(self):
        if self.job is None or not hasattr(self.job, "L"):
            self.detect(False)
        job = self.job
        # pick up parameter changes
        fresh = self._make_job()
        fresh.solid, fresh.solid_tm, fresh.proxy, fresh.L = job.solid, job.solid_tm, job.proxy, job.L
        job = self.job = fresh
        t = time.time()
        job.segment()
        job.build()
        job.validate()
        if job.cfg.auto_relief:
            self._status("egg-cup trim: re-checking joints blocked by their parent ...")
            job.auto_relief()
        job.export()
        ed = job.report.get("export_dir")
        self._status(f"built in {time.time()-t:.0f}s — pass={job.report['pass']}"
                     + (f" — part STLs in {ed}" if ed else ""))
        self.open_result(job.out)

    # ------------------------------------------------------------- assembly
    def open_result(self, out):
        rig = json.load(open(os.path.join(out, "rig.json")))
        rep = json.load(open(os.path.join(out, "report.json")))
        self.rig, self.report, self.result_dir = rig, rep, out
        self.show_input.value = False
        self._set_visible("/input", False)
        sc = self.server.scene
        for k in list(self.part_nodes):
            if k.startswith("/parts"):
                self.part_nodes[k].remove()
                del self.part_nodes[k]
        for h in self.landmark_handles.values():
            h.remove()
        self.landmark_handles = {}
        names = rig["parts"] + rig["pins"]
        pdir = os.path.join(out, "parts")
        if not os.path.isdir(pdir):  # timestamped export: STLs sit next to rig.json
            pdir = out
        meshes = {n: trimesh.load(os.path.join(pdir, n + ".stl")) for n in names}
        total = sum(len(m.faces) for m in meshes.values())
        budget = 600_000
        cols = palette(len(rig["parts"]))
        self.rest = {}
        for i, n in enumerate(names):
            m = meshes[n]
            share = max(int(budget * len(m.faces) / total), 4000)
            dm = display_mesh(m, share)
            col = tuple(int(255 * c) for c in cols[i]) if i < len(cols) else (70, 70, 70)
            self.part_nodes[f"/parts/{n}"] = sc.add_mesh_simple(f"/parts/{n}", dm.vertices.astype(np.float32),
                                                                dm.faces.astype(np.int32), color=col)
        # joint tree
        self.joints = {j["name"]: j for j in rig["joints"]}
        self.parent_joint = {j["child"]: j["name"] for j in rig["joints"]}
        self.pin_joint = {f"pin_{j['name']}": j["name"] for j in rig["joints"] if j["kind"] == "hinge"}
        self._set_frame(np.concatenate([m.vertices[::20] for m in meshes.values()]))
        self._rebuild_gui_lists()
        self._report_md()
        self._pose()
        self._status(f"opened result `{out}` — {len(rig['parts'])} parts, {len(rig['pins'])} pins")

    def _rebuild_gui_lists(self):
        g = self.server.gui
        for h in getattr(self, "_dyn", []):
            h.remove()
        self._dyn = []
        self.sliders = {}
        with self.parts_folder:
            for n in self.rig["parts"] + self.rig["pins"]:
                cb = g.add_checkbox(n, initial_value=True)
                cb.on_update(lambda e, n=n: self._set_visible(f"/parts/{n}", e.target.value))
                self._dyn.append(cb)
        rom = self.report.get("joints", {})
        with self.joints_folder:
            for jn, j in self.joints.items():
                r = rom.get(jn, {}).get("rom", {})
                dofs = ["flex"] if j["kind"] == "hinge" else (["twist"] if j["kind"] == "peg" else ["tilt_a", "tilt_b", "twist"])
                for d in dofs:
                    lo, hi = r.get(d, {}).get("min_deg", -90), r.get(d, {}).get("max_deg", 90)
                    s = g.add_slider(f"{jn}.{d}", min=-180.0, max=180.0, step=1.0, initial_value=0.0,
                                     hint=f"measured ROM [{lo:.0f}, {hi:.0f}]°")
                    s.on_update(lambda e, jn=jn, d=d, lo=lo, hi=hi: self._on_slider(e, jn, d, lo, hi))
                    self.sliders[(jn, d)] = s
                    self._dyn.append(s)

    def _on_slider(self, e, jn, d, lo, hi):
        if not self.ignore_lim.value:
            v = float(np.clip(e.target.value, lo, hi))
            if v != e.target.value:
                e.target.value = v
                return
        self._pose()

    def _reset_pose(self):
        for s in self.sliders.values():
            s.value = 0.0
        self._pose()

    def _joint_R(self, jn):
        j = self.joints[jn]
        rom = self.report["joints"].get(jn, {}).get("rom", {})
        R = np.eye(3)
        if j["kind"] == "hinge":
            R = rotmat(j["axis"], self.sliders[(jn, "flex")].value)
        elif j["kind"] == "peg":
            R = rotmat(j["normal"], self.sliders[(jn, "twist")].value)
        else:
            for d in ("twist", "tilt_b", "tilt_a"):
                ax = rom.get(d, {}).get("axis") or j["normal"]
                R = rotmat(ax, self.sliders[(jn, d)].value) @ R
        return R

    def _world_T(self, part, cache):
        """Rest-world -> posed-world rigid transform (R, t) of a part."""
        if part in cache:
            return cache[part]
        if part not in self.parent_joint:
            cache[part] = (np.eye(3), np.zeros(3))
            return cache[part]
        jn = self.parent_joint[part]
        j = self.joints[jn]
        Rp, tp = self._world_T(j["parent"], cache)
        c = np.array(j["center"])
        Rl = self._joint_R(jn)
        # local rotation about c, then parent transform
        expl = self.explode.value * j["knob_radius"] * 1.5 * np.array(j["normal"])
        R = Rp @ Rl
        t = Rp @ (c - Rl @ c + expl) + tp
        cache[part] = (R, t)
        return cache[part]

    def _pose(self):
        if self.rig is None:
            return
        cache = {}
        sc = self.server.scene
        for n in self.rig["parts"] + self.rig["pins"]:
            node = self.part_nodes.get(f"/parts/{n}")
            if node is None:
                continue
            base = self.joints[self.pin_joint[n]]["parent"] if n in self.pin_joint else n
            R, t = self._world_T(base, cache)
            if n in self.pin_joint:
                # exploded: slide the pin out of its hole along the hinge axis
                t = t + R @ (np.array(self.joints[self.pin_joint[n]]["axis"]) * self._pin_offset(self.pin_joint[n]))
            node.wxyz = quat_from_R(R)
            node.position = t
        for jn, j in self.joints.items():
            R, t = self._world_T(j["parent"], cache)
            p = R @ np.array(j["center"]) + t
            col = (255, 200, 0) if j["kind"] == "hinge" else (255, 80, 200)
            sc.add_icosphere(f"/markers/{jn}", radius=max(j["knob_radius"] * 0.25, 0.3), color=col,
                             position=p, visible=self.show_markers.value)
        self._assembly_arrows(cache)

    def _pin_offset(self, jn):
        """How far a hinge pin is pulled out along its axis in the exploded view."""
        j = self.joints[jn]
        hw = j["hardware"]
        length = hw["pin_to"] - hw["pin_from"]
        return self.explode.value * (length + 1.5 * j["knob_radius"])

    def _arrow(self, name, a, b, color, label=None):
        """Line arrow a -> b with a head at b (world units)."""
        sc = self.server.scene
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            return
        u = d / L
        e = np.cross(u, [0, 0, 1.0])
        if np.linalg.norm(e) < 1e-3:
            e = np.cross(u, [1.0, 0, 0])
        e /= np.linalg.norm(e)
        f = np.cross(u, e)
        hl = min(0.25 * L, 1.2)
        segs = [[a, b]]
        for v in (e, -e, f, -f):
            segs.append([b, b - u * hl + v * hl * 0.45])
        pts = np.array(segs, np.float32)
        cols = np.tile(np.array(color, np.uint8), (len(segs), 2, 1))
        sc.add_line_segments(name, pts, cols, thickness=3.0, thickness_units="screen")
        if label:
            sc.add_label(name + "/label", label, position=tuple((a + b) / 2), font_screen_scale=0.8)

    def _assembly_arrows(self, cache):
        """In the exploded view: show where each pin slides in (snug fit in
        the forks, free in the tongue) and where each child snaps onto its
        ball peg."""
        sc = self.server.scene
        for k in list(getattr(self, "_arrow_names", [])):
            try:
                sc.remove_by_name(k)
            except Exception:
                pass
        self._arrow_names = []
        if self.explode.value <= 0.01 or not self.show_arrows.value:
            return
        for jn, j in self.joints.items():
            R, t = self._world_T(j["parent"], cache)
            c = R @ np.array(j["center"]) + t
            hw = j["hardware"]
            if j["kind"] == "hinge":
                a = R @ np.array(j["axis"])
                off = self._pin_offset(jn)
                hole = c + a * hw["pin_to"]                 # where the pin enters the fork
                tip = c + a * (hw["pin_from"] + off)        # leading end of the pulled-out pin
                name = f"/arrows/{jn}"
                self._arrow(name, tip, hole, (255, 140, 0),
                            f"pin Ø{2*hw['pin_r']:.2f}")
                self._arrow_names.append(name)
            elif hw.get("type") == "ball_peg":
                Rc, tc = self._world_T(j["child"], cache)
                socket = Rc @ np.array(j["center"]) + tc    # cavity in the exploded child
                name = f"/arrows/{jn}"
                self._arrow(name, socket, c, (220, 40, 160), f"snap {jn}")
                self._arrow_names.append(name)

    def _report_md(self):
        r = self.report
        s = r["summary"]
        f = r.get("fidelity", {})
        ok = "✅ PASS" if r.get("pass") else "⚠️ CHECK"
        lines = [f"### Report {ok}",
                 f"- parts **{s['n_parts']}**, pins **{s['n_pins']}**",
                 f"- STL manifold failures: {s.get('non_manifold_stl', [])}",
                 f"- rest-pose interference pairs: {s['interfering_pairs']} (max {s['max_interference']:.3f} mm³)",
                 f"- thin walls: {s['thin_walls']}",
                 f"- blocked disassembly: {s['blocked_disassembly']}"]
        if f:
            lb = f["lost_breakdown"]
            lines += [f"- **fidelity** {'ok' if f['ok'] else 'FAILED'}: lost {f['lost_volume']:.1f} mm³ "
                      f"({100*f['lost_volume']/f['original_volume']:.2f}%: gaps {lb['gap']:.1f}, hardware {lb['hardware']:.1f}, "
                      f"**lost features {lb['lost_feature']:.3f}**), uncovered surface {100*f['uncovered_surface_fraction']:.3f}%"]
        sc = r.get("self_collision")
        if sc:
            pairs = [p for p in sc["pairs"] if p["pose_fraction"] >= 0.05]
            lines += [f"- **self-collision** ({sc['n_poses']} random combined poses): " +
                      (", ".join(f"{p['a']}~{p['b']} {100*p['pose_fraction']:.0f}%" for p in pairs[:8]) or "none ≥5%")]
        lines += ["", "| joint | type | ROM (°) | blocked by | wall |", "|---|---|---|---|---|"]
        for jn, jr in r["joints"].items():
            rom = " ".join(f"{k}[{v['min_deg']:.0f},{v['max_deg']:.0f}]" for k, v in jr["rom"].items() if isinstance(v, dict))
            bl = sorted({b["part"] for v in jr["rom"].values() if isinstance(v, dict)
                         for b in (v.get("blocked_by_min"), v.get("blocked_by_max")) if b})
            lines.append(f"| {jn} | {self.joints[jn]['kind']} | {rom} | {', '.join(bl) or '—'} | {jr['hardware']['wall']:.2f} |")
        self.report_md.content = "\n".join(lines)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--out", default=None, help="open an existing result directory")
    ap.add_argument("--data", nargs="*", default=["data", os.path.expanduser("~/Downloads")])
    a = ap.parse_args()
    app = App(a.port, a.mesh, a.out, a.data)
    port = app.server.get_port()
    if port != a.port:
        print(f"NOTE: port {a.port} is busy (another Articulate UI still running?) -> using {port}")
    print(f"Articulate UI on http://localhost:{port}")
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
