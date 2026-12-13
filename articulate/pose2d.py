"""Multi-view 2D keypoint detection on renders of the mesh."""
from __future__ import annotations

import numpy as np

from .render import OrthoView, Renderer, look_at


def fit_view(view: OrthoView, verts: np.ndarray, margin=1.08) -> OrthoView:
    """Re-centre and re-scale an ortho view so the model fills the frame."""
    R = view.R
    pc = (verts - view.t) @ R
    lo, hi = pc.min(0), pc.max(0)
    mid = (lo + hi) / 2
    T = view.pose.copy()
    T[:3, 3] = view.t + R[:, 0] * mid[0] + R[:, 1] * mid[1]
    mag = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 * margin
    return OrthoView(T, mag, view.size)


def rolled(view: OrthoView, deg: float) -> OrthoView:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T = view.pose.copy()
    T[:3, :3] = T[:3, :3] @ Rz
    return OrthoView(T, view.mag, view.size)


class PoseDetector:
    def __init__(self, mode="balanced", device="auto", log=None):
        from rtmlib import BodyWithFeet

        from .device import resolve_device

        dev = resolve_device(device, log)
        self.model = BodyWithFeet(mode=mode, backend="onnxruntime", device=dev)
        # ONNX Runtime silently falls back to CPU if a CUDA session cannot be
        # created: report the provider that is really used
        self.device = dev
        try:
            provs = [getattr(self.model, k).session.get_providers()[0] for k in ("det_model", "pose_model")]
            self.device = "cuda" if all(p == "CUDAExecutionProvider" for p in provs) else "cpu"
        except Exception:
            pass
        if log:
            log(f"  pose network on {self.device.upper()}" +
                (" (CUDA unavailable, CPU fallback)" if dev == "cuda" and self.device == "cpu" else ""))

    def __call__(self, img_bgr):
        kps, sc = self.model(img_bgr)
        if len(kps) == 0:
            return None, None
        kps, sc = np.asarray(kps), np.asarray(sc)
        # keep the most confident / largest person (renders contain one figure)
        area = np.ptp(kps[..., 0], 1) * np.ptp(kps[..., 1], 1)
        best = np.argmax(sc.mean(1) * np.sqrt(area + 1))
        return kps[best], sc[best]


def detect_multiview(renderer: Renderer, views, verts, detector: PoseDetector,
                     roll_retry_thr=0.45, log=None, keep_images=False, rolls=(0, 90, 270, 180)):
    """Run the detector on every view. Returns list of dicts
    {view, kp (26x2 px), score (26,), mean, img?}. Views that score poorly are
    retried with the camera rolled 90/180/270 deg (handles lying / inverted /
    sideways poses where an upright-person prior fails)."""
    out = []
    for i, v0 in enumerate(views):
        best = None
        for roll in rolls:
            v = fit_view(rolled(v0, roll), verts)
            img = renderer.render(v)[..., ::-1].copy()
            kp, sc = detector(img)
            if kp is None:
                continue
            rec = dict(view=v, kp=kp, score=sc, mean=float(np.mean(sc)), roll=roll)
            if keep_images:
                rec["img"] = img
            if best is None or rec["mean"] > best["mean"]:
                best = rec
            if best["mean"] >= roll_retry_thr:
                break
        if best is not None:
            out.append(best)
        if log:
            log(f"view {i:02d}: " + ("none" if best is None else f"score {best['mean']:.2f} roll {best['roll']}"))
    return out
