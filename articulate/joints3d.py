"""Lift multi-view 2D keypoints to 3D joints.

1. Left/right synchronisation: a 2D detector may mirror L/R in some views
   (back views, ambiguous armour).  For each pair of views we measure whether
   the symmetric keypoints are more consistent with "same" or "swapped"
   labelling and solve for a per-view flip by spectral sign synchronisation.
2. Robust per-keypoint triangulation (RANSAC over view pairs + weighted LS).
3. Geometric refinement against the mesh: limb joints are moved to the centre
   of the limb cross-section, everything is forced inside the solid.
"""
from __future__ import annotations

import itertools

import numpy as np
import trimesh

from .skeleton import FLIP, HALPE, KP, SYMMETRIC


def _tri(origins, dirs, w):
    """Least-squares point closest to weighted lines."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d, wi in zip(origins, dirs, w):
        P = np.eye(3) - np.outer(d, d)
        A += wi * P
        b += wi * P @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _line_dist(X, o, d):
    v = X - o
    return float(np.linalg.norm(v - (v @ d) * d))


def _rays(det, kp_idx, flipped):
    kp = det["kp"][FLIP] if flipped else det["kp"]
    sc = det["score"][FLIP] if flipped else det["score"]
    o, d = det["view"].ray(kp[kp_idx])
    return o, d, sc[kp_idx]


def synchronise_flips(dets, min_score=0.3, log=None):
    n = len(dets)
    C = np.zeros((n, n))
    fwd = np.array([d["view"].forward for d in dets])
    for i, j in itertools.combinations(range(n), 2):
        s = np.linalg.norm(np.cross(fwd[i], fwd[j]))
        if s < 0.3:
            continue
        err = []
        for flip in (False, True):
            e, wsum = 0.0, 0.0
            oi, di, si = _rays(dets[i], SYMMETRIC, False)
            oj, dj, sj = _rays(dets[j], SYMMETRIC, flip)
            for k in range(len(SYMMETRIC)):
                w = min(si[k], sj[k])
                if w < min_score:
                    continue
                X = _tri([oi[k], oj[k]], [di[k], dj[k]], [1, 1])
                r = _line_dist(X, oi[k], di[k]) + _line_dist(X, oj[k], dj[k])
                e += w * r
                wsum += w
            err.append(e / max(wsum, 1e-9) if wsum > 0 else np.nan)
        if np.any(np.isnan(err)):
            continue
        es, ed = err
        conf = min(dets[i]["mean"], dets[j]["mean"])
        C[i, j] = C[j, i] = conf * (ed - es) / (ed + es + 1e-9)
    w, V = np.linalg.eigh(C)
    s = np.sign(V[:, -1])
    s[s == 0] = 1
    # local greedy polish
    for _ in range(10):
        changed = False
        for i in range(n):
            if s[i] * (C[i] @ s) < 0:
                s[i] *= -1
                changed = True
        if not changed:
            break
    # global sign: trust the detector's labelling in the majority (score-weighted)
    wts = np.array([d["mean"] for d in dets])
    if np.sum(wts * (s < 0)) > np.sum(wts * (s > 0)):
        s = -s
    flips = s < 0
    if log:
        log(f"L/R sync: {flips.sum()}/{n} views flipped")
    return flips


def triangulate(dets, flips, px_thr=14.0, min_score=0.25):
    """RANSAC triangulation for every Halpe keypoint.
    Returns X (K,3), info list of dicts (inliers, residual, confidence)."""
    K = len(HALPE)
    X = np.full((K, 3), np.nan)
    info = []
    for k in range(K):
        obs = []
        for det, f in zip(dets, flips):
            kp = det["kp"][FLIP] if f else det["kp"]
            sc = det["score"][FLIP] if f else det["score"]
            if sc[k] < min_score:
                continue
            o, d = det["view"].ray(kp[k])
            thr = px_thr * 2 * det["view"].mag / det["view"].size
            obs.append((o, d, sc[k], thr))
        if len(obs) < 2:
            info.append(dict(inliers=0, n=len(obs), conf=0.0))
            continue
        best = None
        for a, b in itertools.combinations(range(len(obs)), 2):
            if np.linalg.norm(np.cross(obs[a][1], obs[b][1])) < 0.3:
                continue
            P = _tri([obs[a][0], obs[b][0]], [obs[a][1], obs[b][1]], [1, 1])
            r = np.array([_line_dist(P, o, d) / t for o, d, _, t in obs])
            inl = r < 1.0
            score = np.sum(np.array([o[2] for o in obs])[inl])
            if best is None or score > best[0]:
                best = (score, inl)
        if best is None:
            info.append(dict(inliers=0, n=len(obs), conf=0.0))
            continue
        inl = best[1]
        for _ in range(3):
            sel = [obs[i] for i in np.flatnonzero(inl)]
            P = _tri([o[0] for o in sel], [o[1] for o in sel], [o[2] for o in sel])
            r = np.array([_line_dist(P, o, d) / t for o, d, _, t in obs])
            inl = r < 1.0
            if inl.sum() < 2:
                break
        X[k] = P
        sc = np.array([o[2] for o in obs])
        info.append(dict(inliers=int(inl.sum()), n=len(obs),
                         conf=float(np.sum(sc[inl]) / max(len(dets), 1)),
                         rms=float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else None))
    return X, info


# --------------------------------------------------------------------------
# derived landmarks + mesh refinement

def derive_landmarks(X):
    """Map Halpe keypoints to the articulation landmarks used by the engine."""
    g = lambda n: X[KP[n]]
    L = {}
    for side in ("l", "r"):
        for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            L[f"{side}_{n}"] = g(f"{side}_{n}")
        L[f"{side}_hand"] = L[f"{side}_wrist"] + 0.45 * (L[f"{side}_wrist"] - L[f"{side}_elbow"])
        toes = np.nanmean([g(f"{side}_big_toe"), g(f"{side}_small_toe")], 0)
        L[f"{side}_toe"] = toes if np.all(np.isfinite(toes)) else L[f"{side}_ankle"]
        L[f"{side}_heel"] = g(f"{side}_heel")
    L["hip"] = (L["l_hip"] + L["r_hip"]) / 2
    L["chest"] = (L["l_shoulder"] + L["r_shoulder"]) / 2
    neck = g("neck")
    L["neck"] = neck if np.all(np.isfinite(neck)) else L["chest"]
    head = g("head")
    face = np.nanmean([g("nose"), g("l_ear"), g("r_ear"), g("l_eye"), g("r_eye")], 0)
    L["head"] = head if np.all(np.isfinite(head)) else face
    L["face"] = face
    # torso (waist) joint: lower third of the spine, above the belt line
    L["waist"] = L["hip"] + 0.38 * (L["chest"] - L["hip"])
    # neck joint sits between shoulder line and head centre, slightly below the detected neck
    L["neck"] = L["chest"] + 0.55 * (L["neck"] - L["chest"]) + 0.0
    return L


def body_frame(L):
    """Character frame: up (pelvis->chest), left (r->l shoulders/hips), forward."""
    up = L["chest"] - L["hip"]
    up /= np.linalg.norm(up)
    lat = (L["l_shoulder"] - L["r_shoulder"]) + (L["l_hip"] - L["r_hip"])
    lat -= up * (lat @ up)
    lat /= np.linalg.norm(lat)
    fwd = np.cross(lat, up)  # left x up = forward
    return dict(up=up, left=lat, forward=fwd)


def bone_axis(L, joint, frame):
    """Axis along which the joint's cut plane normal points (parent -> child)."""
    side = joint[:2] if joint[:2] in ("l_", "r_") else ""
    j = joint[2:] if side else joint

    def u(a, b):
        v = L[b] - L[a]
        return v / (np.linalg.norm(v) + 1e-12)

    if j == "shoulder":
        # cut normal: blend of torso lateral direction and upper-arm direction
        lat = frame["left"] if side == "l_" else -frame["left"]
        v = 0.6 * lat + 0.4 * u(side + "shoulder", side + "elbow")
        return v / np.linalg.norm(v)
    if j == "elbow":
        a, b = u(side + "shoulder", side + "elbow"), u(side + "elbow", side + "wrist")
        v = a + b
        return v / np.linalg.norm(v)
    if j == "wrist":
        a, b = u(side + "elbow", side + "wrist"), u(side + "wrist", side + "hand")
        v = a + b
        return v / np.linalg.norm(v)
    if j == "hip":
        # oblique cut: down along thigh, outward to free the leg from the pelvis
        lat = frame["left"] if side == "l_" else -frame["left"]
        v = 0.75 * u(side + "hip", side + "knee") + 0.25 * lat
        return v / np.linalg.norm(v)
    if j == "knee":
        a, b = u(side + "hip", side + "knee"), u(side + "knee", side + "ankle")
        v = a + b
        return v / np.linalg.norm(v)
    if j == "ankle":
        return u(side + "knee", side + "ankle")
    if j == "waist":
        return frame["up"]
    if j == "neck":
        v = u("neck", "head") + frame["up"]
        return v / np.linalg.norm(v)
    raise KeyError(joint)


def section_centre(mesh, point, normal, max_r):
    """Centroid of the cross-section polygon (plane through point) that
    contains the point's projection; None if not found."""
    sec = mesh.section(plane_origin=point, plane_normal=normal)
    if sec is None:
        return None
    try:
        planar, T = sec.to_2D()
    except Exception:
        return None
    p2 = (np.linalg.inv(T) @ np.r_[point, 1])[:2]
    from shapely.geometry import Point

    best = None
    for poly in planar.polygons_full:
        if poly.area <= 0:
            continue
        d = poly.distance(Point(p2))
        if d < max_r and (best is None or d < best[0]):
            best = (d, poly)
    if best is None:
        return None
    poly = best[1]
    c = np.array(poly.centroid.coords[0])
    if not poly.contains(Point(c)):
        # concave section: use pole of inaccessibility
        from shapely.ops import polylabel

        c = np.array(polylabel(poly, tolerance=max_r * 0.01).coords[0])
    c3 = (T @ np.r_[c, 0, 1])[:3]
    radius = np.sqrt(poly.area / np.pi)
    return c3, radius, poly.area


def refine_landmarks(mesh, L, frame, joints, log=None):
    """Snap limb joints to their cross-section centres."""
    scale = np.linalg.norm(L["chest"] - L["hip"])
    out = dict(L)
    radii = {}
    for j in joints:
        jj = j[2:] if j[:2] in ("l_", "r_") else j
        n = bone_axis(L, j, frame)
        p = L[j]
        if jj in ("elbow", "knee", "wrist", "ankle"):
            res = section_centre(mesh, p, n, max_r=scale * 0.25)
            if res is not None:
                c, r, _ = res
                shift = np.linalg.norm(c - p)
                if shift < scale * 0.3:
                    out[j] = c
                    radii[j] = r
                    if log:
                        log(f"  refine {j}: moved {shift:.2f}, section r={r:.2f}")
        if not mesh.contains([out[j]])[0] and log:
            log(f"  WARNING {j} landmark outside mesh")
    return out, radii


# --------------------------------------------------------------------------
# skeleton plausibility (used to pick between orientation hypotheses)

BONES = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
         ("hip", "chest"), ("chest", "head")]


def skeleton_quality(L, inside_fn, info=None):
    """inside: fraction of bone samples inside the solid; sym: L/R bone length
    agreement; cons: triangulation inlier ratio.  Wrong interpretations (wings
    read as legs, upside-down figures) put bones through empty space."""
    pts, ok = [], 0
    for a, b in BONES:
        A, B = L.get(a), L.get(b)
        if A is None or B is None or not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            continue
        ok += 1
        t = np.linspace(0.15, 0.85, 9)[:, None]
        pts.append(A + t * (B - A))
    if ok < 6:
        return dict(q=0.0, inside=0.0, sym=0.0, cons=0.0, complete=ok / len(BONES))
    inside = float(np.mean(inside_fn(np.concatenate(pts))))
    syms = []
    pairs = [(BONES[0], BONES[2]), (BONES[1], BONES[3]), (BONES[4], BONES[6]), (BONES[5], BONES[7])]
    for (a, b), (c, d) in pairs:
        try:
            l1, l2 = np.linalg.norm(L[a] - L[b]), np.linalg.norm(L[c] - L[d])
            syms.append(min(l1, l2) / max(l1, l2, 1e-9))
        except Exception:
            pass
    sym = float(np.nanmean(syms)) if syms else 0.0
    cons = 1.0
    if info is not None:
        main = [KP[n] for n in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
                                "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")]
        cons = float(np.mean([info[i]["inliers"] / max(info[i]["n"], 1) for i in main]))
    q = inside ** 2 * sym * (0.5 + cons) * ok / len(BONES)
    return dict(q=float(q), inside=inside, sym=sym, cons=cons, complete=ok / len(BONES))


def snap_inside(L, grid, occ, names):
    """Move landmarks that fell outside the solid to the nearest interior voxel."""
    from scipy import ndimage as ndi

    _, ind = ndi.distance_transform_edt(~occ, return_indices=True)
    out = dict(L)
    moved = {}
    for k in names:
        p = L.get(k)
        if p is None or not np.all(np.isfinite(p)):
            continue
        i = np.clip(grid.to_index(p), 0, np.array(grid.shape) - 1)
        if occ[tuple(i)]:
            continue
        j = ind[:, i[0], i[1], i[2]]
        q = grid.centers(j[None])[0]
        moved[k] = float(np.linalg.norm(q - p))
        out[k] = q
    return out, moved


# --------------------------------------------------------------------------
# manual annotation support

MANUAL_REQUIRED = ["head", "neck", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
                   "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
MANUAL_OPTIONAL = ["l_hand", "r_hand", "l_toe", "r_toe", "waist"]


def complete_landmarks(L):
    """Fill derived landmarks from a (possibly hand-annotated) core set."""
    L = {k: np.asarray(v, float) for k, v in L.items() if v is not None}
    fin = lambda k: k in L and np.all(np.isfinite(L[k]))
    missing = [k for k in MANUAL_REQUIRED if not fin(k)]
    if missing:
        raise ValueError(f"missing landmarks: {missing}")
    L["hip"] = (L["l_hip"] + L["r_hip"]) / 2
    L["chest"] = (L["l_shoulder"] + L["r_shoulder"]) / 2
    if not fin("waist"):
        L["waist"] = L["hip"] + 0.38 * (L["chest"] - L["hip"])
    if not fin("face"):
        L["face"] = L["head"]
    fr = body_frame(L)
    for s in "lr":
        if not fin(f"{s}_hand"):
            L[f"{s}_hand"] = L[f"{s}_wrist"] + 0.45 * (L[f"{s}_wrist"] - L[f"{s}_elbow"])
        shin = np.linalg.norm(L[f"{s}_knee"] - L[f"{s}_ankle"])
        if not fin(f"{s}_toe"):
            L[f"{s}_toe"] = L[f"{s}_ankle"] + fr["forward"] * 0.45 * shin - fr["up"] * 0.2 * shin
        if not fin(f"{s}_heel"):
            L[f"{s}_heel"] = L[f"{s}_ankle"] - fr["forward"] * 0.15 * shin - fr["up"] * 0.2 * shin
    return L


def limb_sanity(L, inside_fn=None):
    """Flag landmarks that are probably wrong (for manual review):
    proportions vs. a humanoid prior, left/right asymmetry, bones running
    through empty space.  Returns {landmark: reason}."""
    sus = {}
    n = lambda a, b: float(np.linalg.norm(np.asarray(L[a]) - np.asarray(L[b])))
    try:
        leg = {s: n(f"{s}_hip", f"{s}_knee") + n(f"{s}_knee", f"{s}_ankle") for s in "lr"}
        arm = {s: n(f"{s}_shoulder", f"{s}_elbow") + n(f"{s}_elbow", f"{s}_wrist") for s in "lr"}
        torso = n("hip", "chest")
    except KeyError:
        return sus
    legm = max(np.mean(list(leg.values())), 1e-6)
    for s in "lr":
        r = arm[s] / legm
        if not 0.45 <= r <= 1.25:
            sus[f"{s}_elbow"] = sus[f"{s}_wrist"] = f"arm/leg length ratio {r:.2f} (expected 0.45-1.25)"
        if not 0.25 <= leg[s] / max(torso, 1e-6) * 0.25 <= 1.0:
            sus[f"{s}_knee"] = f"leg/torso ratio {leg[s]/torso:.2f}"
    for a, b in (("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_hip", "l_knee"), ("l_knee", "l_ankle")):
        ra, rb = "r" + a[1:], "r" + b[1:]
        q = min(n(a, b), n(ra, rb)) / max(n(a, b), n(ra, rb), 1e-6)
        if q < 0.6:
            longer = (a, b) if n(a, b) > n(ra, rb) else (ra, rb)
            sus.setdefault(longer[1], f"left/right bone length mismatch ({q:.2f})")
    if inside_fn is not None:
        for a, b in BONES:
            t = np.linspace(0.15, 0.85, 15)[:, None]
            P = np.asarray(L[a]) + t * (np.asarray(L[b]) - np.asarray(L[a]))
            f = float(np.mean(inside_fn(P)))
            if f < 0.5:
                sus.setdefault(b, f"bone {a}-{b} only {100*f:.0f}% inside the model")
    return sus
