"""Build JointSpecs (centre, cut normal, hinge axis, knob + hardware sizes)."""
from __future__ import annotations

import numpy as np

from .joints3d import bone_axis
from .segment import JointSpec
from .skeleton import JOINTS


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _extent_along(seg, c, d, max_t):
    """Contiguous solid extent from c along +/-d (voxel occupancy)."""
    p = seg.grid.pitch
    ts = np.arange(0, max_t, p * 0.5)
    out = []
    for sgn in (1, -1):
        P = c + sgn * ts[:, None] * d
        idx = seg.grid.to_index(P)
        ok = np.all((idx >= 0) & (idx < seg.grid.shape), 1)
        occ = np.zeros(len(ts), bool)
        occ[ok] = seg.occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        k = np.argmin(occ) if not occ.all() else len(ts)
        out.append(ts[k - 1] if k > 0 else 0.0)
    return out  # (+, -)


def _safe_cone(seg, c, axis, need, max_deg=60.0, step=2.0):
    """Largest cone half-angle about `axis` (apex c) such that every ray in
    the cone stays inside the solid for at least `need`."""
    axis = _unit(axis)
    e = np.cross(axis, [1.0, 0, 0])
    if np.linalg.norm(e) < 0.3:
        e = np.cross(axis, [0, 1.0, 0])
    e1 = _unit(e)
    e2 = np.cross(axis, e1)
    ts = np.arange(0.0, need, seg.grid.pitch * 0.5)
    best = 0.0
    for deg in np.arange(0.0, max_deg + 1e-6, step):
        th = np.radians(deg)
        phis = np.linspace(0, 2 * np.pi, 36, endpoint=False) if deg > 0 else [0.0]
        ok = True
        for ph in phis:
            d = np.cos(th) * axis + np.sin(th) * (np.cos(ph) * e1 + np.sin(ph) * e2)
            idx = seg.grid.to_index(c + ts[:, None] * d)
            inb = np.all((idx >= 0) & (idx < seg.grid.shape), 1)
            if not inb.all() or not seg.occ[idx[:, 0], idx[:, 1], idx[:, 2]].all():
                ok = False
                break
        if not ok:
            break
        best = deg
    return float(best)


def _medial_centre(seg, L, j, c, torso):
    """Joint centre on the limb's medial axis.  Shoulder/hip landmarks from a
    2D detector sit on the silhouette (often on pauldrons / tassets), so for
    those we also search a short way down the bone."""
    jj = j[2:] if j[:2] in ("l_", "r_") else j
    cands = [c]
    nxt = {"shoulder": "elbow", "hip": "knee"}.get(jj)
    if nxt is not None:
        e = L[j[:2] + nxt]
        cands += [c + t * (e - c) for t in (0.08, 0.16, 0.24)]
    best, bs = None, -np.inf
    for k, p in enumerate(cands):
        q = seg.centre_inside(p, r=max(0.08 * torso, 3 * seg.grid.pitch))
        sc = seg.depth_at(q) - 0.2 * np.linalg.norm(q - c)
        if sc > bs:
            best, bs = q, sc
    return best


_LIMB_END = {"shoulder": "elbow", "elbow": "wrist", "wrist": "hand",
             "hip": "knee", "knee": "ankle", "ankle": "toe"}


def _ray_len(seg, P, d, max_t):
    ts = np.arange(0, max_t, seg.grid.pitch * 0.5)
    idx = seg.grid.to_index(P + ts[:, None] * d)
    ok = np.all((idx >= 0) & (idx < seg.grid.shape), 1)
    occ = np.zeros(len(ts), bool)
    occ[ok] = seg.occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return ts[np.argmin(occ)] if not occ.all() else max_t


def limb_bound(seg, L, j, c, Rk, cfg, n=None):
    """Measure the child limb and place a bounding plane on its medial side
    (towards the body axis).  Returns (m, R_lim) or (None, inf).

    The limb's radius is measured from rays in its cross-sections that point
    away from the body (a limb resting against the torso has unbounded medial
    rays), so the bound sits just past the limb's own medial surface.  The
    bound is only used where body material lies right beside the limb on the
    child side of the cut; a free limb keeps the plain (twist-symmetric) cut."""
    side, jj = j[:2], j[2:]
    # only where a limb meets the trunk: further down the chain the material
    # beside a limb is a third part (held weapon, other leg), which the CSG
    # field blending already protects, and bounding there only costs twist
    if side not in ("l_", "r_") or jj not in ("shoulder", "hip"):
        return None, np.inf
    end = np.asarray(L.get(side + _LIMB_END[jj], np.full(3, np.nan)), float)
    if not np.all(np.isfinite(end)):
        return None, np.inf
    b = _unit(end - c)
    # body axis: hip -> chest line; medial = from the joint towards it, perpendicular to the limb
    h0, h1 = np.asarray(L["hip"], float), np.asarray(L["chest"], float)
    ax = _unit(h1 - h0)
    q = h0 + ((c - h0) @ ax) * ax
    m = q - c
    m = m - (m @ b) * b
    if np.linalg.norm(m) < 1e-6:
        return None, np.inf
    m = _unit(m)
    e2 = np.cross(b, m)
    lat, med = [], []
    bone = np.linalg.norm(end - c)
    for t in (0.2, 0.35, 0.5, 0.65, 0.8):
        P = seg.centre_inside(c + t * (end - c), r=3 * seg.grid.pitch)
        for th in np.radians(np.arange(0, 360, 15)):
            d = np.cos(th) * m + np.sin(th) * e2
            # rays away from the body measure the limb's half-width (its medial
            # half-width mirrors it; front/back depth is a different size)
            if d @ m < -0.5:
                lat.append(_ray_len(seg, P, d, 0.6 * bone))
            elif d @ m > 0.5:
                med.append(_ray_len(seg, P, d, 0.6 * bone))
    if not lat or not med:
        return None, np.inf
    R_lat = float(np.median(lat)) * 1.15 + cfg.gap
    med = np.asarray(med)
    free = med <= 1.6 * R_lat  # medial rays that leave the limb into air
    # is the bound needed?  Body material right beside the limb's medial side,
    # on the child side of the cut, would be swallowed by an unbounded cut.
    # (Sampling a slab, not single rays: one air crease between sleeve and
    # vest stops a ray although the arm is fused just above/below it.)
    p = seg.grid.pitch
    # where the limb's medial side is free its surface can sit a little past
    # R_lat; look for body material beyond that, not inside the limb itself
    R_free = max(R_lat, float(np.percentile(med[free], 75)) + cfg.gap) if free.any() else R_lat
    T, U, W = np.meshgrid(np.arange(0.0, bone, p), np.arange(R_free, R_free + 1.5, p),
                          np.arange(-R_lat, R_lat + 1e-9, p), indexing="ij")
    X = c + T.reshape(-1, 1) * b + U.reshape(-1, 1) * m + W.reshape(-1, 1) * e2
    if n is not None:
        X = X[(X - c) @ n > 0]
    idx = seg.grid.to_index(X)
    ok = np.all((idx >= 0) & (idx < seg.grid.shape), 1)
    body = seg.occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]].mean() if ok.any() else 0.0
    if body < 0.02:
        # the limb is free of the body: an unbounded cut is fine and keeps
        # the child rotationally symmetric about the cut normal (twist)
        return None, np.inf
    # the bound sits at the limb's own (mirrored) half-width: further out and
    # the arm takes a strip of the torso flank it rests against again
    R = R_lat
    # the knob sphere is unioned into the child (phi = min(bound, |d|-Rk)), so
    # it stays whole even when the bound is tighter than Rk; it then sits in
    # a cup in the body, which is the ball joint we want
    return m, max(R, 2 * seg.grid.pitch)


def knob_budget(L, seg, part_of, cfg, torso, log=print):
    """Ball knobs of joints that share a body part (waist + both hips in a short
    pelvis, neck + shoulders) are sized independently from the local limb
    radius and can overlap, which hollows the shared part out (no material
    left to anchor the ball pegs).  Shrink each overlapping pair until the
    two knobs no longer intersect (one clearance gap apart; knobs that are
    already apart are left alone).  Returns {joint: Rk cap}."""
    info = {}
    for j in cfg.joints:
        pseg, cseg, lm, kind = JOINTS[j]
        if kind == "hinge" or part_of[pseg] == part_of[cseg]:
            continue
        c = np.asarray(L[lm], float)
        if not np.all(np.isfinite(c)):
            continue
        c = _medial_centre(seg, L, j, c, torso)
        r_in = seg.depth_at(c)
        kf = 1.0 if j == "waist" else cfg.knob_factor
        info[j] = dict(c=c, Rk=max(kf * r_in, r_in + 2 * seg.grid.pitch), r_in=r_in,
                       parent=part_of[pseg])
    cap = {j: v["Rk"] for j, v in info.items()}
    names = list(info)
    for _ in range(3):
        changed = False
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                A, B = info[names[a]], info[names[b]]
                # only cups carved into the same parent compete for its material
                if A["parent"] != B["parent"]:
                    continue
                d = np.linalg.norm(A["c"] - B["c"])
                room = d - cfg.gap
                ra, rb = cap[names[a]], cap[names[b]]
                if ra + rb > room + 1e-6:
                    # shrink proportionally, but never below 0.8 x the limb's
                    # own radius (smaller and the "ball" is just a flat cut)
                    fa, fb = 0.8 * A["r_in"], 0.8 * B["r_in"]
                    f = max(room, 0) / (ra + rb)
                    na, nb = max(ra * f, fa), max(rb * f, fb)
                    if na + nb > room:  # one hit its floor: give the rest to the other
                        na = max(min(na, room - nb), fa)
                        nb = max(min(nb, room - na), fb)
                    changed |= (na, nb) != (ra, rb)
                    cap[names[a]], cap[names[b]] = na, nb
        if not changed:
            break
    for j in names:
        if cap[j] < info[j]["Rk"] - 1e-6:
            log(f"  knob budget {j}: Rk {info[j]['Rk']:.2f} -> {cap[j]:.2f} (cups of neighbouring joints "
                f"share the {info[j]['parent']})")
    return cap


def build_specs(L, frame, seg, part_of, cfg, log=print):
    torso = np.linalg.norm(L["chest"] - L["hip"])
    specs = []
    skipped = []
    rk_cap = knob_budget(L, seg, part_of, cfg, torso, log=log)
    for j in cfg.joints:
        pseg, cseg, lm, kind = JOINTS[j]
        kind = "hinge" if kind == "hinge" else "ball"
        parent, child = part_of[pseg], part_of[cseg]
        if parent == child:
            continue
        c = np.asarray(L[lm], float)
        if not np.all(np.isfinite(c)):
            log(f"  skip {j}: landmark missing")
            continue
        n = bone_axis(L, j, frame)
        # pull the centre to the medial axis of the local cross-section
        c = _medial_centre(seg, L, j, c, torso)
        r_in = seg.depth_at(c)
        if r_in < 2 * seg.grid.pitch:
            log(f"  skip {j}: limb too thin at joint (r={r_in:.2f}) — check the landmark")
            skipped.append((j, None))
            continue
        a = None
        w = 0.0
        if kind == "hinge":
            side = j[:2]
            jj = j[2:]
            up_, mid_, lo_ = (("shoulder", "elbow", "wrist") if jj == "elbow" else ("hip", "knee", "ankle"))
            u1 = _unit(L[side + mid_] - L[side + up_])
            u2 = _unit(L[side + lo_] - L[side + mid_])
            bend = np.cross(u1, u2)
            lat = frame["left"]
            if np.linalg.norm(bend) < 0.25:  # nearly straight: use the body's lateral axis
                a = lat.copy()
            else:
                a = _unit(bend)
                # blend toward the lateral axis to stay anatomically plausible
                if a @ lat < 0:
                    a = -a
                a = _unit(a + 0.5 * lat)
            a = _unit(a - (a @ n) * n)
            tp, tm = _extent_along(seg, c, a, 3 * torso)
            c = c + a * (tp - tm) / 2  # centre the knuckle across the limb
            half = (tp + tm) / 2
            w = max(cfg.tongue_fraction * half, cfg.min_wall + cfg.gap)
        # the waist mostly twists: a big knob would hollow the pelvis where the
        # hip pegs need to anchor
        kf = 1.0 if j == "waist" else cfg.knob_factor
        Rk = max(kf * r_in, r_in + 2 * seg.grid.pitch)
        if j in rk_cap:
            Rk = min(Rk, rk_cap[j])
        if kind == "hinge":
            zone_r = np.hypot(half + 2 * seg.grid.pitch, Rk) * 1.3
        else:
            zone_r = Rk * 1.6 + 2 * seg.grid.pitch
        hw = {}
        cl = cfg.hw_clearance
        if kind == "ball" and r_in - cfg.min_wall - cl < 0.5:
            # too thin for a ball peg: fall back to a twist peg (1 DOF)
            kind = "peg"
        if kind == "peg":
            rp = r_in - cfg.min_wall - cl
            if rp < 0.35:
                need = (cfg.min_wall + cl + 0.5) / max(r_in, 1e-6)
                log(f"  skip {j}: limb too thin for any hardware (r_in={r_in:.2f}); needs ~x{need:.1f} scale")
                skipped.append((j, need))
                continue
            hw = dict(type="peg", peg_r=rp, hole_r=rp + cl, peg_len=Rk + 2.5 * rp,
                      wall=r_in - rp - cl)
        elif kind == "ball":
            rb = min(cfg.ball_fraction * Rk, r_in - cfg.min_wall - cl)
            rs = 0.55 * rb
            ch = cfg.snap_ratio * rb  # insertion channel: ball snaps through it
            carve = Rk + cfg.gap + seg.grid.pitch
            # widest stem-clearance cone that stays min_wall inside the surface
            beta = _safe_cone(seg, c, -n, carve + cfg.min_wall, max_deg=60.0)
            hw = dict(type="ball_peg", ball_r=rb, stem_r=rs, cavity_r=rb + cl,
                      channel_r=ch, carve_len=carve,
                      cone_half_angle_deg=beta,
                      stem_len=Rk + 2.5 * rb,
                      wall=r_in - rb - cl,
                      snap_ratio=ch / rb,
                      tilt_rom_deg=float(max(beta - np.degrees(np.arctan2(rs, rb)), 0.0)))
        else:
            rp = float(np.clip(cfg.pin_fraction * r_in, cfg.pin_min_r, cfg.pin_max_r))
            rp = min(rp, r_in - cfg.min_wall - cl)
            if rp < 0.3 or half - w - cfg.gap / 2 < cfg.min_wall * 0.75:
                need = (cfg.min_wall + cl + cfg.pin_min_r) / max(r_in, 1e-6)
                log(f"  skip {j}: limb too thin for a pinned hinge (r_in={r_in:.2f}); "
                    f"needs ~x{need:.1f} scale")
                skipped.append((j, need))
                continue
            tp, tm = _extent_along(seg, c, a, 3 * torso)
            hw = dict(type="pin", pin_r=rp, hole_r_free=rp + cl, hole_r_snug=rp + 0.35 * cl,
                      pin_from=-tm + 0.25, pin_to=tp - 0.25, wall=r_in - rp - cl,
                      fork_width=half - w - cfg.gap / 2)
        js = JointSpec(j, kind, parent, child, c, n, a, r_in, Rk, w, zone_r, hw)
        if getattr(cfg, "limb_bound", True):
            js.m, js.R_lim = limb_bound(seg, L, j, c, Rk, cfg, n)
        specs.append(js)
        log(f"  {j:11s} {kind:5s} r_in={r_in:.2f} Rk={Rk:.2f} zone={zone_r:.2f} " +
            " ".join(f"{k}={v:.2f}" for k, v in hw.items() if isinstance(v, float)) +
            (f" limb_bound={js.R_lim:.2f}" if np.isfinite(js.R_lim) else ""))
    # outward order: torso joints first so limb zones refine afterwards
    order = ["waist", "neck", "l_shoulder", "r_shoulder", "l_hip", "r_hip",
             "l_elbow", "r_elbow", "l_knee", "r_knee", "l_wrist", "r_wrist", "l_ankle", "r_ankle"]
    specs.sort(key=lambda s: order.index(s.name))
    scales = [n for _, n in skipped if n is not None]
    if scales:
        h = seg.grid.shape[int(np.argmax(seg.grid.shape))] * seg.grid.pitch
        log(f"  NOTE {len(skipped)} joint(s) skipped: {[j for j, _ in skipped]}. Printing at "
            f"~{max(scales):.1f}x (about {max(scales) * h:.0f} mm on the long axis) would allow all of them.")
    build_specs.skipped = skipped
    return specs
