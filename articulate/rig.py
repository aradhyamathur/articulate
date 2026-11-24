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


def build_specs(L, frame, seg, part_of, cfg, log=print):
    torso = np.linalg.norm(L["chest"] - L["hip"])
    specs = []
    skipped = []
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
        specs.append(js)
        log(f"  {j:11s} {kind:5s} r_in={r_in:.2f} Rk={Rk:.2f} zone={zone_r:.2f} " +
            " ".join(f"{k}={v:.2f}" for k, v in hw.items() if isinstance(v, float)))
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
