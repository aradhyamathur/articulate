"""Exact solid geometry: cut parts from the solid with region volumes and add
joint hardware (ball pegs / sockets, hinge pins / holes) with manifold3d."""
from __future__ import annotations

import numpy as np
import manifold3d as m3

from .meshio import to_manifold, to_trimesh


def _frame(z):
    z = z / np.linalg.norm(z)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def _place(M, origin, z_dir):
    """Transform a primitive built along +Z at the origin."""
    R = _frame(np.asarray(z_dir, float))
    T = np.zeros((3, 4))
    T[:, :3] = R
    T[:, 3] = origin
    return M.transform(T)


def cylinder(p0, p1, r, seg=48):
    d = np.asarray(p1) - np.asarray(p0)
    h = np.linalg.norm(d)
    return _place(m3.Manifold.cylinder(h, r, r, seg), p0, d)


def cone(apex, direction, half_angle_deg, length, seg=48):
    r = length * np.tan(np.radians(half_angle_deg))
    return _place(m3.Manifold.cylinder(length, 0.0, r, seg), apex, direction)


def sphere(c, r, seg=64):
    return m3.Manifold.sphere(r, seg).translate(np.asarray(c, float))


def lock_nubs(js, cfg):
    """Lock-in nubs (friction detents), returned as (manifold, owner) with
    owner 'parent' or 'child'.  They protrude through the running clearance
    and press into the mating surface by cfg.lock_interference, so the joint
    holds a pose instead of flopping.
      ball : 4 bumps on the ball peg's equator (perpendicular to the stem) that
             press into the child's cavity wall
      hinge: 2 bumps on each face of the child tongue that rub on the forks"""
    hw, i = js.hw, cfg.lock_interference
    if hw["type"] == "ball_peg":
        sd = js.stem_dir if js.stem_dir is not None else -js.n
        R = _frame(sd)
        reach = hw["cavity_r"] + i               # outermost point of a nub
        rn = max(0.18 * hw["ball_r"], 0.2)       # nub radius
        # centre so that it sits on the ball and reaches `reach`
        d = reach - rn
        nubs = [sphere(js.c + d * (np.cos(t) * R[:, 0] + np.sin(t) * R[:, 1]), rn, 24)
                for t in np.radians([45, 135, 225, 315])]
        hw.update(lock_nubs=4, lock_nub_r=float(rn), lock_interference=float(i))
        return m3.Manifold.batch_boolean(nubs, m3.OpType.Add), "parent"
    if hw["type"] == "pin":
        a, n = js.a, js.n
        e = np.cross(n, a)
        e /= np.linalg.norm(e)
        # tongue face sits at |s| = w - gap/2, fork face at w + gap/2
        rn = cfg.gap + i
        rho = 0.5 * (hw["hole_r_free"] + js.Rk)
        if rho - rn < hw["hole_r_free"] + 0.2 or rho + rn > js.Rk - cfg.gap:
            return None, None
        nubs = []
        for sgn in (1, -1):
            for ee in (e, -e):
                nubs.append(sphere(js.c + sgn * (js.w - cfg.gap / 2) * a + rho * ee, rn, 24))
        hw.update(lock_nubs=4, lock_nub_r=float(rn), lock_interference=float(i), lock_rho=float(rho))
        return m3.Manifold.batch_boolean(nubs, m3.OpType.Add), "child"
    return None, None


def joint_hardware(js, solid, envelope=None):
    """Returns (add_to_parent, cut_from_parent, add_to_child, cut_from_child, extra_parts)."""
    hw = js.hw
    if hw["type"] == "ball_peg":
        c, n = js.c, js.n
        sd = js.stem_dir if js.stem_dir is not None else -n
        ball = sphere(c, hw["ball_r"])
        stem = cylinder(c, c + sd * hw["stem_len"], hw["stem_r"])
        env = envelope if envelope is not None else solid
        # keep the stem inside the (closed) model envelope; where it crosses an
        # internal void, an anchor boss bridges it to the parent's material
        add_p = ball + (stem ^ env)
        if hw.get("anchor_void_bridge", 0) > 0:
            t0 = js.Rk + 0.5 * hw["ball_r"]
            boss = cylinder(c + sd * t0, c + sd * hw["stem_len"], hw["stem_r"] + 0.8 * hw.get("wall", 0.8))
            add_p = add_p + (boss ^ env)
        cav = sphere(c, hw["cavity_r"])
        L = hw["carve_len"]
        channel = cylinder(c, c + sd * L, hw["channel_r"])
        cut_c = cav + channel
        if hw["cone_half_angle_deg"] > 1.0:
            # stem clearance cone, clipped to the carve radius (stays inside)
            opening = cone(c, sd, hw["cone_half_angle_deg"], L) ^ sphere(c, L)
            cut_c = cut_c + opening
        return add_p, None, None, cut_c, {}
    if hw["type"] == "peg":
        c, n = js.c, js.n
        peg = cylinder(c - n * hw["peg_len"] * 0.5, c + n * hw["peg_len"] * 0.5, hw["peg_r"], 32)
        hole = cylinder(c - n * 0.01, c + n * hw["peg_len"] * 0.5 + 0.3, hw["hole_r"], 32)
        return (peg ^ solid), None, None, hole, {}
    # hinge pin
    c, a = js.c, js.a
    p0 = c + a * (hw["pin_from"] - 3.0)
    p1 = c + a * (hw["pin_to"] + 3.0)
    hole_free = cylinder(p0, p1, hw["hole_r_free"])
    hole_snug = cylinder(p0, p1, hw["hole_r_snug"])
    # pin ends flush with the model surface
    pin = cylinder(c + a * hw["pin_from"], c + a * hw["pin_to"], hw["pin_r"], 32) ^ solid
    return None, hole_snug, None, hole_free, {f"pin_{js.name}": pin}


def build_parts(seg, specs, solid, cfg, log=print):
    """solid: manifold of the full-resolution model."""
    parts = {}
    envelope = None
    if any(js.hw.get("anchor_void_bridge", 0) > 0 for js in specs):
        envelope = to_manifold(seg.envelope_mesh()) + solid
    for name in seg.part_names:
        reg = seg.region_mesh(name, -cfg.gap / 2)
        if reg is None:
            log(f"  part {name}: empty region")
            continue
        try:
            R = to_manifold(reg)
        except ValueError:
            reg.merge_vertices()
            R = to_manifold(reg)
        parts[name] = solid ^ R
        log(f"  part {name:12s} vol {parts[name].volume():8.1f}  tris {parts[name].num_tri()}")
    extras = {}
    for js in specs:
        if js.parent not in parts or js.child not in parts:
            continue
        add_p, cut_p, add_c, cut_c, ex = joint_hardware(js, solid, envelope)
        if cut_p is not None:
            parts[js.parent] = parts[js.parent] - cut_p
        if cut_c is not None:
            parts[js.child] = parts[js.child] - cut_c
        if add_p is not None:
            # hardware must not invade any other part (the child's knob is
            # hollowed by cut_c, so the ball sits in its cavity)
            others = [m for k, m in parts.items() if k != js.parent]
            add_p = add_p - m3.Manifold.batch_boolean(others, m3.OpType.Add)
            parts[js.parent] = parts[js.parent] + add_p
        if add_c is not None:
            parts[js.child] = parts[js.child] + add_c
        js.lock = None
        if getattr(cfg, "lock", False):
            nub, owner = lock_nubs(js, cfg)
            if nub is not None:
                own = js.parent if owner == "parent" else js.child
                # nub centres lie inside the ball / tongue, so they are always
                # attached to their own part; never let one touch a third part
                third = [m for k, m in parts.items() if k not in (js.parent, js.child)]
                if third:
                    nub = nub - m3.Manifold.batch_boolean(third, m3.OpType.Add)
                parts[own] = parts[own] + nub
                other = js.child if owner == "parent" else js.parent
                js.lock = nub ^ parts[other]
        for k, v in ex.items():
            extras[k] = v
    dropped = handle_strays(parts, solid, cfg.gap, log=log, obstacles=list(extras.values()), specs=specs)
    return parts, extras, dropped


def handle_strays(parts, solid, gap, log=print, rel_drop=2e-5, obstacles=(), specs=()):
    """A cut that grazes thin detail can leave a floating shell inside a part
    (it would print as a loose crumb).  Each stray is re-attached to the part
    it is closest to by filling the clearance gap between them with original
    material; the bridge must keep >= gap/2 clearance from every other part.
    Strays that cannot be bridged safely are dropped and reported (the
    fidelity check then lists them as lost features)."""
    total = solid.volume()
    report = dict(reattached=[], dropped=[])
    names = list(parts)
    for name in names:
        comps = sorted(parts[name].decompose(), key=lambda c: -c.volume())
        if len(comps) <= 1:
            continue
        parts[name] = comps[0]
        for S in comps[1:]:
            v = S.volume()
            cen = np.array(S.bounding_box()).reshape(2, 3).mean(0).tolist()
            if v < rel_drop * total:
                report["dropped"].append(dict(part=name, volume=v, center=cen, reason="negligible"))
                continue
            # a shell holding a joint's ball peg belongs to that joint's parent only
            bb = np.array(S.bounding_box()).reshape(2, 3)
            owner = [js for js in specs if js.hw.get("type") == "ball_peg" and js.parent == name
                     and np.all(js.c >= bb[0] - 1e-6) and np.all(js.c <= bb[1] + 1e-6)]
            allowed = [name] if owner else names
            # closest part
            best, bd = None, np.inf
            for other in allowed:
                d = S.min_gap(parts[other], 4 * gap)
                if d < bd:
                    best, bd = other, d
            ok = False
            reason = ""
            if best is not None and bd < 4 * gap:
                grow = S.minkowski_sum(m3.Manifold.sphere(1.6 * gap, 12)) if S.num_tri() < 4000 else \
                    m3.Manifold.batch_hull([S]).minkowski_sum(m3.Manifold.sphere(1.6 * gap, 12))
                rest = [parts[o] for o in names if o != best] + list(obstacles)
                bridge = (solid ^ grow) - m3.Manifold.batch_boolean(rest + [S], m3.OpType.Add) if rest else (solid ^ grow)
                # keep only bridge pieces that touch S (drop crumbs of gap material)
                bridge_parts = [b for b in bridge.decompose() if b.min_gap(S, 1e-3) < 1e-3]
                bridge = m3.Manifold.batch_boolean(bridge_parts, m3.OpType.Add) if bridge_parts else m3.Manifold()
                clear = min([bridge.min_gap(parts[o], gap) for o in names if o != best] +
                            [bridge.min_gap(x, gap) for x in obstacles], default=gap)
                cand = parts[best] + S + bridge
                comps2 = sorted(cand.decompose(), key=lambda c: -c.volume())
                merged = comps2[0].volume() >= parts[best].volume() + 0.9 * v
                if clear >= 0.4 * gap and merged:
                    parts[best] = comps2[0]
                    ok = True
                    report["reattached"].append(dict(part=name, to=best, volume=v, center=cen))
                else:
                    reason = f"clearance {clear:.3f}" if clear < 0.4 * gap else "bridge does not connect"
            else:
                reason = f"too far ({bd:.2f})"
            if not ok:
                if v < 2e-4 * total:
                    report["dropped"].append(dict(part=name, volume=v, center=cen, reason=reason))
                else:  # keep large shells, flag them
                    parts[name] = parts[name] + S
                    report.setdefault("kept_loose", []).append(dict(part=name, volume=v, center=cen, reason=reason))
    log(f"  strays: re-attached {len(report['reattached'])} "
        f"({sum(r['volume'] for r in report['reattached']):.2f}), dropped {len(report['dropped'])} "
        f"({sum(r['volume'] for r in report['dropped']):.3f}), kept loose {len(report.get('kept_loose', []))}")
    return report


def fragment_report(M):
    """Volumes of the connected shells of a part (largest first)."""
    return sorted((c.volume() for c in M.decompose()), reverse=True)
