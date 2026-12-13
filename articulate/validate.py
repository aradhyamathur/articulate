"""Assembly checks: part validity, rest-pose interference, hardware walls,
range-of-motion sweep and disassembly (insertion) path per joint."""
from __future__ import annotations

import numpy as np
import manifold3d as m3
from scipy import ndimage as ndi

from .meshio import to_trimesh
from .voxel import voxelize_solid


def rotmat(axis, deg):
    axis = axis / np.linalg.norm(axis)
    t = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def subtree(specs, root):
    kids = {}
    for js in specs:
        kids.setdefault(js.parent, []).append(js.child)
    out, stack = [], [root]
    while stack:
        s = stack.pop()
        out.append(s)
        stack += kids.get(s, [])
    return out


def part_checks(parts):
    rep = {}
    for name, M in parts.items():
        comps = M.decompose()
        vols = sorted((c.volume() for c in comps), reverse=True)
        rep[name] = dict(status=str(M.status()), volume=M.volume(), triangles=M.num_tri(),
                         genus=M.genus(), shells=len(comps),
                         stray_volume=float(sum(vols[1:])),
                         ok=bool(M.status() == m3.Error.NoError and M.volume() > 0))
    return rep


def _has_relief(js, cfg):
    return js.kind != "peg" and bool(cfg.relief or js.hw.get("relief_deg"))


def interference(parts, tol=1e-3, allowed=None):
    """Pairwise overlap volume.  `allowed`: designed interference (lock-in
    nubs) that is subtracted before measuring."""
    names = list(parts)
    boxes = {n: np.array(parts[n].bounding_box()).reshape(2, 3) for n in names}
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ba, bb = boxes[a], boxes[b]
            if np.any(ba.max(0) < bb.min(0)) or np.any(bb.max(0) < ba.min(0)):
                continue
            X = parts[a] ^ parts[b]
            v = X.volume()
            if v > tol and allowed is not None:
                v = (X - allowed).volume()
            if v > tol:
                out.append(dict(a=a, b=b, volume=v))
    return out


class VoxelScene:
    """Voxelised final parts for fast kinematic sweeps."""

    def __init__(self, parts, grid):
        self.grid = grid
        self.occ = {}
        for name, M in parts.items():
            tm = to_trimesh(M)
            self.occ[name] = voxelize_solid(tm.vertices, tm.faces, grid)

    def points(self, names, max_pts=80000, erode=1):
        m = np.zeros(self.grid.shape, bool)
        for n in names:
            m |= self.occ[n]
        if erode:
            m = ndi.binary_erosion(m, iterations=erode)
        idx = np.argwhere(m)
        if len(idx) > max_pts:
            idx = idx[np.random.default_rng(0).choice(len(idx), max_pts, replace=False)]
        return self.grid.centers(idx), m.sum()

    def static(self, names, erode=1):
        m = np.zeros(self.grid.shape, bool)
        for n in names:
            m |= self.occ[n]
        if erode:
            m = ndi.binary_erosion(m, iterations=erode)
        return m

    def hits(self, P, static):
        idx = self.grid.to_index(P)
        ok = np.all((idx >= 0) & (idx < self.grid.shape), 1)
        h = np.zeros(len(P), bool)
        h[ok] = static[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        return h


def _not_lock(js, P, pitch):
    """Mask of points that are NOT part of a hinge's lock-nub ring (the nubs
    rub on the forks by design; they must not count as a collision)."""
    hw = js.hw
    if not hw.get("lock_nubs") or js.kind != "hinge":
        return np.ones(len(P), bool)
    d = P - js.c
    s = d @ js.a
    rho = np.linalg.norm(d - s[:, None] * js.a, axis=1)
    r = hw["lock_nub_r"] + 2 * pitch
    return ~((np.abs(np.abs(s) - js.w) < r) & (np.abs(rho - hw["lock_rho"]) < r))


def rom_sweep(vs, specs, js, cfg):
    """Range of motion per axis/direction until interference exceeds tol."""
    moving = subtree(specs, js.child)
    others = [n for n in vs.occ if n not in moving and not n.startswith("pin_")]
    P, nvox = vs.points(moving)
    # ignore the hardware: points inside the socket/knuckle region rotate on
    # concentric surfaces by construction
    hw_r = js.hw.get("cavity_r", js.hw.get("hole_r_free", js.hw.get("hole_r", 0)))
    keep = np.linalg.norm(P - js.c, axis=1) > (hw_r + 2 * vs.grid.pitch)
    P = P[keep & _not_lock(js, P, vs.grid.pitch)]
    static = vs.static(others)
    if js.kind == "hinge":
        axes = {"flex": js.a}
    elif js.kind == "peg":
        axes = {"twist": js.n}
    else:
        e = np.cross(js.n, [1.0, 0, 0])
        if np.linalg.norm(e) < 0.3:
            e = np.cross(js.n, [0, 1.0, 0])
        e1 = e / np.linalg.norm(e)
        e2 = np.cross(js.n, e1)
        axes = {"tilt_a": e1, "tilt_b": e2, "twist": js.n}
    base = vs.hits(P, static).sum()
    tol = max(cfg.rom_tol_frac * len(P), 3)
    eroded = {n: vs.static([n]) for n in others}
    res = {}
    for k, ax in axes.items():
        lim, blockers = [], []
        for sgn in (1, -1):
            ok_deg, blocker = 0.0, None
            for deg in np.arange(cfg.rom_step_deg, cfg.rom_max_deg + 1e-6, cfg.rom_step_deg):
                R = rotmat(ax, sgn * deg)
                Q = (P - js.c) @ R.T + js.c
                if vs.hits(Q, static).sum() - base > tol:
                    # self-collision: which part stops the motion, and where
                    counts = {n: int(vs.hits(Q, m).sum()) for n, m in eroded.items()}
                    bn = max(counts, key=counts.get)
                    hitp = Q[vs.hits(Q, eroded[bn])]
                    blocker = dict(part=bn, at_deg=float(sgn * deg),
                                   where=hitp.mean(0).tolist() if len(hitp) else None)
                    break
                ok_deg = deg
            lim.append(ok_deg * sgn)
            blockers.append(blocker)
        res[k] = dict(axis=ax.tolist(), min_deg=float(lim[1]), max_deg=float(lim[0]),
                      blocked_by_max=blockers[0], blocked_by_min=blockers[1])
    res["rest_contact_voxels"] = int(base)
    return res


def _fk(specs, rom, angles):
    """Rest-world -> posed-world (R, t) per part for a set of joint angles."""
    by_child = {js.child: js for js in specs}
    cache = {}

    def T(part):
        if part in cache:
            return cache[part]
        if part not in by_child:
            cache[part] = (np.eye(3), np.zeros(3))
            return cache[part]
        js = by_child[part]
        Rp, tp = T(js.parent)
        Rl = np.eye(3)
        for dof, ang in angles.get(js.name, {}).items():
            Rl = rotmat(np.array(rom[js.name][dof]["axis"]), ang) @ Rl
        R = Rp @ Rl
        t = Rp @ (js.c - Rl @ js.c) + tp
        cache[part] = (R, t)
        return cache[part]

    return T


def pose_collisions(vs, specs, rom, cfg, log=print, n_poses=None, seed=0):
    """Self-collision check with ALL joints moving together: random poses
    drawn inside each DOF's measured range; for every pair of parts count
    poses where they interpenetrate (beyond one voxel of tolerance)."""
    n_poses = n_poses or cfg.pose_samples
    rng = np.random.default_rng(seed)
    names = [n for n in vs.occ if not n.startswith("pin_")]
    pts = {}
    for n in names:
        P, _ = vs.points([n], max_pts=4000)
        pts[n] = P
    occ_e = {n: vs.static([n]) for n in names}
    adj = {frozenset((js.parent, js.child)) for js in specs}
    stats = {}
    worst = {}
    for k in range(n_poses):
        angles = {}
        for js in specs:
            r = rom.get(js.name, {})
            angles[js.name] = {d: float(rng.uniform(v["min_deg"], v["max_deg"]))
                               for d, v in r.items() if isinstance(v, dict) and "min_deg" in v}
        T = _fk(specs, rom, angles)
        posed = {n: T(n) for n in names}
        for i, a in enumerate(names):
            Ra, ta = posed[a]
            for b in names[i + 1:]:
                Rb, tb = posed[b]
                Q = (pts[b] @ Rb.T + tb - ta) @ Ra  # b's points in a's rest frame
                h = int(vs.hits(Q, occ_e[a]).sum())
                if h > max(3, 0.003 * len(Q)):
                    key = f"{a}|{b}"
                    stats[key] = stats.get(key, 0) + 1
                    if h > worst.get(key, (0,))[0]:
                        worst[key] = (h, angles)
    out = []
    for key, cnt in sorted(stats.items(), key=lambda kv: -kv[1]):
        a, b = key.split("|")
        out.append(dict(a=a, b=b, adjacent=frozenset((a, b)) in adj, pose_fraction=cnt / n_poses,
                        worst_voxels=worst[key][0],
                        worst_pose={j: {d: round(v, 1) for d, v in dd.items()} for j, dd in worst[key][1].items() if dd}))
    log(f"  self-collision over {n_poses} random combined poses: " +
        (", ".join(f"{o['a']}~{o['b']} {100*o['pose_fraction']:.0f}%" for o in out[:6]) or "none"))
    return dict(n_poses=n_poses, pairs=out)


def disassembly(vs, specs, js, cfg):
    """Can the child subtree be pulled off its parent along the cut normal?
    (hardware region excluded: the ball snaps / the pin is removed first)."""
    moving = subtree(specs, js.child)
    P, _ = vs.points(moving)
    # local check: the limb near the joint must slide out of the cup; far
    # geometry (weapons, capes) can be manoeuvred during assembly
    P = P[np.linalg.norm(P - js.c, axis=1) < 2.0 * js.zone_r]
    hw_r = js.hw.get("cavity_r", js.hw.get("hole_r", 0)) + 2 * vs.grid.pitch
    if js.kind in ("ball", "peg"):
        P = P[np.linalg.norm(P - js.c, axis=1) > hw_r]
    P = P[_not_lock(js, P, vs.grid.pitch)]
    static = vs.static([js.parent])
    base = vs.hits(P, static).sum()
    base_hits = vs.hits(P, static)
    # ball joints are assembled along the stem axis (the ball snaps in along it)
    u = -js.stem_dir if (js.kind == "ball" and js.stem_dir is not None) else js.n
    worst, where, at_t = 0, None, None
    for t in np.linspace(0, 2.0 * js.Rk, 25)[1:]:
        hh = vs.hits(P + u * t, static) & ~base_hits
        if hh.sum() > worst:
            worst, where, at_t = int(hh.sum()), P[hh].mean(0), float(t)
    tol = max(cfg.rom_tol_frac * len(P), 3)
    return dict(direction=u.tolist(), pull_distance=2.0 * js.Rk, max_interference_voxels=worst,
                blocked_near=None if where is None else where.tolist(), blocked_at_t=at_t,
                blocked_height=None if where is None else float((where - js.c) @ js.n),
                ok=bool(worst <= tol))


def hardware_checks(js, cfg):
    hw = js.hw
    out = dict(wall=hw.get("wall"), wall_ok=bool(hw.get("wall", 0) >= cfg.min_wall * 0.99))
    if hw["type"] == "peg":
        out["peg_diameter"] = 2 * hw["peg_r"]
    elif hw["type"] == "ball_peg":
        out["snap_ratio"] = hw["channel_r"] / hw["ball_r"]
        out["cone_half_angle_deg"] = hw["cone_half_angle_deg"]
        out["stem_ok"] = bool(2 * hw["stem_r"] >= cfg.min_wall)
    else:
        out["pin_diameter"] = 2 * hw["pin_r"]
        out["fork_ok"] = bool(hw["fork_width"] >= cfg.min_wall)
        out["tongue_ok"] = bool(2 * js.w >= cfg.min_wall)
    return out


def _local(M, c, r):
    """Part cropped to a cube of half-size r around c, as a (small) trimesh.
    Point-in-solid tests on the full-resolution part (1M+ triangles) build
    ray-casting structures of several GB; the crop gives the same answer for
    points inside the cube at a tiny fraction of the cost."""
    from .meshio import to_trimesh

    box = m3.Manifold.cube(np.full(3, 2.0 * r)).translate(np.asarray(c, float) - r)
    loc = M ^ box
    return to_trimesh(loc) if loc.num_tri() else None


def _contains(tm, P):
    P = np.atleast_2d(P)
    return np.zeros(len(P), bool) if tm is None else tm.contains(P)


def hardware_integrity(parts, extras, specs):
    """Each joint must still be a working joint after all cuts / repairs:
    ball peg inside the parent and free inside the child's cavity; hinge pin
    passing through parent forks and child tongue; parent anchor connected."""
    out = {}
    for js in specs:
        hw = js.hw
        r = dict(ok=True, problems=[])
        if hw["type"] == "ball_peg":
            c = js.c[None]
            R = hw["cavity_r"] + 1.0
            if not _contains(_local(parts[js.parent], js.c, R), c)[0]:
                r["problems"].append("ball centre not in parent")
            if _contains(_local(parts[js.child], js.c, R), c)[0]:
                r["problems"].append("ball centre inside child (fused)")
            # ball connected to parent main shell?
            comps = parts[js.parent].decompose()
            if len(comps) > 1:
                big = max(comps, key=lambda m: m.volume())
                if not _contains(_local(big, js.c, R), c)[0]:
                    r["problems"].append("ball peg on a loose shell")
        elif hw["type"] == "pin":
            pin = extras.get(f"pin_{js.name}")
            a = js.a
            ts = np.linspace(hw["pin_from"], hw["pin_to"], 41)
            Q = js.c + ts[:, None] * a
            # sample points just outside the pin radius: must hit parent and child material
            e1 = np.cross(a, js.n)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(a, e1)
            rr = hw["hole_r_free"] + 0.25
            ring = np.concatenate([Q + rr * (np.cos(t) * e1 + np.sin(t) * e2) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
            R = max(abs(hw["pin_from"]), abs(hw["pin_to"])) + rr + 1.0
            inP = _contains(_local(parts[js.parent], js.c, R), ring)
            inC = _contains(_local(parts[js.child], js.c, R), ring)
            r["pin_support"] = dict(parent=float(inP.mean()), child=float(inC.mean()))
            if not inP.any():
                r["problems"].append("pin not held by parent forks")
            if not inC.any():
                r["problems"].append("pin not through child knuckle")
            if pin is None:
                r["problems"].append("pin missing")
        elif hw["type"] == "peg":
            q = js.c - js.n * hw["peg_r"]
            if not _contains(_local(parts[js.parent], q, hw["peg_r"] + 1.0), q[None])[0]:
                r["problems"].append("peg root not in parent")
        r["ok"] = not r["problems"]
        out[js.name] = r
    return out


def _mem():
    """Current and peak resident memory (for the [mem] log lines)."""
    d = {}
    try:
        for line in open("/proc/self/status"):
            if line.startswith(("VmRSS", "VmHWM")):
                k, v = line.split(":")
                d[k] = int(v.split()[0]) / 1e6
    except OSError:
        return ""
    return f"rss {d.get('VmRSS', 0):.1f} GB, peak {d.get('VmHWM', 0):.1f} GB"


def validate(parts, extras, specs, seg, cfg, log=print):
    rep = {}
    allp = dict(parts)
    allp.update(extras)
    rep["parts"] = part_checks(allp)
    log("  interference check ...")
    locks = [js.lock for js in specs if getattr(js, "lock", None) is not None]
    allowed = None
    if locks:
        allowed = m3.Manifold.batch_boolean(locks, m3.OpType.Add)
    rep["interference"] = interference(allp, allowed=allowed)
    rep["lock"] = {js.name: dict(nubs=js.hw.get("lock_nubs", 0), interference_mm=js.hw.get("lock_interference", 0.0),
                                 nub_r=js.hw.get("lock_nub_r", 0.0))
                   for js in specs if js.hw.get("lock_nubs")}
    log(f"  [mem] after interference: {_mem()}")
    log("  voxelising parts for kinematic checks ...")
    vs = VoxelScene(allp, seg.grid)
    log(f"  [mem] after voxel scene: {_mem()}")
    rep["joints"] = {}
    for js in specs:
        r = dict(hardware=hardware_checks(js, cfg))
        r["rom"] = rom_sweep(vs, specs, js, cfg)
        r["disassembly"] = disassembly(vs, specs, js, cfg)
        rep["joints"][js.name] = r
        rr = r["rom"]
        log(f"  {js.name:11s} " + " ".join(f"{k}[{v['min_deg']:.0f},{v['max_deg']:.0f}]"
                                          for k, v in rr.items() if isinstance(v, dict)) +
            f" pull_ok={r['disassembly']['ok']} wall={r['hardware']['wall']:.2f}")
    log(f"  [mem] after ROM/disassembly: {_mem()}")
    rep["hardware_integrity"] = hardware_integrity(parts, extras, specs)
    log(f"  [mem] after hardware integrity: {_mem()}")
    for jn, r in rep["hardware_integrity"].items():
        if not r["ok"]:
            log(f"  HARDWARE PROBLEM {jn}: {r['problems']}")
    log(f"  [mem] before self-collision: {_mem()}")
    rep["self_collision"] = pose_collisions(vs, specs, {k: v["rom"] for k, v in rep["joints"].items()}, cfg, log=log)
    bad_parts = [n for n, p in rep["parts"].items() if not p["ok"]]
    rep["summary"] = dict(
        n_parts=len(parts), n_pins=len(extras),
        invalid_parts=bad_parts,
        interfering_pairs=len(rep["interference"]),
        max_interference=max([x["volume"] for x in rep["interference"]], default=0.0),
        thin_walls=[j for j, r in rep["joints"].items() if not r["hardware"]["wall_ok"]],
        blocked_disassembly=[j for j, r in rep["joints"].items() if not r["disassembly"]["ok"]],
        stray_shells={n: p["shells"] for n, p in rep["parts"].items() if p["shells"] > 1},
        broken_joints=[j for j, r in rep["hardware_integrity"].items() if not r["ok"]],
        # non-adjacent parts hitting each other in combined poses (e.g. hand vs thigh);
        # adjacent pairs are limited by the joint ROM and listed in the full report
        self_collision_pairs=[f"{o['a']}~{o['b']} ({100*o['pose_fraction']:.0f}%)"
                              for o in rep["self_collision"]["pairs"]
                              if not o["adjacent"] and o["pose_fraction"] >= 0.05],
    )
    rep["pass"] = (not bad_parts and not rep["summary"]["blocked_disassembly"]
                   and not rep["summary"]["broken_joints"]
                   and rep["summary"]["max_interference"] < 0.05)
    return rep, vs


def fidelity(solid, solid_tm, parts, extras, specs, vs, cfg, log=print, n_samples=200_000):
    """Compare the re-assembled parts with the original model.

    * exact volume accounting with booleans: lost = original - assembly,
      added = assembly - original; lost material is decomposed into shells
      and classified as joint gap slivers, joint hardware (sockets / holes),
      or LOST FEATURES (chunky material that disappeared: a real defect).
    * surface coverage: points sampled on the original surface must lie
      within (gap + voxel) of some part; uncovered points are clustered and
      reported with their location and nearest joint.
    """
    allp = list(parts.values()) + list(extras.values())
    log(f"  [mem] fidelity start: {_mem()}")
    assembly = m3.Manifold.batch_boolean(allp, m3.OpType.Add)
    v0 = solid.volume()
    lost = solid - assembly
    added = assembly - solid
    hw_zones = []
    for js in specs:
        r = js.hw.get("cavity_r", js.hw.get("hole_r_free", js.hw.get("hole_r", 0)))
        hw_zones.append((js, r))

    def near_hw(p, extra=0.0, surface=False):
        for js, r in hw_zones:
            if surface and js.kind != "hinge":
                continue  # ball/peg hardware is internal: never excused at the surface
            if js.kind == "hinge":
                d = p - js.c
                s = d @ js.a
                rho = np.linalg.norm(d - s * js.a)
                if rho < r + extra:
                    return js.name
            elif np.linalg.norm(p - js.c) < max(r, js.Rk) + extra or \
                    _dist_to_segment(p, js.c, js.c - js.n * js.hw.get("stem_len", js.hw.get("peg_len", 0))) < r + extra:
                return js.name
        return None

    log(f"  [mem] after booleans: {_mem()}")
    # gap: clearance between parts; hardware: joint clearance + internal sockets/holes;
    # relief: intentional G.I. Joe notches; lost_feature: anything else (a defect)
    classes = dict(gap=0.0, hardware=0.0, lost_feature=0.0, relief=0.0)
    features = []
    # classify lost material on the voxel grid (decomposing the exact lost
    # solid - a thin network of clearance gaps - is extremely memory hungry)
    occ_parts = np.zeros(vs.grid.shape, bool)
    for m in vs.occ.values():
        occ_parts |= m
    lost_vox = vs_occ_orig(vs, solid_tm) & ~occ_parts
    core = ndi.binary_erosion(lost_vox, iterations=1)  # removes gap slabs (~1 voxel thick)
    vvox = vs.grid.pitch ** 3
    total_vox = max(int(lost_vox.sum()), 1)
    cc, k = ndi.label(core)
    if k:
        sizes = np.bincount(cc.ravel())[1:]
        coms = ndi.center_of_mass(core, cc, np.arange(1, k + 1))
        for idx, (sz, com) in enumerate(zip(sizes, coms), start=1):
            cen = vs.grid.lo + (np.array(com) + 0.5) * vs.grid.pitch
            # each core voxel stands for ~ (1 + 6/3) voxels of lost material once dilated
            v = float(sz) * vvox * 3.0
            in_zone = any(np.linalg.norm(cen - js.c) < js.zone_r for js in specs)
            in_relief = any(np.linalg.norm(cen - js.c) < js.zone_r for js in specs if _has_relief(js, cfg))
            if near_hw(cen, extra=cfg.gap) is not None:
                classes["hardware"] += v
            elif in_relief:
                classes["relief"] += v
            elif in_zone:  # clearance where joint surfaces meet (band corners, cup rims)
                classes["hardware"] += v
            elif sz * vvox < 0.05:  # sub-0.05 mm^3 specks
                classes["gap"] += v
            else:
                ext = np.ptp(np.argwhere(cc == idx), 0) * vs.grid.pitch
                classes["lost_feature"] += v
                features.append(dict(volume=v, center=cen.tolist(), extent=ext.tolist()))
    # everything not in a thick core is clearance gap; scale to the exact lost volume
    classes["gap"] = max(lost.volume() - classes["hardware"] - classes["relief"] - classes["lost_feature"], 0.0)
    features.sort(key=lambda f: -f["volume"])
    log(f"  [mem] after lost classification: {_mem()}")
    # surface coverage via the voxelised parts
    occ = np.zeros(vs.grid.shape, bool)
    for m in vs.occ.values():
        occ |= m
    dist = ndi.distance_transform_edt(~occ) * vs.grid.pitch
    P, _ = trimesh_sample(solid_tm, n_samples)
    idx = np.clip(vs.grid.to_index(P), 0, np.array(vs.grid.shape) - 1)
    d = dist[idx[:, 0], idx[:, 1], idx[:, 2]]
    tol = cfg.gap + 1.5 * vs.grid.pitch
    miss = d > tol
    def relief_zone(p):
        return any(np.linalg.norm(p - js.c) < 0.75 * js.zone_r for js in specs if _has_relief(js, cfg))

    if miss.any():
        hw_mask = np.array([near_hw(p, extra=2 * vs.grid.pitch, surface=True) is not None for p in P[miss]], bool)
        rl_mask = np.array([relief_zone(p) for p in P[miss]], bool) & ~hw_mask
        relief_frac = float(rl_mask.sum() / n_samples)
        hw_mask = hw_mask | rl_mask
    else:
        hw_mask = np.zeros(0, bool)
        relief_frac = 0.0
    miss_idx = np.flatnonzero(miss)[~hw_mask] if miss.any() else np.zeros(0, int)
    clusters = []
    if len(miss_idx):
        # cluster uncovered samples on the voxel grid
        lab = np.zeros(vs.grid.shape, np.int32)
        ii = idx[miss_idx]
        lab[ii[:, 0], ii[:, 1], ii[:, 2]] = 1
        cc, k = ndi.label(ndi.binary_dilation(lab > 0, iterations=1))
        ids = cc[ii[:, 0], ii[:, 1], ii[:, 2]]
        for c in range(1, k + 1):
            pts = P[miss_idx[ids == c]]
            if len(pts) < 3:
                continue
            clusters.append(dict(samples=int(len(pts)), center=pts.mean(0).tolist(),
                                 extent=np.ptp(pts, 0).tolist(),
                                 approx_area=float(len(pts) / n_samples * solid_tm.area)))
        clusters.sort(key=lambda c: -c["samples"])
    area_lost = float(len(miss_idx) / n_samples * solid_tm.area)
    log(f"  [mem] after coverage: {_mem()}")
    # visible additions: assembly surface points lying outside the original solid
    dist_out = ndi.distance_transform_edt(~vs_occ_orig(vs, solid_tm)) * vs.grid.pitch
    import trimesh as _tm

    asm = _tm.util.concatenate([_tm.Trimesh(*_mesh_arrays(m)) for m in allp])
    Pa, _ = _tm.sample.sample_surface(asm, n_samples, seed=1)
    ia = np.clip(vs.grid.to_index(Pa), 0, np.array(vs.grid.shape) - 1)
    out_d = dist_out[ia[:, 0], ia[:, 1], ia[:, 2]]
    added_vis = out_d > tol
    added_clusters = []
    if added_vis.any():
        lab = np.zeros(vs.grid.shape, bool)
        ii = ia[added_vis]
        lab[ii[:, 0], ii[:, 1], ii[:, 2]] = True
        cc, k = ndi.label(ndi.binary_dilation(lab))
        ids = cc[ii[:, 0], ii[:, 1], ii[:, 2]]
        for cidx in range(1, k + 1):
            pts = Pa[added_vis][ids == cidx]
            if len(pts) >= 3:
                added_clusters.append(dict(samples=int(len(pts)), center=pts.mean(0).tolist(),
                                           extent=np.ptp(pts, 0).tolist()))
        added_clusters.sort(key=lambda c: -c["samples"])
    res = dict(
        original_volume=v0, assembly_volume=assembly.volume(),
        lost_volume=lost.volume(), added_volume=added.volume(),
        lost_breakdown=classes, lost_features=features[:50],
        surface_samples=n_samples, surface_tolerance=tol,
        uncovered_surface_fraction=float(len(miss_idx) / n_samples),
        uncovered_area=area_lost, uncovered_clusters=clusters[:50],
        hardware_surface_openings=int(hw_mask.sum()),
        relief_surface_fraction=relief_frac,
        visible_added_fraction=float(added_vis.mean()), visible_added_clusters=added_clusters[:30],
    )
    lf_frac = classes["lost_feature"] / v0
    res["ok"] = bool(lf_frac < 1e-3 and res["uncovered_surface_fraction"] < 1.5e-3
                     and res["visible_added_fraction"] < 1e-3)
    log(f"  fidelity: lost {res['lost_volume']:.2f} ({100*res['lost_volume']/v0:.2f}%) = gaps {classes['gap']:.2f} + "
        f"hardware {classes['hardware']:.2f} + relief {classes['relief']:.2f} + LOST FEATURES {classes['lost_feature']:.3f} in {len(features)} pieces; "
        f"added {res['added_volume']:.3f} (visible {100*res['visible_added_fraction']:.3f}% of surface); uncovered surface {100*res['uncovered_surface_fraction']:.3f}% "
        f"in {len(clusters)} clusters -> ok={res['ok']}")
    return res


def vs_occ_orig(vs, solid_tm):
    if getattr(vs, "_orig_occ", None) is None:
        vs._orig_occ = voxelize_solid(solid_tm.vertices, solid_tm.faces, vs.grid)
    return vs._orig_occ


def _mesh_arrays(M):
    mm = M.to_mesh()
    return np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts)


def _dist_to_segment(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def trimesh_sample(tm, n):
    import trimesh

    P, fi = trimesh.sample.sample_surface(tm, n, seed=0)
    return np.asarray(P), fi
