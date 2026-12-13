"""Joint specification + volumetric segmentation of the solid into rigid parts.

Pipeline
  occupancy grid  ->  bone-marker watershed on the distance transform
  (separates accessories / armour that merely touch another limb at their
  thinnest connection)  ->  joint zones relabelled by analytic joint fields
  ->  per-part signed fields  ->  region solids (marching cubes)

Joint fields (child = phi < 0):
  ball  : child = sphere(c, Rk)  U  half-space beyond the cut plane
          -> the limb end becomes a ball sitting in a cup in the parent,
             which can rotate about c without the cut faces colliding.
  hinge : 3-knuckle hinge about axis a through c. Central band |s|<w: child
          knuckle (cylinder radius Rk); outer bands: parent forks.  All
          contact surfaces are cylinders about a or planes normal to a, so
          rotation about a is collision free.
Inside a joint zone the field is analytic, so marching cubes reproduces the
cut planes / cylinders / spheres exactly (linear fields are exact for MC).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .skeleton import JOINTS, SEGMENTS
from .voxel import Grid, make_grid, voxelize_solid


@dataclass
class JointSpec:
    name: str
    kind: str          # 'ball' | 'hinge'
    parent: str
    child: str
    c: np.ndarray      # rotation centre
    n: np.ndarray      # cut normal (parent -> child)
    a: np.ndarray | None  # hinge axis
    r_in: float        # inscribed limb radius at the joint
    Rk: float          # knob radius
    w: float = 0.0     # hinge tongue half width
    zone_r: float = 0.0
    hw: dict = field(default_factory=dict)
    stem_dir: np.ndarray | None = None  # direction of the parent anchor (default -n)
    # limb-bounded cutter: the child side of the cut is not an infinite
    # half-space but stops at a plane parallel to the limb on its medial side
    # (unit normal m pointing from the limb towards the body, offset R_lim from
    # c).  Arms hanging against the torso / legs pressed together: the tilted
    # cut plane would otherwise slice through the body next to the limb.
    m: np.ndarray | None = None
    R_lim: float = np.inf
    lock: object = None  # manifold of the lock-in nubs (designed interference)

    def child_side(self, X):
        """Signed field of the (bounded) child half-space, negative inside."""
        d = X - self.c
        H = -(d @ self.n)
        if self.m is not None and np.isfinite(self.R_lim):
            H = np.maximum(H, d @ self.m - self.R_lim)
        return H

    def phi(self, X):
        d = X - self.c
        H = self.child_side(X)
        if self.kind == "hinge":
            s = d @ self.a
            rho = np.linalg.norm(d - s[..., None] * self.a, axis=-1)
            phiA = np.minimum(H, rho - self.Rk)
            phiB = np.maximum(H, self.Rk - rho)
            band = np.abs(s) - self.w
            return np.minimum(np.maximum(band, phiA), np.maximum(-band, phiB))
        if self.kind == "peg":  # twist only: plain cut plane
            return H
        rho = np.linalg.norm(d, axis=-1)
        return np.minimum(H, rho - self.Rk)

    def to_dict(self):
        return dict(name=self.name, kind=self.kind, parent=self.parent, child=self.child,
                    center=self.c.tolist(), normal=self.n.tolist(),
                    axis=None if self.a is None else self.a.tolist(),
                    r_in=self.r_in, knob_radius=self.Rk, tongue_half_width=self.w,
                    zone_radius=self.zone_r, hardware=self.hw,
                    stem_dir=None if self.stem_dir is None else self.stem_dir.tolist(),
                    medial=None if self.m is None else self.m.tolist(),
                    limb_bound=float(self.R_lim) if np.isfinite(self.R_lim) else None)


# ---------------------------------------------------------------------------

def segment_map(joints):
    """Map every skeleton segment to the rigid part it ends up in (segments
    whose joint is disabled merge into their parent)."""
    parent_of = {ch: (j, p) for j, (p, ch, _, _) in JOINTS.items()}
    m = {}
    for s in SEGMENTS:
        cur = s
        while cur in parent_of and parent_of[cur][0] not in joints:
            cur = parent_of[cur][1]
        m[s] = cur
    return m


def _poly_markers(L, pts, trims, grid, occ):
    """Voxel indices along a polyline (with fractional trims at the ends)."""
    out = []
    for (a, b), (ta, tb) in zip(pts, trims):
        A, B = L[a], L[b]
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            continue
        n = max(int(np.linalg.norm(B - A) / (grid.pitch * 0.5)), 2)
        t = np.linspace(ta, 1 - tb, n)
        P = A + t[:, None] * (B - A)
        idx = grid.to_index(P)
        ok = np.all((idx >= 0) & (idx < grid.shape), 1)
        idx = idx[ok]
        ok = occ[idx[:, 0], idx[:, 1], idx[:, 2]]
        out.append(idx[ok])
    return np.concatenate(out) if out else np.zeros((0, 3), int)


MARKER_BONES = {
    "pelvis": [(("hip", "l_hip"), (0, 0.25)), (("hip", "r_hip"), (0, 0.25)), (("hip", "waist"), (0, 0.45))],
    "chest": [(("waist", "chest"), (0.35, 0)), (("chest", "neck"), (0, 0.35)),
              (("chest", "l_shoulder"), (0, 0.45)), (("chest", "r_shoulder"), (0, 0.45))],
    "head": [(("neck", "head"), (0.35, 0)), (("head", "face"), (0, 0))],
}
for _s in ("l", "r"):
    MARKER_BONES.update({
        f"{_s}_upper_arm": [((f"{_s}_shoulder", f"{_s}_elbow"), (0.3, 0.3))],
        f"{_s}_forearm": [((f"{_s}_elbow", f"{_s}_wrist"), (0.3, 0.25))],
        f"{_s}_hand": [((f"{_s}_wrist", f"{_s}_hand"), (0.35, 0))],
        f"{_s}_thigh": [((f"{_s}_hip", f"{_s}_knee"), (0.3, 0.3))],
        f"{_s}_shin": [((f"{_s}_knee", f"{_s}_ankle"), (0.3, 0.2))],
        f"{_s}_foot": [((f"{_s}_ankle", f"{_s}_toe"), (0.3, 0)), ((f"{_s}_heel", f"{_s}_toe"), (0.1, 0.1))],
    })


class Segmentation:
    def __init__(self, solid_tm, L, cfg, log=print):
        self.cfg = cfg
        self.log = log
        ext = solid_tm.extents.max()
        pitch = ext / cfg.voxels_long_axis
        self.grid = make_grid(solid_tm.bounds, pitch, pad=8)
        self.occ = voxelize_solid(solid_tm.vertices, solid_tm.faces, self.grid)
        self.edt = ndi.distance_transform_edt(self.occ) * pitch
        self.L = L
        log(f"grid {self.grid.shape} pitch {pitch:.3f}, occupied {self.occ.sum()}")

    def depth_at(self, P):
        """Inscribed radius (distance to surface) at a world point."""
        idx = self.grid.to_index(P)
        idx = np.clip(idx, 0, np.array(self.grid.shape) - 1)
        return float(self.edt[tuple(idx)])

    def centre_inside(self, P, r=None):
        """Move a point to the deepest voxel in its neighbourhood (medial)."""
        r = r or 4 * self.grid.pitch
        idx = self.grid.to_index(P)
        k = int(np.ceil(r / self.grid.pitch))
        lo = np.maximum(idx - k, 0)
        hi = np.minimum(idx + k + 1, self.grid.shape)
        sub = self.edt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        ii = np.indices(sub.shape).reshape(3, -1).T + lo
        C = self.grid.centers(ii)
        d = np.linalg.norm(C - P, axis=1)
        score = sub.reshape(-1) - 0.35 * d  # prefer deep but close
        score[d > r] = -np.inf
        return C[np.argmax(score)]

    # -----------------------------------------------------------------------
    def watershed(self, part_of, specs=()):
        from skimage.segmentation import watershed

        names = sorted(set(part_of.values()), key=list(SEGMENTS).index)
        self.part_names = names
        markers = np.zeros(self.grid.shape, np.int32)
        for seg, bones in MARKER_BONES.items():
            lab = names.index(part_of[seg]) + 1
            pts = [b for b, _ in bones]
            trims = [t for _, t in bones]
            idx = _poly_markers(self.L, pts, trims, self.grid, self.occ)
            if len(idx) == 0:
                self.log(f"  WARNING no marker voxels for {seg}")
                continue
            markers[idx[:, 0], idx[:, 1], idx[:, 2]] = lab
        # thicken bone markers into tubes (a 1-voxel line through armour gaps is
        # easily out-flooded by a deep neighbouring basin)
        tube = ndi.grey_dilation(markers, size=(3, 3, 3)) * self.occ
        markers = np.where(markers > 0, markers, tube).astype(np.int32)
        # joints are authoritative: seed the child knuckle / parent cup of
        # every joint so no foreign basin can flood through a joint
        for js in specs:
            P, C = names.index(js.parent) + 1, names.index(js.child) + 1
            r = min(js.Rk * 1.2, js.zone_r)
            lo = np.maximum(self.grid.to_index(js.c - r), 0)
            hi = np.minimum(self.grid.to_index(js.c + r) + 1, self.grid.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            ii = np.indices(markers[sl].shape).reshape(3, -1).T + lo
            X = self.grid.centers(ii)
            ph = js.phi(X).reshape(markers[sl].shape)
            d = np.linalg.norm(X - js.c, axis=1).reshape(ph.shape)
            occ = self.occ[sl]
            # only the limb core (deep voxels) - not armour that happens to be near
            core = occ & (d < r) & (self.edt[sl] > 0.35 * js.r_in)
            m = markers[sl]
            m[core & (ph < -2 * self.grid.pitch)] = C
            m[core & (ph > 2 * self.grid.pitch)] = P
        # watershed on inverted distance: floods thick regions first, borders
        # settle on thin necks (armour plates touching, swords touching legs)
        labels = watershed(-self.edt, markers, mask=self.occ)
        self.labels = labels
        self.markers = markers
        return labels

    def apply_joint_zones(self, specs):
        names = self.part_names
        for js in specs:
            P, C = names.index(js.parent) + 1, names.index(js.child) + 1
            r = js.zone_r
            lo = np.maximum(self.grid.to_index(js.c - r), 0)
            hi = np.minimum(self.grid.to_index(js.c + r) + 1, self.grid.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            sub = self.labels[sl]
            ii = np.indices(sub.shape).reshape(3, -1).T + lo
            X = self.grid.centers(ii)
            inzone = (np.linalg.norm(X - js.c, axis=1) < r).reshape(sub.shape)
            sel = inzone & ((sub == P) | (sub == C))
            ph = js.phi(X).reshape(sub.shape)
            sub[sel & (ph < 0)] = C
            sub[sel & (ph >= 0)] = P
            self._propagate_plane(js, P, C)
            self._ensure_parent_link(js, P, C)

    def _propagate_plane(self, js, P, C):
        """Near a joint the cut plane is authoritative: material labelled as
        the parent on the child side of the plane (and connected to the joint's
        child region) becomes child, and vice versa.  Otherwise a watershed
        border lying below e.g. a knee plate would strand the child knuckle."""
        R2 = js.zone_r * (2.5 if js.kind == "hinge" else 1.5)
        lo = np.maximum(self.grid.to_index(js.c - R2), 0)
        hi = np.minimum(self.grid.to_index(js.c + R2) + 1, self.grid.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        sub = self.labels[sl]
        ii = np.indices(sub.shape).reshape(3, -1).T + lo
        X = self.grid.centers(ii)
        d = np.linalg.norm(X - js.c, axis=1).reshape(sub.shape)
        h = ((X - js.c) @ js.n).reshape(sub.shape)
        Hc = js.child_side(X).reshape(sub.shape)
        inzone = d < js.zone_r
        inball = d < R2
        for src, dst, side in ((P, C, Hc < 0), (C, P, h < 0)):
            seed = inzone & (sub == dst) & side
            cand = (sub == src) & side & ~inzone & inball
            lab, k = ndi.label(cand | seed)
            if k == 0:
                continue
            ids = np.unique(lab[seed])
            ids = ids[ids > 0]
            flip = np.isin(lab, ids) & cand
            sub[flip] = dst

    def _ensure_parent_link(self, js, P, C, mask=None):
        """The parent-side cup of a joint must be connected to the parent's
        main body (armour of the child - e.g. pauldrons - can wrap around it).
        If not, carve a parent channel from the cup to the nearest main-body
        voxel; the ball-peg stem is then routed along it."""
        lab = self.labels
        cc, k = ndi.label((lab == P) if mask is None else mask)
        if k == 0:
            return False
        mk = np.bincount(cc[self.markers == P], minlength=k + 1)
        mk[0] = 0
        main = int(np.argmax(mk)) if mk.max() > 0 else int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        # cup voxels: parent side of the joint field, just outside the knob
        r = js.zone_r
        lo = np.maximum(self.grid.to_index(js.c - r), 0)
        hi = np.minimum(self.grid.to_index(js.c + r) + 1, self.grid.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        ii = np.indices(cc[sl].shape).reshape(3, -1).T + lo
        X = self.grid.centers(ii)
        dist = np.linalg.norm(X - js.c, axis=1)
        cupsel = ((cc[sl].reshape(-1) > 0) & (dist < js.Rk + 4 * self.grid.pitch) & (js.phi(X) > 0))
        ids = np.unique(cc[sl].reshape(-1)[cupsel])
        if main in ids or len(ids) == 0:
            return False
        pts = np.argwhere(cc == main)
        Q = self.grid.centers(pts)
        q = Q[np.argmin(np.linalg.norm(Q - js.c, axis=1))]
        d = q - js.c
        L = np.linalg.norm(d)
        d = d / max(L, 1e-9)
        if d @ js.n > 0.3:
            self.log(f"  WARNING {js.name}: parent cup isolated and no safe channel (dir into child)")
            return False
        rc = max(0.7 * js.r_in, js.hw.get("stem_r", 0.5) + self.cfg.min_wall)
        # voxels within rc of the segment [c + d*Rk*0.8, q + d*2p]
        a = js.c + d * js.Rk * 0.8
        b = q + d * 2 * self.grid.pitch
        lo = np.maximum(self.grid.to_index(np.minimum(a, b) - rc) - 1, 0)
        hi = np.minimum(self.grid.to_index(np.maximum(a, b) + rc) + 2, self.grid.shape)
        sl = tuple(slice(x, y) for x, y in zip(lo, hi))
        ii = np.indices(lab[sl].shape).reshape(3, -1).T + lo
        X = self.grid.centers(ii)
        ab = b - a
        t = np.clip((X - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        dseg = np.linalg.norm(X - (a + t[:, None] * ab), axis=1).reshape(lab[sl].shape)
        knob = (np.linalg.norm(X - js.c, axis=1) < js.Rk).reshape(lab[sl].shape)
        sub = lab[sl]
        carve = (dseg < rc) & (sub > 0) & ~knob
        sub[carve] = P
        js.stem_dir = d
        js.hw["stem_len"] = float(max(js.hw.get("stem_len", 0), L + 2 * js.hw.get("ball_r", 0.5)))
        self.log(f"  {js.name}: parent cup was isolated -> carved {carve.sum()} voxel channel "
                 f"(len {L:.2f}, r {rc:.2f}) to the {js.parent}")
        return True

    def envelope(self, close_mm=1.2):
        """Closed occupancy: the figure with internal voids (gaps between armour
        plates, hollow interiors) filled.  Anchor bosses may fill those voids
        without ever changing the visible outside."""
        if getattr(self, "_env", None) is None:
            k = max(int(np.ceil(close_mm / self.grid.pitch)), 1)
            st = ndi.generate_binary_structure(3, 1)
            env = ndi.binary_closing(np.pad(self.occ, k), structure=st, iterations=k)[k:-k, k:-k, k:-k]
            env = ndi.binary_fill_holes(env) | self.occ
            # only voids at least 0.5 mm inside the closed shape: shallow external
            # crevices stay open, so bridging never changes the visible surface
            depth = ndi.distance_transform_edt(env) * self.grid.pitch
            self._env = self.occ | (env & (depth >= 0.5))
        return self._env

    def envelope_mesh(self):
        import trimesh
        from skimage.measure import marching_cubes

        env = self.envelope()
        f = ndi.gaussian_filter(env.astype(np.float32), 0.6)
        f = np.pad(f, 1)
        v, faces, _, _ = marching_cubes(f, level=0.5, spacing=(self.grid.pitch,) * 3)
        v = v + self.grid.lo + (-1 + 0.5) * self.grid.pitch
        tm = trimesh.Trimesh(v, faces[:, ::-1], process=True)
        if tm.volume < 0:
            tm.invert()
        return tm

    def route_stems(self, specs, max_dev_deg=10.0):
        """Choose the ball-peg stem axis near -n (assembly is along n, so the
        stem must stay close to it) whose path reaches the parent's material
        soonest and deepest; internal voids on the way are bridged by an anchor
        boss (only inside the closed envelope).  Paths through the child, a
        third part, or the outside are rejected."""
        g = self.cfg.gap
        p = self.grid.pitch
        env = self.envelope()
        N = 2000
        k = np.arange(N) + 0.5
        phi = np.arccos(1 - 2 * k / N)
        th = np.pi * (1 + 5 ** 0.5) * k
        D = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
        for js in specs:
            if js.hw.get("type") != "ball_peg":
                continue
            F = self.fields[js.parent]
            prior = -js.n
            cand = np.vstack([prior, D[D @ prior > np.cos(np.radians(max_dev_deg))]])
            t0 = js.Rk + g + p
            anchor = max(3 * js.hw["ball_r"], 4 * p)
            ts = np.arange(t0, t0 + 4 * js.Rk + anchor, p * 0.5)
            best = None
            for d in cand:
                P = js.c + ts[:, None] * d
                i = self.grid.to_index(P)
                ok = np.all((i >= 0) & (i < self.grid.shape), 1)
                st = np.full(len(ts), 3)  # 0 parent, 1 void, 2 other, 3 outside
                ii = i[ok]
                o = self.occ[ii[:, 0], ii[:, 1], ii[:, 2]]
                par = o & (F[ii[:, 0], ii[:, 1], ii[:, 2]] < -g / 2)
                vd = ~o & env[ii[:, 0], ii[:, 1], ii[:, 2]]
                st_ok = np.where(par, 0, np.where(vd, 1, np.where(o, 2, 3)))
                st[ok] = st_ok
                acc, void, end = 0.0, 0.0, None
                for kk, sv in enumerate(st):
                    if sv == 0:
                        acc += p * 0.5
                    elif sv == 1:
                        void += p * 0.5
                    else:
                        if acc == 0 and kk * p * 0.5 < 2 * p:  # tolerate the gap right at the cup
                            continue
                        break
                    if acc >= anchor:
                        end = ts[kk]
                        break
                score = min(acc / anchor, 1.0) - 0.3 * void / anchor + 0.05 * (d @ prior)
                if best is None or score > best[0]:
                    best = (score, d, end if end is not None else ts[kk], acc, void)
            score, d, end, acc, void = best
            js.stem_dir = d
            js.hw["stem_len"] = float(end)
            js.hw["stem_anchor_frac"] = float(min(acc / anchor, 1.0))
            js.hw["anchor_void_bridge"] = float(void)
            js.hw["stem_dev_deg"] = float(np.degrees(np.arccos(np.clip(d @ prior, -1, 1))))
            msg = (f"  {js.name}: stem {js.hw['stem_dev_deg']:.0f} deg off -n, anchor "
                   f"{100*js.hw['stem_anchor_frac']:.0f}%, void bridged {void:.2f}")
            if js.hw["stem_anchor_frac"] < 0.6:
                self.log("  WARNING weak anchor —" + msg)
            elif void > 0 or js.hw["stem_dev_deg"] > 1:
                self.log(msg)

    def ensure_links_at_cut_level(self, specs, max_iter=2):
        """Re-check cup connectivity on the final regions (field < -gap/2):
        bridges thinner than the clearance gap vanish when parts are cut."""
        for it in range(max_iter):
            carved = False
            for js in specs:
                P = self.part_names.index(js.parent) + 1
                C = self.part_names.index(js.child) + 1
                mask = self.occ & (self.fields[js.parent] < -self.cfg.gap / 2)
                carved |= bool(self._ensure_parent_link(js, P, C, mask=mask))
            if not carved:
                break
            self.cleanup()
            self.region_fields(specs)
        self.route_stems(specs)
        self._fix_field_islands(specs)

    def cleanup(self):
        """Every part must be one connected piece: re-assign orphan islands to
        the neighbouring part they touch most."""
        lab = self.labels
        n = len(self.part_names)
        for it in range(6):
            moved = 0
            for i in range(1, n + 1):
                cc, k = ndi.label(lab == i)
                if k <= 1:
                    continue
                # keep component holding most marker voxels (or largest)
                mk = np.bincount(cc[self.markers == i], minlength=k + 1)[1:]
                sz = np.bincount(cc.ravel(), minlength=k + 1)[1:]
                keep = np.argmax(mk * 1e9 + sz) + 1
                for comp in range(1, k + 1):
                    if comp == keep:
                        continue
                    m = cc == comp
                    ring = ndi.binary_dilation(m) & ~m & (lab > 0) & (lab != i)
                    if not ring.any():
                        continue  # isolated shell; leave it, reported later
                    lab[m] = np.bincount(lab[ring]).argmax()
                    moved += 1
            if moved == 0:
                break
        self.labels = lab

    # -----------------------------------------------------------------------
    def region_fields(self, specs, fix_islands=False):
        """Signed field per part (negative inside), extended into air."""
        p = self.grid.pitch
        # extend labels into air by nearest occupied voxel
        _, ind = ndi.distance_transform_edt(self.labels == 0, return_indices=True)
        ext = self.labels[tuple(ind)]
        self.ext = ext
        names = self.part_names
        fields = {}
        # Memory / time: each part's distance transforms run on a crop around
        # its material and its joint zones (+ margin); outside the crop the
        # field is a constant FAR > 0.  All consumers only test the sign or
        # compare fields near material, so this is exact where it matters.
        # float32: values are mm-scale signed distances.
        k = 6 + int(np.ceil(self.cfg.gap / p))
        FAR = np.float32((k + 1) * p)
        shape = np.array(self.grid.shape)
        for i, name in enumerate(names, start=1):
            nz = np.argwhere(self.labels == i)
            f_full = np.full(self.grid.shape, FAR, np.float32)
            if len(nz) == 0:
                fields[name] = f_full
                continue
            lo, hi = nz.min(0), nz.max(0) + 1
            for js in specs:
                if name in (js.parent, js.child):
                    r = js.zone_r * (2.5 if js.kind == "hinge" else 1.5)
                    lo = np.minimum(lo, self.grid.to_index(js.c - r))
                    hi = np.maximum(hi, self.grid.to_index(js.c + r) + 1)
            lo = np.maximum(lo - k, 0)
            hi = np.minimum(hi + k, shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            m = ext[sl] == i
            d_out = ndi.distance_transform_edt(~m).astype(np.float32)
            d_in = ndi.distance_transform_edt(m).astype(np.float32)
            f = np.where(m, -(d_in - 0.5), d_out - 0.5) * np.float32(p)
            del d_out, d_in
            f_full[sl] = np.minimum(ndi.gaussian_filter(f, 0.7), FAR)
            fields[name] = f_full
        # analytic override inside joint zones
        for js in specs:
            P, C = names.index(js.parent) + 1, names.index(js.child) + 1
            r = js.zone_r
            lo = np.maximum(self.grid.to_index(js.c - r) - 1, 0)
            hi = np.minimum(self.grid.to_index(js.c + r) + 2, self.grid.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            sub_ext = ext[sl]
            ii = np.indices(sub_ext.shape).reshape(3, -1).T + lo
            Xs = self.grid.centers(ii)
            dist = np.linalg.norm(Xs - js.c, axis=1).reshape(sub_ext.shape)
            wgt = np.clip((r - dist) / (0.25 * r), 0, 1)
            wgt = wgt * wgt * (3 - 2 * wgt)
            ph = js.phi(Xs).reshape(sub_ext.shape)
            fc, fp = fields[js.child][sl], fields[js.parent][sl]
            # CSG: the joint only splits the union of parent+child; other
            # parts' boundaries inside the zone are untouched
            fu = np.minimum(fc, fp)
            fields[js.child][sl] = wgt * np.maximum(fu, ph) + (1 - wgt) * fc
            fields[js.parent][sl] = wgt * np.maximum(fu, -ph) + (1 - wgt) * fp
        if any(self.relief_deg(js) for js in specs):
            self._apply_relief(specs, fields, ext)
        self.fields = fields
        if fix_islands:
            self._fix_field_islands(specs)
        return self.fields

    def relief_deg(self, js):
        """Relief angle of a joint: per-joint (auto relief) or global, None = off."""
        if js.kind == "peg":
            return None
        if js.hw.get("relief_deg"):
            return float(js.hw["relief_deg"])
        return self.cfg.relief_angle_deg if self.cfg.relief else None

    def relief_field(self, js, X, angle_deg=None):
        """Positive inside the relief region of a joint (material removed from
        both parent and child), approx. signed distance.
        hinge: V-notch about the hinge axis  |h| < tan(a) (rho - R)
        ball : conical chamfer around the knob |h| < tan(a) (|d| - R)"""
        a = np.radians(angle_deg if angle_deg is not None else self.cfg.relief_angle_deg)
        d = X - js.c
        h = d @ js.n
        if js.kind == "hinge":
            s_ = d @ js.a
            rho = np.linalg.norm(d - s_[:, None] * js.a, axis=1)
        else:
            rho = np.linalg.norm(d, axis=1)
        R = js.Rk + self.cfg.gap
        return (np.tan(a) * (rho - R) - np.abs(h)) * np.cos(a)

    def _apply_relief(self, specs, fields, ext):
        """G.I. Joe-style relief: only the joint's parent and child are cut;
        third parts (weapons, capes) inside the zone are untouched."""
        names = self.part_names
        p = self.grid.pitch
        for js in specs:
            ang = self.relief_deg(js)
            if not ang:
                continue
            # skin thinning only with the global relief option; the automatic
            # egg-cup trim only chamfers the seam
            thin = self.cfg.relief_thin if self.cfg.relief else 0.0
            P, C = names.index(js.parent) + 1, names.index(js.child) + 1
            r = js.zone_r
            lo = np.maximum(self.grid.to_index(js.c - r) - 1, 0)
            hi = np.minimum(self.grid.to_index(js.c + r) + 2, self.grid.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            ii = np.indices(ext[sl].shape).reshape(3, -1).T + lo
            X = self.grid.centers(ii)
            shape = ext[sl].shape
            dist = np.linalg.norm(X - js.c, axis=1).reshape(shape)
            w = np.clip((r - dist) / (0.3 * r), 0, 1)
            w = w * w * (3 - 2 * w)
            mine = (ext[sl] == P) | (ext[sl] == C)
            q = self.relief_field(js, X, ang).reshape(shape)
            if thin > 0:
                # thin the outer skin near the joint - but only where the local
                # material is thick enough to keep min_wall afterwards (thin armour
                # plates must not be cut through, that would sever them)
                k = max(int(np.ceil((thin + self.cfg.min_wall) / p)), 1)
                local_thick = ndi.maximum_filter(self.edt[sl], size=2 * k + 1)
                ok_thin = local_thick >= thin + self.cfg.min_wall
                skin = (thin * w - self.edt[sl])
                q = np.maximum(q, np.where(self.occ[sl] & ok_thin, skin, -1e3))
            # taper: fully active inside, pushed far negative (no effect) at the edge
            q = q - (1 - w) * 10.0
            q = np.where(mine, q, -1e3)
            for nm in (js.parent, js.child):
                fields[nm][sl] = np.maximum(fields[nm][sl], q)
            self.log(f"  relief {js.name}: notch {ang:.0f} deg, thin {thin:.2f}")

    def _fix_field_islands(self, specs, max_iter=3):
        """After the analytic joint fields are blended in, a part's region can
        contain islands (material on the far side of a joint zone that kept its
        old label).  Re-assign each island to the neighbouring part it touches
        most and fill the clearance gap between them where that keeps >= gap
        to every third part."""
        g = self.cfg.gap
        names = self.part_names
        F = self.fields
        occ = self.occ
        # joint cups are never handed to another part (that would fuse the joint)
        protected = []
        for js in specs:
            sd = js.stem_dir if js.stem_dir is not None else -js.n
            for f in (1.0, 1.5):
                q = js.c + sd * (js.Rk + g + f * 2 * self.grid.pitch)
                i = np.clip(self.grid.to_index(q), 0, np.array(self.grid.shape) - 1)
                protected.append((names.index(js.parent), tuple(i), js.name))
        for it in range(max_iter):
            # running min / argmin instead of stacking every part's field
            # (n_parts x grid floats)
            fmin = F[names[0]].copy()
            own = np.zeros(fmin.shape, np.int16)
            for x in range(1, len(names)):
                better = F[names[x]] < fmin
                fmin[better] = F[names[x]][better]
                own[better] = x
                del better
            inside = occ & (fmin < -g / 2)
            del fmin
            moved = 0
            for i, n in enumerate(names):
                m = inside & (own == i)
                cc, k = ndi.label(m)
                if k <= 1:
                    continue
                mk = np.bincount(cc[self.markers == i + 1], minlength=k + 1)[1:]
                sz = np.bincount(cc.ravel(), minlength=k + 1)[1:]
                keep = np.argmax(mk * 1e9 + sz) + 1
                prot = {cc[v]: jn for pi, v, jn in protected if pi == i and cc[v] > 0}
                for comp in range(1, k + 1):
                    if comp == keep or sz[comp - 1] < 2:
                        continue
                    if comp in prot:
                        self.log(f"  WARNING cup of {prot[comp]} is isolated from {n}; left in place")
                        continue
                    I = cc == comp
                    ring = ndi.binary_dilation(I, iterations=2) & inside & ~I & (own != i)
                    if not ring.any():
                        continue
                    t = np.bincount(own[ring], minlength=len(names)).argmax()
                    tn = names[t]
                    near = ndi.binary_dilation(I, iterations=3) & occ
                    third = np.ones(I.shape, bool)
                    for x, xn in enumerate(names):
                        if x not in (i, t):
                            third &= F[xn] > g
                    fill = near & (F[tn] >= -g / 2) & third
                    region = I | fill
                    F[tn][region] = np.minimum(F[tn][region], -g)
                    F[n][region] = np.maximum(F[n][region], g)
                    moved += 1
            self.log(f"  field islands re-assigned: {moved}") if moved else None
            if moved == 0:
                break

    def region_mesh(self, name, level):
        """Closed mesh of {field < level} (trimesh)."""
        import trimesh
        from skimage.measure import marching_cubes

        f = self.fields[name]
        inside = f < level
        if not inside.any():
            return None
        nz = np.argwhere(inside)
        lo = np.maximum(nz.min(0) - 2, 0)
        hi = np.minimum(nz.max(0) + 3, self.grid.shape)
        sub = f[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy()
        sub = np.pad(sub, 1, constant_values=abs(level) + 10.0)
        v, faces, _, _ = marching_cubes(sub, level=level, spacing=(self.grid.pitch,) * 3)
        v = v + self.grid.lo + (lo - 1 + 0.5) * self.grid.pitch
        tm = trimesh.Trimesh(v, faces, process=True)
        if tm.volume < 0:
            tm.invert()
        return tm
