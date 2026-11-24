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

    def phi(self, X):
        d = X - self.c
        h = d @ self.n
        if self.kind == "hinge":
            s = d @ self.a
            rho = np.linalg.norm(d - s[..., None] * self.a, axis=-1)
            phiA = np.minimum(-h, rho - self.Rk)
            phiB = np.maximum(-h, self.Rk - rho)
            band = np.abs(s) - self.w
            return np.minimum(np.maximum(band, phiA), np.maximum(-band, phiB))
        if self.kind == "peg":  # twist only: plain cut plane
            return -h
        rho = np.linalg.norm(d, axis=-1)
        return np.minimum(-h, rho - self.Rk)

    def to_dict(self):
        return dict(name=self.name, kind=self.kind, parent=self.parent, child=self.child,
                    center=self.c.tolist(), normal=self.n.tolist(),
                    axis=None if self.a is None else self.a.tolist(),
                    r_in=self.r_in, knob_radius=self.Rk, tongue_half_width=self.w,
                    zone_radius=self.zone_r, hardware=self.hw)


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
    def watershed(self, part_of):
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
    def region_fields(self, specs):
        """Signed field per part (negative inside), extended into air."""
        p = self.grid.pitch
        # extend labels into air by nearest occupied voxel
        _, ind = ndi.distance_transform_edt(self.labels == 0, return_indices=True)
        ext = self.labels[tuple(ind)]
        self.ext = ext
        names = self.part_names
        fields = {}
        X = None
        for i, name in enumerate(names, start=1):
            m = ext == i
            d_out = ndi.distance_transform_edt(~m)
            d_in = ndi.distance_transform_edt(m)
            f = np.where(m, -(d_in - 0.5), d_out - 0.5) * p
            f = ndi.gaussian_filter(f, 0.7)
            fields[name] = f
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
        self.fields = fields
        return fields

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
