"""Offscreen multi-view orthographic rendering (pyrender / EGL).

Cameras use the OpenGL convention (camera looks down its local -Z, +Y up).
`OrthoView` carries everything needed to project world points to pixels and
to back-project pixels to world rays, so 2D detections can be triangulated.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import trimesh


@dataclass
class OrthoView:
    pose: np.ndarray  # 4x4 cam->world
    mag: float        # half-extent of the view in world units
    size: int         # square image size in px

    @property
    def R(self):
        return self.pose[:3, :3]

    @property
    def t(self):
        return self.pose[:3, 3]

    @property
    def forward(self):
        return -self.R[:, 2]

    def project(self, P):
        pc = (np.asarray(P) - self.t) @ self.R
        u = (pc[..., 0] / self.mag + 1) * 0.5 * self.size
        v = (1 - pc[..., 1] / self.mag) * 0.5 * self.size
        return np.stack([u, v], -1)

    def ray(self, uv):
        """World-space ray (origin, direction) through pixel(s) uv."""
        uv = np.asarray(uv, float)
        x = (uv[..., 0] / self.size * 2 - 1) * self.mag
        y = (1 - uv[..., 1] / self.size * 2) * self.mag
        o = self.t + x[..., None] * self.R[:, 0] + y[..., None] * self.R[:, 1]
        d = np.broadcast_to(self.forward, o.shape)
        return o, d


def look_at(eye, target, up):
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(up + np.array([1e-3, 2e-3, 0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def sphere_views(center, radius, up, n_az=12, elevations=(-20, 0, 25, 50), rolls=(0,), size=512):
    """Views on a sphere around the model. `up` is the image-up direction at roll 0."""
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    # orthonormal frame with `up` as the polar axis
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(up, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    views = []
    dist = radius * 3
    for el in elevations:
        for k in range(n_az):
            az = 2 * np.pi * k / n_az
            elr = np.radians(el)
            d = np.cos(elr) * (np.cos(az) * e1 + np.sin(az) * e2) + np.sin(elr) * up
            eye = center + dist * d
            for roll in rolls:
                T = look_at(eye, center, up)
                if roll:
                    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
                    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                    T[:3, :3] = T[:3, :3] @ Rz
                views.append(OrthoView(T, radius * 1.08, size))
    return views


class Renderer:
    def __init__(self, mesh: trimesh.Trimesh, size=512, color=(0.75, 0.75, 0.75), bg=(150, 150, 150)):
        self.bg = np.array(bg, np.uint8)
        import pyrender

        self.pyrender = pyrender
        self.size = size
        self.scene = pyrender.Scene(ambient_light=[0.25, 0.25, 0.25], bg_color=[1, 1, 1, 1])
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*color, 1], metallicFactor=0.0, roughnessFactor=0.8)
        self.mesh_node = self.scene.add(pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=False))
        self.r = pyrender.OffscreenRenderer(size, size)

    def set_meshes(self, meshes, colors=None):
        """Replace scene content with several meshes (for part previews)."""
        pr = self.pyrender
        for n in list(self.scene.mesh_nodes):
            self.scene.remove_node(n)
        for i, m in enumerate(meshes):
            c = colors[i] if colors is not None else (0.75, 0.75, 0.75)
            mat = pr.MetallicRoughnessMaterial(baseColorFactor=[*c[:3], 1], metallicFactor=0.0, roughnessFactor=0.8)
            self.scene.add(pr.Mesh.from_trimesh(m, material=mat, smooth=False))

    def render(self, view: OrthoView, depth=False):
        pr = self.pyrender
        cam = pr.OrthographicCamera(view.mag, view.mag, znear=0.01, zfar=1e5)
        cn = self.scene.add(cam, pose=view.pose)
        # key light from camera + fill from above-left so armour detail reads
        ln = self.scene.add(pr.DirectionalLight(intensity=3.0), pose=view.pose)
        col, dep = self.r.render(self.scene)
        self.scene.remove_node(cn)
        self.scene.remove_node(ln)
        col = col.copy()
        col[dep == 0] = self.bg  # neutral studio background (detectors dislike pure black)
        return (col, dep) if depth else col

    def close(self):
        self.r.delete()
