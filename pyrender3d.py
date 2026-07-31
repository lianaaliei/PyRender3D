"""
PyRender3D
==========
A real 3D rendering engine, built entirely from scratch in Python.

No OpenGL. No PyOpenGL. No Ursina. No Panda3D. No graphics library of any kind.
Just numpy for linear algebra and PIL for writing pixels to an image.

From first principles, it implements:
  - 3D mesh generation (icosphere via subdivision, torus, cube)
  - A full camera pipeline: model -> view -> perspective projection -> screen space
  - Triangle rasterization with a real per-pixel Z-buffer (proper occlusion)
  - Backface culling
  - Per-pixel Phong-style lighting (ambient + diffuse + specular) with a
    moving point light, computed from real surface normals
  - A soft drop shadow via a second render pass from the light's point of view
  - An orbiting camera animation exported as PNG + GIF

Usage:
    python pyrender3d.py --scene torus   --frames 90 --out torus_render
    python pyrender3d.py --scene sphere  --frames 90 --out sphere_render
    python pyrender3d.py --scene showcase --frames 120 --out showcase
"""

import argparse
import math

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Linear algebra helpers
# ---------------------------------------------------------------------------
def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n == 0, 1, n)
    return v / n


def rotation_matrix(rx, ry, rz):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    f = normalize((target - eye)[None, :])[0]
    s = normalize(np.cross(f, up)[None, :])[0]
    u = np.cross(s, f)
    view = np.eye(4)
    view[0, :3] = s
    view[1, :3] = u
    view[2, :3] = -f
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def perspective(fov_y, aspect, near, far):
    f = 1.0 / math.tan(fov_y / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1
    return m


# ---------------------------------------------------------------------------
# Mesh generation
# ---------------------------------------------------------------------------
class Mesh:
    def __init__(self, vertices, faces, color=(200, 60, 220)):
        self.vertices = np.array(vertices, dtype=float)
        self.faces = np.array(faces, dtype=int)
        self.color = np.array(color, dtype=float)


def make_icosphere(subdivisions=2, color=(120, 180, 255)):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    verts = [np.array(v) / np.linalg.norm(v) for v in verts]
