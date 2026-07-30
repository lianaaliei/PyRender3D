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
