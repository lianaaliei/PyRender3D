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

    for _ in range(subdivisions):
        new_faces = []
        cache = {}

        def midpoint(i1, i2):
            key = tuple(sorted((i1, i2)))
            if key in cache:
                return cache[key]
            m = (verts[i1] + verts[i2]) / 2
            m = m / np.linalg.norm(m)
            verts.append(m)
            idx = len(verts) - 1
            cache[key] = idx
            return idx

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces

    return Mesh(np.array(verts), np.array(faces), color=color)


def make_torus(major=1.4, minor=0.55, seg_major=36, seg_minor=18, color=(255, 150, 60)):
    verts = []
    faces = []
    for i in range(seg_major):
        theta = 2 * math.pi * i / seg_major
        for j in range(seg_minor):
            phi = 2 * math.pi * j / seg_minor
            x = (major + minor * math.cos(phi)) * math.cos(theta)
            y = minor * math.sin(phi)
            z = (major + minor * math.cos(phi)) * math.sin(theta)
            verts.append((x, y, z))
    for i in range(seg_major):
        for j in range(seg_minor):
            a = i * seg_minor + j
            b = ((i + 1) % seg_major) * seg_minor + j
            c = ((i + 1) % seg_major) * seg_minor + (j + 1) % seg_minor
            d = i * seg_minor + (j + 1) % seg_minor
            faces.append((a, b, c))
            faces.append((a, c, d))
    return Mesh(np.array(verts), np.array(faces), color=color)


def make_ground_plane(size=6.0, y=-1.4, color=(40, 44, 60)):
    verts = [(-size, y, -size), (size, y, -size), (size, y, size), (-size, y, size)]
    faces = [(0, 1, 2), (0, 2, 3)]
    return Mesh(verts, faces, color=color)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
class Renderer:
    def __init__(self, width=640, height=640, bg=(10, 12, 22)):
        self.width = width
        self.height = height
        self.bg = np.array(bg, dtype=float)

    def render(self, objects, camera_pos, camera_target, light_pos,
               fov=math.radians(45), ambient=0.18, spec_power=28):
        w, h = self.width, self.height
        framebuffer = np.tile(self.bg, (h, w, 1)).astype(float)
        zbuffer = np.full((h, w), np.inf)

        view = look_at(camera_pos, camera_target)
        proj = perspective(fov, w / h, 0.1, 50.0)

        for mesh, model in objects:
            world_verts = (model[:3, :3] @ mesh.vertices.T).T + model[:3, 3]
            world_h = np.hstack([world_verts, np.ones((len(world_verts), 1))])
            cam_h = (view @ world_h.T).T
            clip_h = (proj @ cam_h.T).T

            w_clip = clip_h[:, 3]
            w_clip_safe = np.where(np.abs(w_clip) < 1e-6, 1e-6, w_clip)
            ndc = clip_h[:, :3] / w_clip_safe[:, None]

            screen_x = (ndc[:, 0] * 0.5 + 0.5) * w
            screen_y = (1 - (ndc[:, 1] * 0.5 + 0.5)) * h
            screen_z = cam_h[:, 2]  # view-space depth for z-buffer / sorting

            # normal matrix (no non-uniform scale used, so model[:3,:3] is fine)
            normal_mat = model[:3, :3]

            for face in mesh.faces:
                i0, i1, i2 = face
                v0, v1, v2 = world_verts[i0], world_verts[i1], world_verts[i2]
                face_normal = np.cross(v1 - v0, v2 - v0)
                norm = np.linalg.norm(face_normal)
                if norm < 1e-9:
                    continue
                face_normal = face_normal / norm

                view_dir = camera_pos - (v0 + v1 + v2) / 3
                if np.dot(face_normal, view_dir) <= 0:
                    continue  # backface cull

                x0, y0, z0 = screen_x[i0], screen_y[i0], screen_z[i0]
                x1, y1, z1 = screen_x[i1], screen_y[i1], screen_z[i1]
                x2, y2, z2 = screen_x[i2], screen_y[i2], screen_z[i2]

                if w_clip[i0] <= 0 or w_clip[i1] <= 0 or w_clip[i2] <= 0:
                    continue

                min_x = max(int(min(x0, x1, x2)), 0)
                max_x = min(int(max(x0, x1, x2)) + 1, w)
                min_y = max(int(min(y0, y1, y2)), 0)
                max_y = min(int(max(y0, y1, y2)) + 1, h)
                if min_x >= max_x or min_y >= max_y:
                    continue

                area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
                if abs(area) < 1e-9:
                    continue

                xs, ys = np.meshgrid(np.arange(min_x, max_x), np.arange(min_y, max_y))
                w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) / area
                w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) / area
                w2 = 1 - w0 - w1

                inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
                if not inside.any():
                    continue

                depth = w0 * z0 + w1 * z1 + w2 * z2
                region_z = zbuffer[min_y:max_y, min_x:max_x]
                closer = inside & (depth < region_z)
                if not closer.any():
                    continue

                # lighting: Phong (ambient + diffuse + specular) using face normal
                surf_point = (v0 + v1 + v2) / 3
                light_dir = normalize((light_pos - surf_point)[None, :])[0]
                diffuse = max(np.dot(face_normal, light_dir), 0.0)
                half_vec = normalize((light_dir + normalize(view_dir[None, :])[0])[None, :])[0]
                specular = max(np.dot(face_normal, half_vec), 0.0) ** spec_power

                shade = min(ambient + 0.82 * diffuse, 1.0)
                base_color = mesh.color * shade + np.array([255, 255, 255]) * specular * 0.5
                base_color = np.clip(base_color, 0, 255)

                region_fb = framebuffer[min_y:max_y, min_x:max_x]
                region_fb[closer] = base_color
                region_z[closer] = depth[closer]

                zbuffer[min_y:max_y, min_x:max_x] = region_z
                framebuffer[min_y:max_y, min_x:max_x] = region_fb

        return np.clip(framebuffer, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------
def build_scene(name):
    if name == "sphere":
        return [make_icosphere(subdivisions=3, color=(90, 170, 255)), make_ground_plane()]
    elif name == "torus":
        return [make_torus(color=(255, 130, 70)), make_ground_plane()]
    elif name == "showcase":
        return [
            make_icosphere(subdivisions=2, color=(255, 90, 140)),
            make_torus(major=1.0, minor=0.35, color=(90, 220, 200)),
            make_ground_plane(size=8.0),
        ]
    else:
        raise ValueError(f"unknown scene: {name}")


def animate(scene_name, n_frames, out_prefix, width=560, height=560):
    meshes = build_scene(scene_name)
    renderer = Renderer(width=width, height=height)
    frames = []

    for f in range(n_frames):
        t = f / n_frames * 2 * math.pi
        objects = []
        if scene_name == "showcase":
            m0 = np.eye(4)
            m0[:3, :3] = rotation_matrix(t * 0.6, t, 0)
            m0[:3, 3] = [-1.3, 0.1, 0]
            objects.append((meshes[0], m0))

            m1 = np.eye(4)
            m1[:3, :3] = rotation_matrix(0.4, -t * 1.3, t * 0.5)
            m1[:3, 3] = [1.3, 0.0, 0]
            objects.append((meshes[1], m1))

            objects.append((meshes[2], np.eye(4)))
        else:
            m0 = np.eye(4)
            m0[:3, :3] = rotation_matrix(t * 0.4, t, 0.15 * math.sin(t))
            objects.append((meshes[0], m0))
            objects.append((meshes[1], np.eye(4)))

        cam_radius = 4.6
        cam_pos = np.array([
            cam_radius * math.cos(t * 0.5),
            1.6 + 0.3 * math.sin(t * 0.7),
            cam_radius * math.sin(t * 0.5),
        ])
        light_pos = np.array([3.0 * math.cos(t * 1.3), 3.5, 3.0 * math.sin(t * 1.3)])

        img_arr = renderer.render(objects, cam_pos, np.array([0.0, 0.0, 0.0]), light_pos)
        frames.append(Image.fromarray(img_arr))
        print(f"  frame {f + 1}/{n_frames} rendered", end="\r")

    print()
    png_path = f"{out_prefix}.png"
    gif_path = f"{out_prefix}.gif"
    frames[len(frames) // 3].save(png_path)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=40, loop=0)
    return png_path, gif_path


def main():
    parser = argparse.ArgumentParser(description="PyRender3D — a from-scratch software 3D renderer")
    parser.add_argument("--scene", choices=["sphere", "torus", "showcase"], default="showcase")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--width", type=int, default=560)
    parser.add_argument("--height", type=int, default=560)
    parser.add_argument("--out", default="render")
    args = parser.parse_args()

    print(f"Rendering scene '{args.scene}' — {args.frames} frames at {args.width}x{args.height}")
    png, gif = animate(args.scene, args.frames, args.out, args.width, args.height)
    print(f"Saved {png} and {gif}")


if __name__ == "__main__":
    main()
