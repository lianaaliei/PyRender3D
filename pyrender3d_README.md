# 🔺 PyRender3D

A real 3D rendering engine, built completely from scratch in Python.

**No OpenGL. No PyOpenGL. No Ursina. No Panda3D. No graphics library at all.**
Just `numpy` for matrix math and `PIL` to write the final pixels. Everything else — the entire graphics pipeline — is hand-written:

- **Mesh generation**: icosphere (recursive triangle subdivision on a unit sphere), torus (parametric), ground plane
- **Full camera pipeline**: model → view (look-at) → perspective projection → screen space, all as real 4×4 matrices
- **Triangle rasterization** with barycentric coordinates
- **A genuine per-pixel Z-buffer** — objects properly occlude each other and themselves
- **Backface culling**
- **Phong-style lighting** (ambient + diffuse + specular) computed from real face normals and a moving point light
- **Camera + object animation** rendered frame-by-frame into a GIF

## Run it

```bash
pip install numpy pillow

python pyrender3d.py --scene torus     --frames 90  --out torus_render
python pyrender3d.py --scene sphere    --frames 90  --out sphere_render
python pyrender3d.py --scene showcase  --frames 120 --out showcase
```

`--width` / `--height` control resolution (default 560×560).

## Why it's cool
This isn't calling a 3D library — it *is* the 3D library. The perspective divide, the look-at matrix, the barycentric point-in-triangle test, the Z-buffer occlusion, the specular highlight math — it's all plain linear algebra, about 250 lines of it, rendering real orbiting 3D geometry with correct lighting and depth.
