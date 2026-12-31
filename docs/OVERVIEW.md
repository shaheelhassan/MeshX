# MeshX — Project Overview

MeshX is a local-first **Image-to-3D** web application powered by **TripoSR**, **FastAPI**, and **Next.js**.

![MeshX Workspace](01-editor-material.jpg)

## Architecture

```
MeshX/
├── image_to_3d.ckpt      # Local TripoSR checkpoint (ignored by git)
├── backend/
│   ├── main.py           # FastAPI server: hardware, jobs, drafts/models CRUD
│   ├── system_info.py    # CUDA/VRAM/CPU/RAM detection & auto-tuning
│   ├── tsr/
│   │   ├── system.py     # Offline TripoSR model wrapper & mesh extraction
│   │   ├── bake_texture.py # xatlas UV unwrapping & GPU texture baking
│   │   ├── isosurface.py # Gaussian-smoothed marching cubes (skimage)
│   │   ├── utils.py      # Background removal, centering, orientation
│   │   └── models/       # DINO ViT-B/16, Triplane1D, Transformer1D, NeRFMLP
│   └── outputs/          # Local drafts & generated GLB/OBJ files (ignored)
├── frontend/
│   ├── app/page.tsx      # Main workspace, Drafts, Archives, Settings
│   ├── components/
│   │   ├── ModelViewer.tsx # Three.js viewer + Blender-style XYZ gizmo + edits
│   │   ├── Select.tsx    # Custom smooth dropdown component
│   │   └── Icon.tsx      # Material Symbols wrapper
│   └── lib/api.ts        # Typed API client
├── docs/
│   ├── OVERVIEW.md
│   ├── 01-editor-material.jpg
│   ├── 02-editor-scene.jpg
│   ├── 02b-editor-view.jpg
│   ├── 03-archives.png
│   ├── 04-settings.png
│   ├── 05-privacy-policy.png
│   ├── 06-terms-conditions.png
│   └── 07-mit-license.png
└── start.bat             # One-click Windows launcher
```

## Generation Pipeline

1. **Image Preprocessing** — Optional background removal (`rembg`), foreground crop & neutral gray composite.
2. **Triplane Inference** — Runs `image_to_3d.ckpt` locally on CUDA (or CPU fallback) to produce 3 orthogonal feature planes.
3. **Density Grid Evaluation** — Evaluates the `R³` density grid slice-by-slice directly on the GPU in large batches.
4. **Surface Extraction & Cleanup** — Applies Gaussian volume smoothing, marching cubes (`skimage`), removes tiny floating fragments, repairs holes/winding, and applies Taubin smoothing.
5. **Color / Texture Baking** — Unwraps UVs with `xatlas` and bakes a `512 / 1024 / 2048` texture map on GPU (automatically falls back to smooth vertex colors on meshes over `35,000` faces to avoid CPU stalls).
6. **Export & Live Editing** — Exports `.glb` and `.obj` files. In the browser, adjust color, roughness, metalness, opacity, scale, rotation, shading, and backdrop in real time.

## Key API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/system` | Detect GPU/CUDA/CPU/RAM and model load state |
| `POST` | `/api/model/load` | Load checkpoint onto `auto`, `cuda:0`, or `cpu` |
| `POST` | `/api/model/unload` | Unload model and free VRAM/RAM |
| `POST` | `/api/generate` | Queue an Image-to-3D job inside a draft |
| `GET` | `/api/jobs/{id}` | Poll live generation progress and result |
| `GET / POST` | `/api/drafts` | List or create drafts |
| `PATCH / DELETE` | `/api/drafts/{id}` | Edit (name, description, pin, archive) or delete draft |
| `GET` | `/api/models` | List generated 3D models |
| `PATCH / DELETE` | `/api/models/{id}` | Rename, move between drafts, or delete model |
