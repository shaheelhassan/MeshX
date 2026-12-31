# MeshX

Local Image-to-3D web studio built with **Python (FastAPI + PyTorch)** and **Next.js (Three.js)**.

Developed by **Shaheel Hassan** — [github.com/shaheelhassan](https://github.com/shaheelhassan)

![MeshX Workspace](docs/01-editor-material.jpg)

[Project Overview](docs/OVERVIEW.md) · [Screenshots](#screenshots) · [MIT License](LICENSE)

---

## AI Model Used

MeshX uses **[TripoSR](https://huggingface.co/stabilityai/TripoSR)** (`stabilityai/TripoSR`):

- **Architecture:** DINO ViT-B/16 image encoder + 16-layer Transformer triplane backbone + NeRF MLP decoder (`~418.7M` parameters)
- **Format:** PyTorch checkpoint (`~1.56 GB`)
- **Offline:** Loads 100% locally — no Hugging Face model download is required at runtime

### How to Load the Model

1. Download `model.ckpt` from **[stabilityai/TripoSR](https://huggingface.co/stabilityai/TripoSR/tree/main)**.
2. Rename it to **`image_to_3d.ckpt`** and place it in the project root:
   ```
   MeshX/
   ├── image_to_3d.ckpt   <-- place checkpoint here
   ├── backend/
   ├── frontend/
   └── start.bat
   ```
3. Start the backend and frontend.
4. Open **Settings** (bottom-right gear icon) to inspect your detected hardware and click **Load CUDA** or **Load CPU** — or simply click **Generate 3D** to auto-load onto the recommended device.
   - If CUDA runs out of memory, the backend automatically falls back to CPU.

---

## System Requirements

| Component | Minimum | Recommended |
| --- | --- | --- |
| **OS** | Windows 10/11 (64-bit), Linux, or macOS | Windows 11 (64-bit) or Linux |
| **GPU** | None (CPU fallback) or NVIDIA GPU with 4 GB VRAM | NVIDIA RTX GPU with 6–12 GB+ VRAM (CUDA 11.8+) |
| **CPU** | 4-core x64 processor | 6+ core modern processor |
| **RAM** | 8 GB | 16 GB+ |
| **Storage** | 5 GB free | 10 GB+ free (SSD) |
| **Python** | 3.10 – 3.12 | 3.12 |
| **Node.js** | 18+ | 20+ / 24+ |

> **4 GB VRAM / 8 GB RAM tip (e.g., GTX 1050):** Keep **Resolution** at `128–192` and **Chunk Size** at `16384`. Dense meshes over `35,000` faces automatically skip CPU `xatlas` UV unwrapping and use smooth vertex colors so the server stays responsive.

---

## Setup & Run

### Option 1: One-click (Windows)
Run `start.bat`.

### Option 2: Manual

**Backend** (`http://localhost:8000`):
```bash
cd backend
pip install -r requirements.txt
python main.py
```

**Frontend** (`http://localhost:3000`):
```bash
cd frontend
npm install
npm run dev
```

*(Next.js proxies `/api/*` and `/outputs/*` to `http://127.0.0.1:8000` automatically.)*

---

## How to Use

1. Open **http://localhost:3000**.
2. Click **Create new** in the sidebar to create a draft.
3. Upload a clear reference image (`PNG`, `JPG`, `WEBP`). Default-named drafts automatically rename to the uploaded filename.
4. Adjust settings as needed:
   - **Device:** `Auto`, `CUDA`, or `CPU`
   - **Resolution:** Marching-cubes grid (`64–256`)
   - **Chunk Size:** GPU/CPU evaluation batch size (`4096–65536`)
   - **Smooth:** Taubin smoothing iterations (`0–20`)
   - **Threshold:** Isosurface density cutoff (`5–50`)
   - **Foreground:** Crop margin around subject (`0.50–0.95`)
   - **UV texture bake:** Bake a `512 / 1024 / 2048` texture map (falls back to vertex colors on very dense meshes)
   - **Remove background:** Automatic foreground cutout via `rembg`
5. Click **Generate 3D**.
6. Inspect the mesh in the 3D viewport:
   - **Drag** to orbit, **scroll** to zoom, or use the top-right **XYZ axis gizmo** to rotate / click an axis to snap.
   - Toggle **Spin**, **Wire**, **Grid**, or **Reset view** from the bottom bar.
   - Download **GLB** or **OBJ** directly from the viewer bar or the **Drafts / Generations** cards.
7. Manage drafts via the sidebar **`•••`** menu (**Pin**, **Rename / Description**, **Duplicate**, **Archive**, **Delete**).

---

## Screenshots

### 3D Editor (Material, Scene & View)
| Material & Shading | Scene & Lighting | View, Camera & Export |
| --- | --- | --- |
| ![Editor Material](docs/01-editor-material.jpg) | ![Editor Scene](docs/02-editor-scene.jpg) | ![Editor View](docs/02b-editor-view.jpg) |

### Archives & Settings
| Archives | Settings |
| --- | --- |
| ![Archives](docs/03-archives.png) | ![Settings](docs/04-settings.png) |

### Legal & License
| Privacy Policy | Terms & Conditions | MIT License |
| --- | --- | --- |
| ![Privacy Policy](docs/05-privacy-policy.png) | ![Terms & Conditions](docs/06-terms-conditions.png) | ![MIT License](docs/07-mit-license.png) |

---

## License

Licensed under the [MIT License](LICENSE) — Copyright (c) 2026 Shaheel Hassan.
