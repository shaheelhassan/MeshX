import os
import gc
import json
import time
import uuid
import logging
import threading
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from system_info import configure_torch_for_hardware, detect_system
from tsr.system import TSR
from tsr.utils import prepare_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("api")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CKPT_PATH = PROJECT_ROOT / "image_to_3d.ckpt"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
META_FILE = OUTPUTS_DIR / "metadata.json"
DRAFTS_FILE = OUTPUTS_DIR / "drafts.json"

app = FastAPI(title="Image to 3D Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


class ModelManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.model: Optional[TSR] = None
        self.device: Optional[str] = None
        self.loading: bool = False
        self.load_error: Optional[str] = None
        self.load_time_s: Optional[float] = None
        self.rembg_session = None

    def get_status(self) -> Dict[str, Any]:
        return {
            "checkpoint_path": str(CKPT_PATH),
            "checkpoint_exists": CKPT_PATH.exists(),
            "checkpoint_size_gb": round(CKPT_PATH.stat().st_size / (1024 ** 3), 2) if CKPT_PATH.exists() else 0,
            "loaded": self.model is not None,
            "loading": self.loading,
            "device": self.device,
            "load_time_s": self.load_time_s,
            "error": self.load_error,
        }

    def load(self, requested_device: str = "auto") -> Dict[str, Any]:
        with self.lock:
            sys_info = detect_system()
            target_device = (
                sys_info["recommended"]["device"]
                if requested_device == "auto"
                else requested_device
            )
            if target_device.startswith("cuda") and not torch.cuda.is_available():
                target_device = "cpu"

            if self.model is not None and self.device == target_device:
                return self.get_status()

            self.loading = True
            self.load_error = None
            t0 = time.time()
            try:
                if self.model is not None:
                    del self.model
                    self.model = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                configure_torch_for_hardware(target_device)

                try:
                    self.model = TSR.from_checkpoint(str(CKPT_PATH), device=target_device)
                    self.device = target_device
                except RuntimeError as e:
                    if target_device.startswith("cuda") and "out of memory" in str(e).lower():
                        logger.warning("CUDA OOM while loading model; falling back to CPU.")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        gc.collect()
                        self.model = TSR.from_checkpoint(str(CKPT_PATH), device="cpu")
                        self.device = "cpu"
                    else:
                        raise

                self.load_time_s = round(time.time() - t0, 2)
                return self.get_status()
            except Exception as e:
                self.load_error = str(e)
                logger.exception("Failed to load model")
                raise
            finally:
                self.loading = False

    def unload(self) -> Dict[str, Any]:
        with self.lock:
            if self.model is not None:
                del self.model
                self.model = None
            self.device = None
            self.load_time_s = None
            self.load_error = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return self.get_status()

    def get_rembg_session(self):
        if self.rembg_session is None:
            try:
                import rembg
                self.rembg_session = rembg.new_session("u2net")
            except Exception as e:
                logger.warning(f"rembg session init skipped: {e}")
                self.rembg_session = None
        return self.rembg_session


model_mgr = ModelManager()
jobs: Dict[str, Dict[str, Any]] = {}
jobs_lock = threading.Lock()


def load_metadata() -> List[Dict[str, Any]]:
    if not META_FILE.exists():
        return []
    try:
        return json.loads(META_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_metadata(items: List[Dict[str, Any]]) -> None:
    META_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def load_drafts() -> List[Dict[str, Any]]:
    if not DRAFTS_FILE.exists():
        return []
    try:
        return json.loads(DRAFTS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_drafts(drafts: List[Dict[str, Any]]) -> None:
    DRAFTS_FILE.write_text(json.dumps(drafts, indent=2), encoding="utf-8")


def ensure_default_draft() -> Dict[str, Any]:
    drafts = load_drafts()
    if drafts:
        return drafts[0]
    default = {
        "id": uuid.uuid4().hex[:10],
        "name": "Draft 1",
        "description": "",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_drafts([default])
    return default


def get_valid_models() -> List[Dict[str, Any]]:
    items = load_metadata()
    valid = [item for item in items if (OUTPUTS_DIR / item["id"] / "model.glb").exists()]
    if len(valid) != len(items):
        save_metadata(valid)
    return valid


def update_job(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)


def run_generation_job(
    job_id: str,
    image_bytes: bytes,
    filename: str,
    device: str,
    mc_resolution: int,
    chunk_size: int,
    threshold: float,
    remove_bg: bool,
    foreground_ratio: float,
    smooth_iterations: int,
    bake_texture: bool,
    texture_resolution: int,
    draft_id: Optional[str] = None,
):
    t0 = time.time()
    job_dir = OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        update_job(job_id, status="processing", progress=5, stage="Loading model")
        model_mgr.load(device)
        actual_device = model_mgr.device or "cpu"

        update_job(job_id, progress=18, stage="Preprocessing image", device=actual_device)
        raw_img = Image.open(BytesIO(image_bytes)).convert("RGBA")
        raw_img.save(job_dir / "input.png")

        rembg_session = model_mgr.get_rembg_session() if remove_bg else None
        processed_img = prepare_image(
            raw_img,
            do_remove_background=remove_bg,
            foreground_ratio=foreground_ratio,
            rembg_session=rembg_session,
        )
        processed_img.save(job_dir / "processed.png")

        update_job(job_id, progress=32, stage=f"Running inference ({actual_device})")
        try:
            scene_code = model_mgr.model.forward_scene_codes(processed_img, device=actual_device)
        except RuntimeError as e:
            if actual_device.startswith("cuda") and "out of memory" in str(e).lower():
                logger.warning("CUDA OOM during inference; switching to CPU.")
                update_job(job_id, stage="CUDA OOM — retrying on CPU", device="cpu")
                model_mgr.load("cpu")
                actual_device = "cpu"
                scene_code = model_mgr.model.forward_scene_codes(processed_img, device="cpu")
            else:
                raise

        def on_progress(pct: int, msg: str):
            update_job(job_id, progress=pct, stage=msg)

        texture_img = None
        try:
            mesh, texture_img = model_mgr.model.extract_mesh(
                scene_code,
                has_vertex_color=True,
                resolution=mc_resolution,
                threshold=threshold,
                chunk_size=chunk_size,
                smooth_iterations=smooth_iterations,
                bake_texture=bake_texture,
                texture_resolution=texture_resolution,
                progress_cb=on_progress,
            )
        except RuntimeError as e:
            if actual_device.startswith("cuda") and "out of memory" in str(e).lower():
                logger.warning("CUDA OOM during mesh extraction; retrying extraction on CPU.")
                torch.cuda.empty_cache()
                scene_code_cpu = scene_code.detach().cpu()
                model_mgr.model.decoder.to("cpu")
                mesh, texture_img = model_mgr.model.extract_mesh(
                    scene_code_cpu,
                    has_vertex_color=True,
                    resolution=mc_resolution,
                    threshold=threshold,
                    chunk_size=max(4096, chunk_size),
                    smooth_iterations=smooth_iterations,
                    bake_texture=bake_texture,
                    texture_resolution=texture_resolution,
                    progress_cb=on_progress,
                )
                model_mgr.model.decoder.to(actual_device)
            else:
                raise

        del scene_code
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        update_job(job_id, progress=97, stage="Exporting GLB and OBJ")
        glb_path = job_dir / "model.glb"
        obj_path = job_dir / "model.obj"
        mesh.export(str(glb_path))
        mesh.export(str(obj_path))

        texture_url = None
        if texture_img is not None:
            tex_path = job_dir / "texture.png"
            texture_img.save(str(tex_path))
            texture_url = f"/outputs/{job_id}/texture.png"

        if not draft_id:
            draft_id = ensure_default_draft()["id"]
        else:
            drafts = load_drafts()
            match = next((d for d in drafts if d["id"] == draft_id), None)
            if match is None:
                draft_id = ensure_default_draft()["id"]
            else:
                stem = Path(filename).stem.strip()
                if stem:
                    match["name"] = stem
                match["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_drafts(drafts)

        duration_s = round(time.time() - t0, 2)
        record = {
            "id": job_id,
            "draft_id": draft_id,
            "name": Path(filename).stem or job_id[:8],
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s": duration_s,
            "device": actual_device,
            "resolution": mc_resolution,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "glb_url": f"/outputs/{job_id}/model.glb",
            "obj_url": f"/outputs/{job_id}/model.obj",
            "texture_url": texture_url,
            "input_url": f"/outputs/{job_id}/input.png",
            "processed_url": f"/outputs/{job_id}/processed.png",
            "glb_size_mb": round(glb_path.stat().st_size / (1024 ** 2), 2),
        }

        items = load_metadata()
        items.insert(0, record)
        save_metadata(items)

        update_job(
            job_id,
            status="completed",
            progress=100,
            stage="Done",
            result=record,
            duration_s=duration_s,
        )
    except Exception as e:
        logger.exception(f"Job {job_id} failed")
        update_job(job_id, status="failed", stage="Failed", error=str(e))


class LoadModelRequest(BaseModel):
    device: str = "auto"


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/system")
def get_system():
    return {
        "system": detect_system(),
        "model": model_mgr.get_status(),
    }


@app.post("/api/model/load")
def load_model(req: LoadModelRequest):
    try:
        status = model_mgr.load(req.device)
        return {"model": status}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/model/unload")
def unload_model():
    status = model_mgr.unload()
    return {"model": status}


@app.post("/api/generate")
async def generate(
    image: UploadFile = File(...),
    device: str = Form("auto"),
    mc_resolution: int = Form(192),
    chunk_size: int = Form(16384),
    threshold: float = Form(25.0),
    remove_bg: bool = Form(True),
    foreground_ratio: float = Form(0.85),
    smooth_iterations: int = Form(8),
    bake_texture: bool = Form(True),
    texture_resolution: int = Form(1024),
    draft_id: Optional[str] = Form(None),
):
    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    mc_resolution = max(64, min(320, int(mc_resolution)))
    chunk_size = max(1024, min(65536, int(chunk_size)))
    foreground_ratio = max(0.5, min(0.98, float(foreground_ratio)))
    smooth_iterations = max(0, min(25, int(smooth_iterations)))
    texture_resolution = max(256, min(2048, int(texture_resolution)))

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "progress": 0,
            "stage": "Queued",
            "device": device,
            "error": None,
            "result": None,
            "duration_s": None,
        }

    thread = threading.Thread(
        target=run_generation_job,
        args=(
            job_id,
            content,
            image.filename or "image.png",
            device,
            mc_resolution,
            chunk_size,
            threshold,
            remove_bg,
            foreground_ratio,
            smooth_iterations,
            bake_texture,
            texture_resolution,
            draft_id,
        ),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job


class DraftCreateRequest(BaseModel):
    name: str
    description: str = ""


class DraftUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    pinned: Optional[bool] = None
    archived: Optional[bool] = None
    edits: Optional[Dict[str, Any]] = None


class ModelUpdateRequest(BaseModel):
    name: Optional[str] = None
    draft_id: Optional[str] = None


@app.get("/api/drafts")
def list_drafts():
    drafts = load_drafts()
    models = get_valid_models()

    # Auto-assign any legacy models without draft_id to default draft
    unassigned = [m for m in models if not m.get("draft_id")]
    if unassigned:
        default = ensure_default_draft()
        drafts = load_drafts()
        for m in unassigned:
            m["draft_id"] = default["id"]
        save_metadata(models)

    enriched = []
    for d in drafts:
        d_models = [m for m in models if m.get("draft_id") == d["id"]]
        enriched.append({
            **d,
            "description": d.get("description", ""),
            "pinned": bool(d.get("pinned", False)),
            "archived": bool(d.get("archived", False)),
            "edits": d.get("edits", None),
            "model_count": len(d_models),
            "models": d_models,
            "thumbnail_url": d_models[0]["processed_url"] if d_models else None,
        })
    # Sort pinned drafts first while preserving order
    enriched.sort(key=lambda item: (not item["pinned"],))
    return {"drafts": enriched}


@app.post("/api/drafts")
def create_draft(req: DraftCreateRequest):
    name = req.name.strip() or f"Draft {len(load_drafts()) + 1}"
    description = (req.description or "").strip()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    draft = {
        "id": uuid.uuid4().hex[:10],
        "name": name,
        "description": description,
        "pinned": False,
        "archived": False,
        "created_at": now,
        "updated_at": now,
    }
    drafts = load_drafts()
    drafts.insert(0, draft)
    save_drafts(drafts)
    return {"draft": {**draft, "model_count": 0, "models": [], "thumbnail_url": None}}


@app.patch("/api/drafts/{draft_id}")
def update_draft(draft_id: str, req: DraftUpdateRequest):
    drafts = load_drafts()
    target = next((d for d in drafts if d["id"] == draft_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Draft not found")
    if req.name is not None:
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Draft name cannot be empty")
        target["name"] = name
    if req.description is not None:
        target["description"] = req.description.strip()
    if req.pinned is not None:
        target["pinned"] = bool(req.pinned)
    if req.archived is not None:
        target["archived"] = bool(req.archived)
    if req.edits is not None:
        target["edits"] = req.edits
    target["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_drafts(drafts)
    return {"draft": target}


@app.delete("/api/drafts/{draft_id}")
def delete_draft(draft_id: str):
    import shutil
    drafts = load_drafts()
    remaining_drafts = [d for d in drafts if d["id"] != draft_id]
    if len(remaining_drafts) == len(drafts):
        raise HTTPException(status_code=404, detail="Draft not found")
    save_drafts(remaining_drafts)

    # Delete all models belonging to this draft
    models = load_metadata()
    kept_models = []
    for m in models:
        if m.get("draft_id") == draft_id:
            job_dir = OUTPUTS_DIR / m["id"]
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
        else:
            kept_models.append(m)
    save_metadata(kept_models)
    return {"deleted": draft_id}


@app.get("/api/models")
def list_models(draft_id: Optional[str] = None):
    valid = get_valid_models()
    if draft_id:
        valid = [m for m in valid if m.get("draft_id") == draft_id]
    return {"models": valid}


@app.patch("/api/models/{model_id}")
def update_model(model_id: str, req: ModelUpdateRequest):
    items = load_metadata()
    target = next((m for m in items if m["id"] == model_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Model not found")
    if req.name is not None:
        clean = req.name.strip()
        if clean:
            target["name"] = clean
    if req.draft_id is not None:
        drafts = load_drafts()
        if not any(d["id"] == req.draft_id for d in drafts):
            raise HTTPException(status_code=404, detail="Target draft not found")
        target["draft_id"] = req.draft_id
    save_metadata(items)
    return {"model": target}


@app.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    import shutil
    job_dir = OUTPUTS_DIR / model_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    items = [item for item in load_metadata() if item["id"] != model_id]
    save_metadata(items)
    return {"deleted": model_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
