export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

export interface GpuInfo {
  index: number;
  name: string;
  compute_capability: string;
  vram_total_gb: number;
  vram_free_gb: number;
  vram_used_gb: number;
  multi_processor_count: number;
}

export interface SystemInfo {
  os: string;
  python: string;
  torch: string;
  cuda_available: boolean;
  cuda_version: string | null;
  cudnn_version: string | null;
  gpus: GpuInfo[];
  cpu: {
    name: string;
    cores_physical: number;
    cores_logical: number;
    usage_percent: number;
    freq_mhz: number | null;
  };
  ram: {
    total_gb: number;
    available_gb: number;
    used_gb: number;
    usage_percent: number;
  };
  recommended: {
    device: string;
    mc_resolution: number;
    chunk_size: number;
  };
}

export interface ModelStatus {
  checkpoint_path: string;
  checkpoint_exists: boolean;
  checkpoint_size_gb: number;
  loaded: boolean;
  loading: boolean;
  device: string | null;
  load_time_s: number | null;
  error: string | null;
}

export interface GeneratedModel {
  id: string;
  draft_id?: string;
  name: string;
  created_at: string;
  duration_s: number;
  device: string;
  resolution: number;
  vertices: number;
  faces: number;
  glb_url: string;
  obj_url: string;
  texture_url?: string | null;
  input_url: string;
  processed_url: string;
  glb_size_mb: number;
}

export interface Draft {
  id: string;
  name: string;
  description?: string;
  pinned?: boolean;
  archived?: boolean;
  edits?: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
  model_count: number;
  models: GeneratedModel[];
  thumbnail_url: string | null;
}

export interface JobStatus {
  id: string;
  status: "queued" | "processing" | "completed" | "failed";
  progress: number;
  stage: string;
  device: string;
  error: string | null;
  result: GeneratedModel | null;
  duration_s: number | null;
}

export async function fetchSystem(): Promise<{
  system: SystemInfo;
  model: ModelStatus;
}> {
  const res = await fetch(`${API_BASE}/api/system`, { cache: "no-store" });
  if (!res.ok) throw new Error("Backend unreachable");
  return res.json();
}

export async function loadModel(device: string): Promise<{ model: ModelStatus }> {
  const res = await fetch(`${API_BASE}/api/model/load`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ device }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Load failed" }));
    throw new Error(err.detail || "Load failed");
  }
  return res.json();
}

export async function unloadModel(): Promise<{ model: ModelStatus }> {
  const res = await fetch(`${API_BASE}/api/model/unload`, { method: "POST" });
  if (!res.ok) throw new Error("Unload failed");
  return res.json();
}

export async function startGeneration(params: {
  file: File;
  device: string;
  mc_resolution: number;
  chunk_size: number;
  threshold: number;
  remove_bg: boolean;
  foreground_ratio: number;
  smooth_iterations: number;
  bake_texture: boolean;
  texture_resolution: number;
  draft_id?: string | null;
}): Promise<{ job_id: string }> {
  const fd = new FormData();
  fd.append("image", params.file);
  fd.append("device", params.device);
  fd.append("mc_resolution", String(params.mc_resolution));
  fd.append("chunk_size", String(params.chunk_size));
  fd.append("threshold", String(params.threshold));
  fd.append("remove_bg", String(params.remove_bg));
  fd.append("foreground_ratio", String(params.foreground_ratio));
  fd.append("smooth_iterations", String(params.smooth_iterations));
  fd.append("bake_texture", String(params.bake_texture));
  fd.append("texture_resolution", String(params.texture_resolution));
  if (params.draft_id) fd.append("draft_id", params.draft_id);

  const res = await fetch(`${API_BASE}/api/generate`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Generation failed" }));
    throw new Error(err.detail || "Generation failed");
  }
  return res.json();
}

export async function fetchJob(jobId: string): Promise<JobStatus> {
  const res = await fetch(`${API_BASE}/api/jobs/${jobId}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error("Job not found");
  return res.json();
}

export async function fetchDrafts(): Promise<Draft[]> {
  const res = await fetch(`${API_BASE}/api/drafts`, { cache: "no-store" });
  if (!res.ok) return [];
  const data = await res.json();
  return data.drafts || [];
}

export async function createDraft(name: string, description = ""): Promise<Draft> {
  const res = await fetch(`${API_BASE}/api/drafts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description }),
  });
  if (!res.ok) throw new Error("Failed to create draft");
  const data = await res.json();
  return data.draft;
}

export async function updateDraft(
  id: string,
  payload: {
    name?: string;
    description?: string;
    pinned?: boolean;
    archived?: boolean;
    edits?: Record<string, unknown>;
  }
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/drafts/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("Failed to update draft");
}

export async function deleteDraft(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/drafts/${id}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("Failed to delete draft");
}

export async function fetchModels(draftId?: string): Promise<GeneratedModel[]> {
  const qs = draftId ? `?draft_id=${encodeURIComponent(draftId)}` : "";
  const res = await fetch(`${API_BASE}/api/models${qs}`, { cache: "no-store" });
  if (!res.ok) return [];
  const data = await res.json();
  return data.models || [];
}

export async function updateModel(
  id: string,
  payload: { name?: string; draft_id?: string }
): Promise<GeneratedModel> {
  const res = await fetch(`${API_BASE}/api/models/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("Update failed");
  const data = await res.json();
  return data.model;
}

export async function deleteModel(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/models/${id}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("Delete failed");
}

export function assetUrl(path: string): string {
  if (path.startsWith("http")) return path;
  return `${API_BASE}${path}`;
}
