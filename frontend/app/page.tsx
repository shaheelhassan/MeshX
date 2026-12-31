"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Icon } from "@/components/Icon";
import {
  CameraPreset,
  DEFAULT_MESH_EDITS,
  LightingPreset,
  MeshEditState,
  ModelViewer,
  ModelViewerHandle,
  ShadingMode,
} from "@/components/ModelViewer";
import { Select } from "@/components/Select";
import {
  assetUrl,
  createDraft,
  deleteDraft,
  deleteModel,
  Draft,
  fetchDrafts,
  fetchJob,
  fetchModels,
  fetchSystem,
  GeneratedModel,
  JobStatus,
  loadModel,
  ModelStatus,
  startGeneration,
  SystemInfo,
  unloadModel,
  updateDraft,
  updateModel,
} from "@/lib/api";

type Tab = "generate" | "drafts" | "archives" | "system";

export default function Home() {
  const [tab, setTab] = useState<Tab>("generate");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [draftsView, setDraftsView] = useState<"grid" | "table">("grid");

  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);

  // Drafts & models
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [activeDraftId, setActiveDraftId] = useState<string | null>(null);
  const [models, setModels] = useState<GeneratedModel[]>([]);
  const [activeModel, setActiveModel] = useState<GeneratedModel | null>(null);

  // Inline CRUD & Modal state
  const [newDraftName, setNewDraftName] = useState("");
  const [newDraftDesc, setNewDraftDesc] = useState("");
  const [createDraftOpen, setCreateDraftOpen] = useState(false);
  const [draftSearch, setDraftSearch] = useState("");
  const [editingDraft, setEditingDraft] = useState<{
    id: string;
    name: string;
    description: string;
  } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<{
    type: "draft" | "model";
    id: string;
    name: string;
  } | null>(null);
  const [editingModelId, setEditingModelId] = useState<string | null>(null);
  const [editingModelName, setEditingModelName] = useState("");
  const [draftMenu, setDraftMenu] = useState<{
    draft: Draft;
    x: number;
    y: number;
  } | null>(null);
  const [legalModal, setLegalModal] = useState<"privacy" | "terms" | "mit" | null>(null);

  // Generation state
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [device, setDevice] = useState<string>("auto");
  const [resolution, setResolution] = useState<number>(192);
  const [chunkSize, setChunkSize] = useState<number>(16384);
  const [threshold, setThreshold] = useState<number>(25);
  const [smoothIterations, setSmoothIterations] = useState<number>(8);
  const [bakeTexture, setBakeTexture] = useState<boolean>(true);
  const [textureResolution, setTextureResolution] = useState<number>(1024);
  const [removeBg, setRemoveBg] = useState<boolean>(true);
  const [fgRatio, setFgRatio] = useState<number>(0.85);
  const [dragging, setDragging] = useState(false);

  // Job state
  const [job, setJob] = useState<JobStatus | null>(null);
  const [busyModelAction, setBusyModelAction] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [meshEdits, setMeshEditsState] = useState<MeshEditState>(DEFAULT_MESH_EDITS);
  const [editPanelOpen, setEditPanelOpen] = useState(true);
  const [editTab, setEditTab] = useState<"material" | "scene" | "view">("material");
  const [transparentSnapshot, setTransparentSnapshot] = useState(false);
  const [recordingTurntable, setRecordingTurntable] = useState(false);
  const [showCompare, setShowCompare] = useState(false);
  const [editPast, setEditPast] = useState<MeshEditState[]>([]);
  const [editFuture, setEditFuture] = useState<MeshEditState[]>([]);

  const viewerRef = useRef<ModelViewerHandle>(null);
  const suppressSaveRef = useRef(false);
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Wrapper that records undo history on every edit change
  const setMeshEdits = useCallback(
    (updater: MeshEditState | ((prev: MeshEditState) => MeshEditState)) => {
      setMeshEditsState((prev) => {
        const next = typeof updater === "function" ? updater(prev) : updater;
        if (JSON.stringify(prev) !== JSON.stringify(next)) {
          setEditPast((p) => [...p.slice(-24), prev]);
          setEditFuture([]);
        }
        return next;
      });
    },
    []
  );

  const handleUndoEdit = useCallback(() => {
    setEditPast((past) => {
      if (past.length === 0) return past;
      const previous = past[past.length - 1];
      setMeshEditsState((curr) => {
        setEditFuture((f) => [curr, ...f.slice(0, 24)]);
        return previous;
      });
      return past.slice(0, -1);
    });
  }, []);

  const handleRedoEdit = useCallback(() => {
    setEditFuture((future) => {
      if (future.length === 0) return future;
      const next = future[0];
      setMeshEditsState((curr) => {
        setEditPast((p) => [...p.slice(-24), curr]);
        return next;
      });
      return future.slice(1);
    });
  }, []);

  // Keyboard shortcuts: Ctrl+Z (Undo) / Ctrl+Y or Ctrl+Shift+Z (Redo)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!(e.ctrlKey || e.metaKey)) return;
      const k = e.key.toLowerCase();
      if (k === "z" && !e.shiftKey) {
        e.preventDefault();
        handleUndoEdit();
      } else if (k === "y" || (k === "z" && e.shiftKey)) {
        e.preventDefault();
        handleRedoEdit();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleUndoEdit, handleRedoEdit]);

  // Auto-save per-draft edits to backend (debounced 600ms)
  useEffect(() => {
    if (!activeDraftId || !backendOnline) return;
    if (suppressSaveRef.current) {
      suppressSaveRef.current = false;
      return;
    }
    if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    saveTimerRef.current = setTimeout(() => {
      updateDraft(activeDraftId, {
        edits: meshEdits as unknown as Record<string, unknown>,
      }).catch(() => {});
    }, 600);
    return () => {
      if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
    };
  }, [meshEdits, activeDraftId, backendOnline]);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const refreshSystem = useCallback(async () => {
    try {
      const data = await fetchSystem();
      setSystem(data.system);
      setModelStatus(data.model);
      setBackendOnline(true);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const refreshAllData = useCallback(async (preferredDraftId?: string | null) => {
    try {
      const [draftList, modelList] = await Promise.all([fetchDrafts(), fetchModels()]);
      setDrafts(draftList);
      setModels(modelList);

      const targetId = preferredDraftId ?? activeDraftId;
      let resolvedDraft = draftList.find((d) => d.id === targetId) || draftList[0] || null;
      if (resolvedDraft) {
        setActiveDraftId(resolvedDraft.id);
        setActiveModel((prev) => {
          if (prev && resolvedDraft!.models.some((m) => m.id === prev.id)) return prev;
          return resolvedDraft!.models[0] || null;
        });
      } else {
        setActiveDraftId(null);
        setActiveModel(null);
      }
    } catch {
      // ignore
    }
  }, [activeDraftId]);

  useEffect(() => {
    refreshSystem();
    refreshAllData();
    const id = setInterval(refreshSystem, 8000);
    return () => clearInterval(id);
  }, [refreshSystem]);

  // Apply recommended hardware settings once on initial detect
  const appliedRec = useRef(false);
  useEffect(() => {
    if (system && !appliedRec.current) {
      appliedRec.current = true;
      setResolution(system.recommended.mc_resolution);
      setChunkSize(system.recommended.chunk_size);
    }
  }, [system]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, [previewUrl]);

  const activeDraft = drafts.find((d) => d.id === activeDraftId) || null;

  const handleFile = async (f: File | undefined | null) => {
    if (!f || !f.type.startsWith("image/")) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setErrorMsg(null);

    // Always rename the active draft to match the uploaded image filename
    const stem = f.name.replace(/\.[^/.]+$/, "").trim();
    if (stem && activeDraft && activeDraft.name !== stem) {
      try {
        await updateDraft(activeDraft.id, { name: stem });
        await refreshAllData(activeDraft.id);
      } catch {
        // non-blocking
      }
    }
  };

  const clearUploadState = () => {
    setFile(null);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
    setJob(null);
    setErrorMsg(null);
  };

  const handleCreateDraft = async (nameInput?: string, descInput?: string) => {
    const clean = (nameInput ?? newDraftName).trim() || `Draft ${drafts.length + 1}`;
    const desc = (descInput ?? newDraftDesc).trim();
    try {
      const created = await createDraft(clean, desc);
      setNewDraftName("");
      setNewDraftDesc("");
      setActiveDraftId(created.id);
      setActiveModel(null);
      clearUploadState();
      await refreshAllData(created.id);
      return created;
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to create draft");
      return null;
    }
  };

  const handleSaveDraftEdit = async () => {
    if (!editingDraft) return;
    const clean = editingDraft.name.trim();
    if (!clean) return;
    try {
      await updateDraft(editingDraft.id, {
        name: clean,
        description: editingDraft.description.trim(),
      });
      setEditingDraft(null);
      await refreshAllData(activeDraftId);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to update draft");
    }
  };

  const handleTogglePinDraft = async (d: Draft) => {
    setDraftMenu(null);
    try {
      await updateDraft(d.id, { pinned: !d.pinned });
      await refreshAllData(activeDraftId);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to pin draft");
    }
  };

  const handleToggleArchiveDraft = async (d: Draft) => {
    setDraftMenu(null);
    try {
      await updateDraft(d.id, { archived: !d.archived });
      await refreshAllData(activeDraftId === d.id && !d.archived ? null : activeDraftId);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to archive draft");
    }
  };

  const handleDuplicateDraft = async (d: Draft) => {
    setDraftMenu(null);
    await handleCreateDraft(`${d.name} copy`, d.description || "");
  };

  const handleConfirmDelete = async () => {
    if (!confirmDelete) return;
    const target = confirmDelete;
    setConfirmDelete(null);
    if (target.type === "draft") {
      await handleDeleteDraft(target.id);
    } else {
      await handleDeleteModel(target.id);
    }
  };

  const handleDeleteDraft = async (id: string) => {
    try {
      await deleteDraft(id);
      const nextId = activeDraftId === id ? null : activeDraftId;
      await refreshAllData(nextId);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to delete draft");
    }
  };

  const handleRenameModel = async (id: string) => {
    const clean = editingModelName.trim();
    if (!clean) {
      setEditingModelId(null);
      return;
    }
    try {
      const updated = await updateModel(id, { name: clean });
      setEditingModelId(null);
      if (activeModel?.id === id) setActiveModel(updated);
      await refreshAllData(activeDraftId);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to rename model");
    }
  };

  const handleMoveModel = async (id: string, draftId: string) => {
    try {
      await updateModel(id, { draft_id: draftId });
      await refreshAllData(activeDraftId);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to move model");
    }
  };

  const handleDeleteModel = async (id: string) => {
    await deleteModel(id);
    if (activeModel?.id === id) setActiveModel(null);
    await refreshAllData(activeDraftId);
  };

  const handleSelectDraft = (draftId: string) => {
    setActiveDraftId(draftId);
    const found = drafts.find((d) => d.id === draftId);
    setActiveModel(found?.models[0] || null);
    suppressSaveRef.current = true;
    const savedEdits = found?.edits
      ? { ...DEFAULT_MESH_EDITS, ...(found.edits as Partial<MeshEditState>) }
      : DEFAULT_MESH_EDITS;
    setMeshEditsState(savedEdits);
    setEditPast([]);
    setEditFuture([]);
    setShowCompare(false);
    clearUploadState();
  };

  const handleGenerate = async () => {
    if (!file || !backendOnline) return;
    setErrorMsg(null);

    let targetDraftId = activeDraftId;
    if (!targetDraftId) {
      const created = await handleCreateDraft("Draft 1");
      targetDraftId = created?.id || null;
    }

    setJob({
      id: "",
      status: "queued",
      progress: 0,
      stage: "Starting",
      device,
      error: null,
      result: null,
      duration_s: null,
    });

    try {
      const { job_id } = await startGeneration({
        file,
        device,
        mc_resolution: resolution,
        chunk_size: chunkSize,
        threshold,
        remove_bg: removeBg,
        foreground_ratio: fgRatio,
        smooth_iterations: smoothIterations,
        bake_texture: bakeTexture,
        texture_resolution: textureResolution,
        draft_id: targetDraftId,
      });

      if (pollRef.current) clearInterval(pollRef.current);
      pollRef.current = setInterval(async () => {
        try {
          const st = await fetchJob(job_id);
          setJob(st);
          if (st.status === "completed") {
            if (pollRef.current) clearInterval(pollRef.current);
            if (st.result) {
              setActiveModel(st.result);
              setActiveDraftId(st.result.draft_id || targetDraftId);
              await refreshAllData(st.result.draft_id || targetDraftId);
              refreshSystem();
            }
          } else if (st.status === "failed") {
            if (pollRef.current) clearInterval(pollRef.current);
            setErrorMsg(st.error || "Generation failed");
          }
        } catch {
          // keep polling briefly
        }
      }, 1000);
    } catch (e) {
      setJob(null);
      setErrorMsg(e instanceof Error ? e.message : "Failed to start job");
    }
  };

  const handleLoadModel = async (target: string) => {
    setBusyModelAction(true);
    setErrorMsg(null);
    try {
      const res = await loadModel(target);
      setModelStatus(res.model);
      await refreshSystem();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to load model");
    } finally {
      setBusyModelAction(false);
    }
  };

  const handleUnloadModel = async () => {
    setBusyModelAction(true);
    try {
      const res = await unloadModel();
      setModelStatus(res.model);
      await refreshSystem();
    } finally {
      setBusyModelAction(false);
    }
  };

  const formatDraftSize = (d: Draft) => {
    const totalMb = d.models.reduce((acc, m) => acc + (m.glb_size_mb || 0), 0);
    return totalMb > 0 ? `${totalMb.toFixed(2)} MB` : "0 MB";
  };

  const isGenerating = job?.status === "queued" || job?.status === "processing";

  return (
    <div className="flex h-screen w-screen bg-white text-black overflow-hidden">
      {/* Collapsible Sidebar */}
      <aside
        className={`relative z-30 shrink-0 flex flex-col justify-between bg-[#f4f4f5] py-3 transition-all duration-200 ${
          sidebarOpen ? "w-52 px-3" : "w-16 items-center"
        }`}
      >
        <div className={`flex flex-col flex-1 min-h-0 ${sidebarOpen ? "" : "items-center"}`}>
          {/* Brand + Toggle */}
          <div
            className={`flex items-center mb-4 ${
              sidebarOpen ? "justify-between px-2" : "flex-col gap-2"
            }`}
          >
            {sidebarOpen ? (
              <span className="text-[17px] font-semibold tracking-tight text-black whitespace-nowrap">
                MeshX
              </span>
            ) : (
              <img
                src="/logo.png"
                alt="MeshX"
                className="w-8 h-8 rounded-lg object-contain select-none"
              />
            )}

            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
              className="w-8 h-8 rounded-lg flex items-center justify-center text-zinc-600 hover:bg-zinc-200 hover:text-black transition-colors cursor-pointer"
            >
              <Icon name={sidebarOpen ? "left_panel_close" : "left_panel_open"} size={18} />
            </button>
          </div>

          {/* Primary Action: + Create new */}
          <nav className={`flex flex-col gap-1.5 w-full ${sidebarOpen ? "" : "items-center"}`}>
            <div className="group relative">
              <button
                type="button"
                onClick={async () => {
                  const created = await handleCreateDraft();
                  if (created) setTab("generate");
                }}
                aria-label="Create new"
                className={`flex items-center rounded-lg transition-colors cursor-pointer bg-black text-white hover:bg-zinc-800 ${
                  sidebarOpen
                    ? "w-full h-10 px-3 gap-2.5 justify-start"
                    : "w-10 h-10 justify-center"
                }`}
              >
                <Icon name="add" size={20} />
                {sidebarOpen && (
                  <span className="text-xs font-medium whitespace-nowrap">Create new</span>
                )}
              </button>
              {!sidebarOpen && (
                <span className="pointer-events-none absolute left-full top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-lg bg-black text-white text-xs font-medium whitespace-nowrap opacity-0 translate-x-[-4px] group-hover:opacity-100 group-hover:translate-x-0 transition-all duration-150 shadow-sm">
                  Create new
                </span>
              )}
            </div>

            {!sidebarOpen && (
              <div className="group relative">
                <button
                  type="button"
                  onClick={() => setTab("drafts")}
                  aria-label="Drafts"
                  className={`flex items-center justify-center w-10 h-10 rounded-lg transition-colors cursor-pointer ${
                    tab === "drafts"
                      ? "bg-zinc-200 text-black"
                      : "text-zinc-600 hover:bg-zinc-200 hover:text-black"
                  }`}
                >
                  <Icon name="folder" size={20} />
                </button>
                <span className="pointer-events-none absolute left-full top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-lg bg-black text-white text-xs font-medium whitespace-nowrap opacity-0 translate-x-[-4px] group-hover:opacity-100 group-hover:translate-x-0 transition-all duration-150 shadow-sm">
                  Drafts
                </span>
              </div>
            )}
          </nav>

          {/* Drafts Section */}
          {sidebarOpen && (
            <div className="mt-4 flex-1 min-h-0 flex flex-col">
              <button
                type="button"
                onClick={() => setTab("drafts")}
                className={`flex items-center px-3 py-1.5 mb-1 rounded-lg text-[10px] font-semibold uppercase tracking-wider cursor-pointer ${
                  tab === "drafts" ? "text-black" : "text-zinc-400"
                }`}
              >
                <span>Generations</span>
              </button>

              <div className="flex flex-col gap-0.5 overflow-y-auto pr-0.5">
                {drafts
                  .filter((d) => !d.archived)
                  .map((d) => {
                    const selected = tab === "generate" && activeDraftId === d.id;
                    const menuOpen = draftMenu?.draft.id === d.id;
                    return (
                      <div
                        key={d.id}
                        className={`group flex items-center gap-2 rounded-lg pl-3 pr-1 h-9 transition-colors cursor-pointer ${
                          selected || menuOpen
                            ? "bg-zinc-200 text-black font-medium"
                            : "text-zinc-600 hover:bg-zinc-200/70 hover:text-black"
                        }`}
                        onClick={() => {
                          handleSelectDraft(d.id);
                          setTab("generate");
                        }}
                      >
                        <Icon name="folder" size={16} className="shrink-0 opacity-70" />
                        <span className="text-xs truncate flex-1">{d.name}</span>
                        {d.pinned && (
                          <Icon
                            name="keep"
                            size={13}
                            className={`shrink-0 text-zinc-500 ${
                              menuOpen ? "hidden" : "group-hover:hidden"
                            }`}
                          />
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            const rect = e.currentTarget.getBoundingClientRect();
                            setDraftMenu((prev) =>
                              prev?.draft.id === d.id
                                ? null
                                : {
                                    draft: d,
                                    x: Math.min(rect.right + 6, window.innerWidth - 210),
                                    y: Math.min(rect.top, window.innerHeight - 240),
                                  }
                            );
                          }}
                          aria-label="Draft options"
                          className={`${
                            menuOpen ? "flex" : "hidden group-hover:flex"
                          } w-7 h-7 rounded-md items-center justify-center hover:bg-zinc-300 transition-colors cursor-pointer shrink-0`}
                        >
                          <Icon name="more_horiz" size={16} />
                        </button>
                      </div>
                    );
                  })}
              </div>
            </div>
          )}
        </div>

        {/* Archives & Settings icons at bottom of sidebar */}
        <div
          className={`flex gap-1.5 ${
            sidebarOpen ? "justify-end px-1" : "flex-col items-center"
          }`}
        >
          <div className="group relative">
            <button
              type="button"
              onClick={() => setTab("archives")}
              aria-label="Archives"
              className={`w-10 h-10 flex items-center justify-center rounded-lg transition-colors cursor-pointer ${
                tab === "archives"
                  ? "bg-black text-white"
                  : "text-zinc-600 hover:bg-zinc-200 hover:text-black"
              }`}
            >
              <Icon name="archive" size={20} />
            </button>
            {!sidebarOpen && (
              <span className="pointer-events-none absolute left-full top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-lg bg-black text-white text-xs font-medium whitespace-nowrap opacity-0 translate-x-[-4px] group-hover:opacity-100 group-hover:translate-x-0 transition-all duration-150 shadow-sm">
                Archives
              </span>
            )}
          </div>

          <div className="group relative">
            <button
              type="button"
              onClick={() => setTab("system")}
              aria-label="Settings"
              className={`w-10 h-10 flex items-center justify-center rounded-lg transition-colors cursor-pointer ${
                tab === "system"
                  ? "bg-black text-white"
                  : "text-zinc-600 hover:bg-zinc-200 hover:text-black"
              }`}
            >
              <Icon name="settings" size={20} />
            </button>
            {!sidebarOpen && (
              <span className="pointer-events-none absolute left-full top-1/2 -translate-y-1/2 ml-3 px-3 py-1.5 rounded-lg bg-black text-white text-xs font-medium whitespace-nowrap opacity-0 translate-x-[-4px] group-hover:opacity-100 group-hover:translate-x-0 transition-all duration-150 shadow-sm">
                Settings
              </span>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0 bg-white">
        {/* Top Bar (Drafts & System tabs only) */}
        {tab !== "generate" && (
          <header className="h-12 shrink-0 px-5 flex items-center justify-between">
            <h1 className="text-sm font-semibold capitalize">
              {tab === "system" ? "Settings" : tab}
            </h1>
          </header>
        )}

        {/* GENERATE TAB */}
        {tab === "generate" && (
          <div className="flex-1 grid grid-cols-1 lg:grid-cols-[270px_1fr] gap-3 p-3 min-h-0 overflow-y-auto lg:overflow-hidden">
            {/* Controls Column */}
            <div className="slim-scroll flex flex-col gap-2.5 overflow-y-auto pr-0.5">
              {/* Active Draft Name */}
              <div className="px-1 text-xs font-semibold text-black truncate">
                {activeDraft ? activeDraft.name : "New Draft"}
              </div>

              {/* Upload Zone */}
              <div
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  handleFile(e.dataTransfer.files?.[0]);
                }}
                className={`relative aspect-square w-full max-h-[160px] rounded-xl flex flex-col items-center justify-center cursor-pointer transition-colors overflow-hidden ${
                  dragging ? "bg-zinc-200" : "bg-[#f4f4f5] hover:bg-zinc-200/70"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />
                {previewUrl ? (
                  <>
                    <img
                      src={previewUrl}
                      alt="Reference"
                      className="w-full h-full object-contain p-3"
                    />
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setFile(null);
                        if (previewUrl) URL.revokeObjectURL(previewUrl);
                        setPreviewUrl(null);
                      }}
                      className="absolute top-2.5 right-2.5 w-7 h-7 rounded-lg bg-white flex items-center justify-center hover:bg-black hover:text-white transition-colors cursor-pointer"
                    >
                      <Icon name="close" size={16} />
                    </button>
                  </>
                ) : activeModel?.input_url ? (
                  <img
                    src={assetUrl(activeModel.input_url)}
                    alt={activeModel.name}
                    className="w-full h-full object-contain p-3"
                  />
                ) : (
                  <div className="flex flex-col items-center gap-2 text-zinc-500">
                    <Icon name="upload" size={28} />
                    <span className="text-xs font-medium text-black">Upload image</span>
                    <span className="text-[11px] text-zinc-400">PNG · JPG · WEBP</span>
                  </div>
                )}
              </div>

              {/* Parameters */}
              <div className="bg-[#fafafa] rounded-xl p-3 space-y-2.5">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-zinc-700">Device</label>
                  <Select
                    value={device}
                    onChange={setDevice}
                    className="w-24"
                    options={[
                      { value: "auto", label: "Auto" },
                      ...(system?.cuda_available ? [{ value: "cuda:0", label: "CUDA" }] : []),
                      { value: "cpu", label: "CPU" },
                    ]}
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-700">Resolution</span>
                    <span className="font-medium text-black">{resolution}</span>
                  </div>
                  <input
                    type="range"
                    min={64}
                    max={256}
                    step={32}
                    value={resolution}
                    onChange={(e) => setResolution(Number(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-700">Chunk Size</span>
                    <span className="font-medium text-black">{chunkSize}</span>
                  </div>
                  <input
                    type="range"
                    min={4096}
                    max={65536}
                    step={4096}
                    value={chunkSize}
                    onChange={(e) => setChunkSize(Number(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-700">Smooth</span>
                    <span className="font-medium text-black">{smoothIterations}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={20}
                    step={1}
                    value={smoothIterations}
                    onChange={(e) => setSmoothIterations(Number(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-700">Threshold</span>
                    <span className="font-medium text-black">{threshold}</span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={50}
                    step={1}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-700">Foreground</span>
                    <span className="font-medium text-black">{fgRatio.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={0.95}
                    step={0.05}
                    value={fgRatio}
                    onChange={(e) => setFgRatio(Number(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="flex items-center justify-between pt-0.5">
                  <span className="text-xs font-medium text-zinc-700">UV texture bake</span>
                  <button
                    type="button"
                    onClick={() => setBakeTexture((v) => !v)}
                    className={`w-10 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                      bakeTexture ? "bg-black" : "bg-zinc-200"
                    }`}
                  >
                    <span
                      className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                        bakeTexture ? "translate-x-5" : "translate-x-0"
                      }`}
                    />
                  </button>
                </div>

                {bakeTexture && (
                  <div className="flex items-center justify-between">
                    <label className="text-xs font-medium text-zinc-700">Texture size</label>
                    <Select
                      value={String(textureResolution)}
                      onChange={(v) => setTextureResolution(Number(v))}
                      className="w-24"
                      options={[
                        { value: "512", label: "512" },
                        { value: "1024", label: "1024" },
                        { value: "2048", label: "2048" },
                      ]}
                    />
                  </div>
                )}

                <div className="flex items-center justify-between pt-0.5">
                  <span className="text-xs font-medium text-zinc-700">Remove background</span>
                  <button
                    type="button"
                    onClick={() => setRemoveBg((v) => !v)}
                    className={`w-10 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                      removeBg ? "bg-black" : "bg-zinc-200"
                    }`}
                  >
                    <span
                      className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                        removeBg ? "translate-x-5" : "translate-x-0"
                      }`}
                    />
                  </button>
                </div>
              </div>

              {/* Generate Button */}
              <button
                type="button"
                disabled={!file || !backendOnline || isGenerating}
                onClick={handleGenerate}
                className="w-full h-10 shrink-0 rounded-xl bg-black text-white text-xs font-medium flex items-center justify-center gap-2 hover:bg-zinc-800 disabled:bg-zinc-200 disabled:text-zinc-400 transition-colors cursor-pointer disabled:cursor-not-allowed"
              >
                {isGenerating ? (
                  <>
                    <Icon name="progress_activity" size={18} className="animate-spin" />
                    <span>{job?.progress ?? 0}%</span>
                  </>
                ) : (
                  <>
                    <Icon name="auto_awesome" size={18} />
                    <span>Generate 3D</span>
                  </>
                )}
              </button>

              {isGenerating && job && (
                <div className="space-y-1.5">
                  <div className="w-full h-1.5 bg-zinc-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-black transition-all duration-300"
                      style={{ width: `${job.progress}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-zinc-500">
                    <span>{job.stage}</span>
                    <span className="uppercase">{job.device}</span>
                  </div>
                </div>
              )}

              {errorMsg && (
                <div className="px-3 py-2.5 rounded-lg text-xs text-black bg-zinc-100 flex items-start gap-2">
                  <Icon name="error" size={16} className="shrink-0 mt-0.5" />
                  <span className="break-words">{errorMsg}</span>
                </div>
              )}

              {activeModel && (
                <div className="grid grid-cols-3 gap-2">
                  <div className="bg-[#fafafa] rounded-lg p-2.5">
                    <div className="text-[10px] text-zinc-400 uppercase">Vertices</div>
                    <div className="text-xs font-semibold mt-0.5">
                      {activeModel.vertices.toLocaleString()}
                    </div>
                  </div>
                  <div className="bg-[#fafafa] rounded-lg p-2.5">
                    <div className="text-[10px] text-zinc-400 uppercase">Faces</div>
                    <div className="text-xs font-semibold mt-0.5">
                      {activeModel.faces.toLocaleString()}
                    </div>
                  </div>
                  <div className="bg-[#fafafa] rounded-lg p-2.5">
                    <div className="text-[10px] text-zinc-400 uppercase">Time</div>
                    <div className="text-xs font-semibold mt-0.5">
                      {activeModel.duration_s}s
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* 3D Viewport with floating left-side vertical Edit Sidebar (kept inside fullscreen) */}
            <div className="relative min-h-[420px] lg:min-h-0 h-full">
              <ModelViewer
                ref={viewerRef}
                url={activeModel ? assetUrl(activeModel.glb_url) : null}
                glbUrl={activeModel ? assetUrl(activeModel.glb_url) : null}
                objUrl={activeModel ? assetUrl(activeModel.obj_url) : null}
                modelName={activeModel?.name ?? null}
                edits={meshEdits}
              >
              {/* Floating Compare Before/After Reference Card (inside fullscreen too) */}
              {showCompare && activeModel?.input_url && !isGenerating && (
                <div className="absolute bottom-16 right-3 z-20 w-40 bg-white/92 backdrop-blur-md rounded-xl p-2 shadow-[0_8px_28px_rgba(0,0,0,0.12)] space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      Reference
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowCompare(false)}
                      className="w-5 h-5 rounded-md flex items-center justify-center text-zinc-500 hover:bg-zinc-100 hover:text-black cursor-pointer"
                    >
                      <Icon name="close" size={12} />
                    </button>
                  </div>
                  <div className="aspect-square rounded-lg bg-[#f4f4f5] overflow-hidden flex items-center justify-center p-1">
                    <img
                      src={assetUrl(activeModel.input_url)}
                      alt="Reference"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
              )}

              {/* Floating Edit Sidebar inside left side of 3D preview */}
              {activeModel && !isGenerating && (
                editPanelOpen ? (
                  <aside className="no-scrollbar absolute top-3 left-3 bottom-3 z-20 w-[212px] bg-white/92 backdrop-blur-md rounded-xl p-2.5 flex flex-col gap-2.5 overflow-y-auto shadow-[0_8px_28px_rgba(0,0,0,0.08)]">
                    {/* Header with Undo / Redo / Reset / Close */}
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                        Edit
                      </span>
                      <div className="flex items-center gap-0.5">
                        <button
                          type="button"
                          disabled={editPast.length === 0}
                          onClick={handleUndoEdit}
                          title="Undo (Ctrl+Z)"
                          className="w-6 h-6 rounded-md flex items-center justify-center text-zinc-600 hover:text-black hover:bg-zinc-100 disabled:opacity-30 transition-colors cursor-pointer disabled:cursor-not-allowed"
                        >
                          <Icon name="undo" size={14} />
                        </button>
                        <button
                          type="button"
                          disabled={editFuture.length === 0}
                          onClick={handleRedoEdit}
                          title="Redo (Ctrl+Y)"
                          className="w-6 h-6 rounded-md flex items-center justify-center text-zinc-600 hover:text-black hover:bg-zinc-100 disabled:opacity-30 transition-colors cursor-pointer disabled:cursor-not-allowed"
                        >
                          <Icon name="redo" size={14} />
                        </button>
                        <button
                          type="button"
                          onClick={() => setMeshEdits(DEFAULT_MESH_EDITS)}
                          title="Reset"
                          className="text-[10px] font-medium text-zinc-500 hover:text-black px-1.5 py-0.5 rounded-md hover:bg-zinc-100 transition-colors cursor-pointer"
                        >
                          Reset
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditPanelOpen(false)}
                          title="Collapse"
                          className="w-6 h-6 rounded-md flex items-center justify-center text-zinc-500 hover:text-black hover:bg-zinc-100 transition-colors cursor-pointer"
                        >
                          <Icon name="close" size={14} />
                        </button>
                      </div>
                    </div>

                    {/* 3 Clean Tabs */}
                    <div className="grid grid-cols-3 gap-0.5 bg-zinc-100 rounded-lg p-0.5 shrink-0">
                      {(
                        [
                          ["material", "Material"],
                          ["scene", "Scene"],
                          ["view", "View"],
                        ] as ["material" | "scene" | "view", string][]
                      ).map(([id, label]) => (
                        <button
                          key={id}
                          type="button"
                          onClick={() => setEditTab(id)}
                          className={`h-7 rounded-md text-[10px] font-medium transition-colors cursor-pointer ${
                            editTab === id
                              ? "bg-black text-white"
                              : "text-zinc-600 hover:text-black"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>

                    {/* MATERIAL TAB */}
                    {editTab === "material" && (
                      <div className="flex flex-col gap-2.5">
                        <div className="flex items-center gap-1 bg-zinc-100 rounded-lg p-0.5">
                          <button
                            type="button"
                            onClick={() => setMeshEdits((s) => ({ ...s, useSolidColor: false }))}
                            className={`flex-1 h-7 rounded-md text-[11px] font-medium transition-colors cursor-pointer ${
                              !meshEdits.useSolidColor
                                ? "bg-black text-white"
                                : "text-zinc-600 hover:text-black"
                            }`}
                          >
                            Original
                          </button>
                          <button
                            type="button"
                            onClick={() => setMeshEdits((s) => ({ ...s, useSolidColor: true }))}
                            className={`flex-1 h-7 rounded-md text-[11px] font-medium transition-colors cursor-pointer ${
                              meshEdits.useSolidColor
                                ? "bg-black text-white"
                                : "text-zinc-600 hover:text-black"
                            }`}
                          >
                            Color
                          </button>
                        </div>

                        {meshEdits.useSolidColor && (
                          <div className="space-y-2">
                            <div className="flex items-center gap-2">
                              <input
                                type="color"
                                value={meshEdits.color}
                                onChange={(e) =>
                                  setMeshEdits((s) => ({ ...s, color: e.target.value }))
                                }
                                className="w-7 h-7 rounded-md cursor-pointer bg-transparent border-0 p-0"
                              />
                              <span className="text-[11px] font-medium uppercase text-zinc-700">
                                {meshEdits.color}
                              </span>
                            </div>
                            <div className="flex items-center gap-1.5 flex-wrap">
                              {[
                                "#ffffff",
                                "#d4d4d8",
                                "#71717a",
                                "#18181b",
                                "#ef4444",
                                "#f97316",
                                "#eab308",
                                "#22c55e",
                                "#3b82f6",
                              ].map((hex) => (
                                <button
                                  key={hex}
                                  type="button"
                                  onClick={() => setMeshEdits((s) => ({ ...s, color: hex }))}
                                  style={{ backgroundColor: hex }}
                                  className={`w-4 h-4 rounded-full cursor-pointer transition-transform ${
                                    meshEdits.color.toLowerCase() === hex
                                      ? "scale-110 ring-2 ring-black ring-offset-1"
                                      : "ring-1 ring-black/15"
                                  }`}
                                />
                              ))}
                            </div>
                          </div>
                        )}

                        <div className="space-y-1.5">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                            Shading
                          </div>
                          <div className="grid grid-cols-2 gap-1">
                            {(
                              [
                                ["standard", "Standard"],
                                ["clay", "Clay"],
                                ["normals", "Normals"],
                                ["matcap", "Matcap"],
                              ] as [ShadingMode, string][]
                            ).map(([mode, label]) => (
                              <button
                                key={mode}
                                type="button"
                                onClick={() => setMeshEdits((s) => ({ ...s, shadingMode: mode }))}
                                className={`h-7 rounded-md text-[11px] font-medium transition-colors cursor-pointer ${
                                  meshEdits.shadingMode === mode
                                    ? "bg-black text-white"
                                    : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200"
                                }`}
                              >
                                {label}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Roughness</span>
                            <span className="font-medium">{meshEdits.roughness.toFixed(2)}</span>
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.02}
                            value={meshEdits.roughness}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, roughness: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Metalness</span>
                            <span className="font-medium">{meshEdits.metalness.toFixed(2)}</span>
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.02}
                            value={meshEdits.metalness}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, metalness: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Opacity</span>
                            <span className="font-medium">{meshEdits.opacity.toFixed(2)}</span>
                          </div>
                          <input
                            type="range"
                            min={0.2}
                            max={1}
                            step={0.02}
                            value={meshEdits.opacity}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, opacity: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="h-px bg-zinc-200/70" />

                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-medium text-zinc-700">Flat shading</span>
                          <button
                            type="button"
                            onClick={() =>
                              setMeshEdits((s) => ({ ...s, flatShading: !s.flatShading }))
                            }
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                              meshEdits.flatShading ? "bg-black" : "bg-zinc-200"
                            }`}
                          >
                            <span
                              className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                                meshEdits.flatShading ? "translate-x-4" : "translate-x-0"
                              }`}
                            />
                          </button>
                        </div>

                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-medium text-zinc-700">Double sided</span>
                          <button
                            type="button"
                            onClick={() =>
                              setMeshEdits((s) => ({ ...s, doubleSided: !s.doubleSided }))
                            }
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                              meshEdits.doubleSided ? "bg-black" : "bg-zinc-200"
                            }`}
                          >
                            <span
                              className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                                meshEdits.doubleSided ? "translate-x-4" : "translate-x-0"
                              }`}
                            />
                          </button>
                        </div>
                      </div>
                    )}

                    {/* SCENE TAB */}
                    {editTab === "scene" && (
                      <div className="flex flex-col gap-3">
                        <div className="space-y-1.5">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                            Lighting
                          </div>
                          <div className="grid grid-cols-2 gap-1">
                            {(
                              [
                                ["studio", "Studio"],
                                ["soft", "Soft"],
                                ["dramatic", "Dramatic"],
                                ["sunset", "Sunset"],
                                ["flat", "Flat"],
                              ] as [LightingPreset, string][]
                            ).map(([preset, label]) => (
                              <button
                                key={preset}
                                type="button"
                                onClick={() =>
                                  setMeshEdits((s) => ({ ...s, lightingPreset: preset }))
                                }
                                className={`h-7 rounded-md text-[11px] font-medium transition-colors cursor-pointer ${
                                  meshEdits.lightingPreset === preset
                                    ? "bg-black text-white"
                                    : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200"
                                }`}
                              >
                                {label}
                              </button>
                            ))}
                          </div>
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Intensity</span>
                            <span className="font-medium">
                              {meshEdits.lightIntensity.toFixed(2)}x
                            </span>
                          </div>
                          <input
                            type="range"
                            min={0.2}
                            max={2.5}
                            step={0.05}
                            value={meshEdits.lightIntensity}
                            onChange={(e) =>
                              setMeshEdits((s) => ({
                                ...s,
                                lightIntensity: Number(e.target.value),
                              }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Light angle</span>
                            <span className="font-medium">{meshEdits.lightAngle}°</span>
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={360}
                            step={5}
                            value={meshEdits.lightAngle}
                            onChange={(e) =>
                              setMeshEdits((s) => ({
                                ...s,
                                lightAngle: Number(e.target.value),
                              }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-medium text-zinc-700">Ground shadow</span>
                          <button
                            type="button"
                            onClick={() =>
                              setMeshEdits((s) => ({ ...s, groundShadow: !s.groundShadow }))
                            }
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                              meshEdits.groundShadow ? "bg-black" : "bg-zinc-200"
                            }`}
                          >
                            <span
                              className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                                meshEdits.groundShadow ? "translate-x-4" : "translate-x-0"
                              }`}
                            />
                          </button>
                        </div>

                        <div className="h-px bg-zinc-200/70" />

                        <div className="space-y-1.5">
                          <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400 block">
                            Backdrop
                          </span>
                          <div className="flex items-center gap-2">
                            {["#fafafa", "#ffffff", "#e4e4e7", "#18181b", "#000000"].map((bg) => (
                              <button
                                key={bg}
                                type="button"
                                onClick={() => setMeshEdits((s) => ({ ...s, bgColor: bg }))}
                                style={{ backgroundColor: bg }}
                                className={`w-5 h-5 rounded-full cursor-pointer shrink-0 ${
                                  meshEdits.bgColor === bg
                                    ? "ring-2 ring-black ring-offset-1"
                                    : "ring-1 ring-black/15"
                                }`}
                              />
                            ))}
                          </div>
                        </div>
                      </div>
                    )}

                    {/* VIEW TAB */}
                    {editTab === "view" && (
                      <div className="flex flex-col gap-2.5">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Scale</span>
                            <span className="font-medium">{meshEdits.scale.toFixed(2)}x</span>
                          </div>
                          <input
                            type="range"
                            min={0.4}
                            max={2}
                            step={0.05}
                            value={meshEdits.scale}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, scale: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Rotate X</span>
                            <span className="font-medium">{meshEdits.rotX}°</span>
                          </div>
                          <input
                            type="range"
                            min={-180}
                            max={180}
                            step={5}
                            value={meshEdits.rotX}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, rotX: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Rotate Y</span>
                            <span className="font-medium">{meshEdits.rotY}°</span>
                          </div>
                          <input
                            type="range"
                            min={-180}
                            max={180}
                            step={5}
                            value={meshEdits.rotY}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, rotY: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">Rotate Z</span>
                            <span className="font-medium">{meshEdits.rotZ}°</span>
                          </div>
                          <input
                            type="range"
                            min={-180}
                            max={180}
                            step={5}
                            value={meshEdits.rotZ}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, rotZ: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <button
                          type="button"
                          onClick={() => viewerRef.current?.snapToFloor()}
                          className="w-full h-7 rounded-lg bg-zinc-100 text-black text-[11px] font-medium flex items-center justify-center gap-1 hover:bg-zinc-200 transition-colors cursor-pointer"
                        >
                          <Icon name="vertical_align_bottom" size={14} />
                          <span>Snap to floor</span>
                        </button>

                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-medium text-zinc-700">Bounding box</span>
                          <button
                            type="button"
                            onClick={() =>
                              setMeshEdits((s) => ({ ...s, showBBox: !s.showBBox }))
                            }
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                              meshEdits.showBBox ? "bg-black" : "bg-zinc-200"
                            }`}
                          >
                            <span
                              className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                                meshEdits.showBBox ? "translate-x-4" : "translate-x-0"
                              }`}
                            />
                          </button>
                        </div>

                        <div className="h-px bg-zinc-200/70" />

                        <div className="grid grid-cols-3 gap-1">
                          {(
                            [
                              ["front", "Front"],
                              ["back", "Back"],
                              ["left", "Left"],
                              ["right", "Right"],
                              ["top", "Top"],
                              ["iso", "3/4"],
                            ] as [CameraPreset, string][]
                          ).map(([preset, label]) => (
                            <button
                              key={preset}
                              type="button"
                              onClick={() => viewerRef.current?.setCameraPreset(preset)}
                              className="h-7 rounded-md bg-zinc-100 text-[10px] font-medium text-zinc-700 hover:bg-black hover:text-white transition-colors cursor-pointer"
                            >
                              {label}
                            </button>
                          ))}
                        </div>

                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="font-medium text-zinc-700">FOV</span>
                            <span className="font-medium">{meshEdits.fov}°</span>
                          </div>
                          <input
                            type="range"
                            min={20}
                            max={75}
                            step={1}
                            value={meshEdits.fov}
                            onChange={(e) =>
                              setMeshEdits((s) => ({ ...s, fov: Number(e.target.value) }))
                            }
                            className="w-full"
                          />
                        </div>

                        <div className="h-px bg-zinc-200/70" />

                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-medium text-zinc-700">
                            Transparent PNG
                          </span>
                          <button
                            type="button"
                            onClick={() => setTransparentSnapshot((v) => !v)}
                            className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                              transparentSnapshot ? "bg-black" : "bg-zinc-200"
                            }`}
                          >
                            <span
                              className={`block w-4 h-4 rounded-full bg-white transition-transform ${
                                transparentSnapshot ? "translate-x-4" : "translate-x-0"
                              }`}
                            />
                          </button>
                        </div>

                        <button
                          type="button"
                          onClick={() =>
                            viewerRef.current?.captureSnapshot(
                              activeModel?.name,
                              transparentSnapshot
                            )
                          }
                          className="w-full h-8 rounded-lg bg-black text-white text-[11px] font-medium flex items-center justify-center gap-1.5 hover:bg-zinc-800 transition-colors cursor-pointer"
                        >
                          <Icon name="photo_camera" size={15} />
                          <span>Save PNG</span>
                        </button>

                        <div className="grid grid-cols-2 gap-1.5">
                          <button
                            type="button"
                            disabled={recordingTurntable}
                            onClick={async () => {
                              setRecordingTurntable(true);
                              setErrorMsg(null);
                              try {
                                await viewerRef.current?.recordTurntable(
                                  activeModel?.name,
                                  4000
                                );
                              } catch (e) {
                                setErrorMsg(
                                  e instanceof Error ? e.message : "Recording failed"
                                );
                              } finally {
                                setRecordingTurntable(false);
                              }
                            }}
                            className="h-7 rounded-lg bg-zinc-100 text-black text-[10px] font-medium flex items-center justify-center gap-1 hover:bg-zinc-200 disabled:opacity-50 transition-colors cursor-pointer"
                          >
                            <Icon
                              name={recordingTurntable ? "progress_activity" : "videocam"}
                              size={14}
                              className={recordingTurntable ? "animate-spin" : ""}
                            />
                            <span>{recordingTurntable ? "Rec..." : "360° WebM"}</span>
                          </button>

                          <button
                            type="button"
                            onClick={() => setShowCompare((v) => !v)}
                            className={`h-7 rounded-lg text-[10px] font-medium flex items-center justify-center gap-1 transition-colors cursor-pointer ${
                              showCompare
                                ? "bg-black text-white"
                                : "bg-zinc-100 text-black hover:bg-zinc-200"
                            }`}
                          >
                            <Icon name="compare" size={14} />
                            <span>Compare</span>
                          </button>
                        </div>
                      </div>
                    )}
                  </aside>
                ) : (
                  <button
                    type="button"
                    onClick={() => setEditPanelOpen(true)}
                    title="Edit"
                    className="absolute top-3 left-3 z-20 h-9 px-3 rounded-lg bg-white/90 backdrop-blur-md text-black text-xs font-medium flex items-center gap-1.5 shadow-sm hover:bg-white transition-colors cursor-pointer"
                  >
                    <Icon name="tune" size={16} />
                    <span>Edit</span>
                  </button>
                )
              )}
              </ModelViewer>
            </div>
          </div>
        )}

        {/* DRAFTS & MODELS TAB (Merged Full CRUD) */}
        {tab === "drafts" && (
          <div className="flex-1 p-5 overflow-y-auto space-y-6 flex flex-col">
            {/* Clean Unified Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 shrink-0">
              <div className="relative flex-1 min-w-[200px] max-w-sm">
                <Icon
                  name="search"
                  size={16}
                  className="absolute left-3 top-1/2 -translate-y-1/2 text-zinc-400 pointer-events-none"
                />
                <input
                  type="text"
                  value={draftSearch}
                  onChange={(e) => setDraftSearch(e.target.value)}
                  placeholder="Search drafts"
                  className="w-full h-9 pl-9 pr-3 rounded-lg bg-[#f4f4f5] text-xs font-medium outline-none placeholder:text-zinc-400"
                />
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <div className="flex items-center gap-0.5 bg-[#f4f4f5] rounded-lg p-0.5">
                  <button
                    type="button"
                    onClick={() => setDraftsView("grid")}
                    title="Grid view"
                    aria-label="Grid view"
                    className={`flex items-center justify-center w-8 h-8 rounded-md transition-colors cursor-pointer ${
                      draftsView === "grid"
                        ? "bg-black text-white"
                        : "text-zinc-600 hover:text-black"
                    }`}
                  >
                    <Icon name="grid_view" size={16} />
                  </button>
                  <button
                    type="button"
                    onClick={() => setDraftsView("table")}
                    title="Table view"
                    aria-label="Table view"
                    className={`flex items-center justify-center w-8 h-8 rounded-md transition-colors cursor-pointer ${
                      draftsView === "table"
                        ? "bg-black text-white"
                        : "text-zinc-600 hover:text-black"
                    }`}
                  >
                    <Icon name="table_rows" size={16} />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={async () => {
                    const created = await handleCreateDraft();
                    if (created) setTab("generate");
                  }}
                  className="h-9 px-3.5 rounded-lg bg-black text-white text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-800 transition-colors cursor-pointer"
                >
                  <Icon name="add" size={16} />
                  <span>Create</span>
                </button>
              </div>
            </div>

            {/* Drafts Grid / Table */}
            {(() => {
              const q = draftSearch.trim().toLowerCase();
              const activeDrafts = drafts.filter((d) => !d.archived);
              const filteredDrafts = q
                ? activeDrafts.filter(
                    (d) =>
                      d.name.toLowerCase().includes(q) ||
                      (d.description || "").toLowerCase().includes(q)
                  )
                : activeDrafts;

              if (filteredDrafts.length === 0) {
                return (
                  <div className="flex-1 min-h-[320px] rounded-2xl bg-[#fafafa] flex flex-col items-center justify-center gap-3 text-center px-6">
                    <div className="w-12 h-12 rounded-xl bg-white flex items-center justify-center text-zinc-400">
                      <Icon name="folder" size={24} />
                    </div>
                    <div className="text-sm font-medium text-black">
                      {q ? "No matching drafts" : "No drafts yet"}
                    </div>
                    {!q && (
                      <button
                        type="button"
                        onClick={async () => {
                          const created = await handleCreateDraft();
                          if (created) setTab("generate");
                        }}
                        className="mt-1 h-9 px-4 rounded-lg bg-black text-white text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-800 transition-colors cursor-pointer"
                      >
                        <Icon name="add" size={16} />
                        <span>Create draft</span>
                      </button>
                    )}
                  </div>
                );
              }

              return draftsView === "grid" ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
                  {filteredDrafts.map((d) => {
                  const isCurrent = activeDraftId === d.id;
                  return (
                    <div
                      key={d.id}
                      className={`rounded-xl overflow-hidden flex flex-col ${
                        isCurrent ? "bg-zinc-100" : "bg-[#fafafa]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          handleSelectDraft(d.id);
                          setTab("generate");
                        }}
                        className="aspect-[4/3] bg-[#f4f4f5] p-3 flex items-center justify-center cursor-pointer hover:bg-zinc-200/60 transition-colors"
                      >
                        {d.thumbnail_url ? (
                          <div className="grid grid-cols-2 gap-1.5 w-full h-full">
                            {d.models.slice(0, 4).map((m) => (
                              <div
                                key={m.id}
                                className="bg-white rounded-lg overflow-hidden flex items-center justify-center p-1"
                              >
                                <img
                                  src={assetUrl(m.processed_url)}
                                  alt={m.name}
                                  className="w-full h-full object-contain"
                                />
                              </div>
                            ))}
                          </div>
                        ) : (
                          <Icon name="folder" size={32} className="text-zinc-300" />
                        )}
                      </button>

                      <div className="p-3 space-y-2 flex-1 flex flex-col justify-between">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold truncate">{d.name}</span>
                            <span className="text-[11px] text-zinc-400 shrink-0">
                              {formatDraftSize(d)}
                            </span>
                          </div>
                          {d.description && (
                            <p className="text-[11px] text-zinc-500 line-clamp-2">
                              {d.description}
                            </p>
                          )}
                          <div className="flex items-center justify-between text-[10px] text-zinc-400">
                            <span>
                              {d.model_count} {d.model_count === 1 ? "object" : "objects"}
                            </span>
                            <span>{d.updated_at}</span>
                          </div>
                        </div>

                        <div className="flex items-center gap-1.5 pt-1">
                          <button
                            type="button"
                            onClick={() => {
                              handleSelectDraft(d.id);
                              setTab("generate");
                            }}
                            className="flex-1 h-8 rounded-lg bg-black text-white text-xs font-medium hover:bg-zinc-800 transition-colors cursor-pointer"
                          >
                            Open
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              setEditingDraft({
                                id: d.id,
                                name: d.name,
                                description: d.description || "",
                              })
                            }
                            title="Edit draft"
                            className="w-8 h-8 rounded-lg bg-white text-zinc-700 flex items-center justify-center hover:bg-zinc-200 transition-colors cursor-pointer"
                          >
                            <Icon name="edit" size={15} />
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              setConfirmDelete({ type: "draft", id: d.id, name: d.name })
                            }
                            title="Delete draft"
                            className="w-8 h-8 rounded-lg bg-white text-zinc-700 flex items-center justify-center hover:bg-black hover:text-white transition-colors cursor-pointer"
                          >
                            <Icon name="delete" size={15} />
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="bg-[#fafafa] rounded-xl overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                      <th className="py-3 px-4">Draft</th>
                      <th className="py-3 px-4">Description</th>
                      <th className="py-3 px-4">Objects</th>
                      <th className="py-3 px-4">Size</th>
                      <th className="py-3 px-4">Updated</th>
                      <th className="py-3 px-4 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="text-xs">
                    {filteredDrafts.map((d) => {
                      const isCurrent = activeDraftId === d.id;
                      return (
                        <tr
                          key={d.id}
                          onClick={() => {
                            handleSelectDraft(d.id);
                            setTab("generate");
                          }}
                          className={`transition-colors cursor-pointer ${
                            isCurrent ? "bg-zinc-100" : "hover:bg-zinc-100/70"
                          }`}
                        >
                          <td className="py-2.5 px-4">
                            <div className="flex items-center gap-2.5">
                              <div className="w-8 h-8 rounded-lg bg-white flex items-center justify-center overflow-hidden shrink-0">
                                {d.thumbnail_url ? (
                                  <img
                                    src={assetUrl(d.thumbnail_url)}
                                    alt={d.name}
                                    className="w-full h-full object-contain p-0.5"
                                  />
                                ) : (
                                  <Icon name="folder" size={16} className="text-zinc-400" />
                                )}
                              </div>
                              <span className="font-semibold text-black">{d.name}</span>
                            </div>
                          </td>
                          <td className="py-2.5 px-4 text-zinc-500 max-w-[260px] truncate">
                            {d.description || "—"}
                          </td>
                          <td className="py-2.5 px-4 text-zinc-700">{d.model_count}</td>
                          <td className="py-2.5 px-4 font-medium text-black">
                            {formatDraftSize(d)}
                          </td>
                          <td className="py-2.5 px-4 text-zinc-400 whitespace-nowrap">
                            {d.updated_at}
                          </td>
                          <td
                            className="py-2.5 px-4"
                            onClick={(e) => e.stopPropagation()}
                          >
                            <div className="flex items-center justify-end gap-1.5">
                              <button
                                type="button"
                                onClick={() =>
                                  setEditingDraft({
                                    id: d.id,
                                    name: d.name,
                                    description: d.description || "",
                                  })
                                }
                                title="Edit draft"
                                className="w-8 h-8 rounded-lg bg-white text-zinc-700 flex items-center justify-center hover:bg-zinc-200 transition-colors cursor-pointer"
                              >
                                <Icon name="edit" size={15} />
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  setConfirmDelete({ type: "draft", id: d.id, name: d.name })
                                }
                                title="Delete draft"
                                className="w-8 h-8 rounded-lg bg-white text-zinc-700 flex items-center justify-center hover:bg-black hover:text-white transition-colors cursor-pointer"
                              >
                                <Icon name="delete" size={15} />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              );
            })()}

            {/* Generations Cards (Download Only) */}
            {models.length > 0 && (
              <div className="space-y-3">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Generations ({models.length})
                </h2>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
                  {models.map((m) => (
                    <div
                      key={m.id}
                      className="bg-[#fafafa] rounded-xl flex flex-col overflow-hidden"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          if (m.draft_id) setActiveDraftId(m.draft_id);
                          setActiveModel(m);
                          setTab("generate");
                        }}
                        className="aspect-square bg-[#f4f4f5] p-4 flex items-center justify-center cursor-pointer hover:bg-zinc-200/70 transition-colors"
                      >
                        <img
                          src={assetUrl(m.processed_url)}
                          alt={m.name}
                          className="w-full h-full object-contain"
                        />
                      </button>
                      <div className="p-3 space-y-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold truncate">{m.name}</span>
                          <span className="text-[11px] text-zinc-400 shrink-0">
                            {m.glb_size_mb} MB
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <a
                            href={assetUrl(m.glb_url)}
                            download={`${m.name}.glb`}
                            className="flex-1 h-8 rounded-lg bg-black text-white text-xs font-medium flex items-center justify-center gap-1 hover:bg-zinc-800 transition-colors"
                          >
                            <Icon name="download" size={14} />
                            GLB
                          </a>
                          <a
                            href={assetUrl(m.obj_url)}
                            download={`${m.name}.obj`}
                            className="flex-1 h-8 rounded-lg bg-white text-black text-xs font-medium flex items-center justify-center gap-1 hover:bg-zinc-100 transition-colors"
                          >
                            <Icon name="download" size={14} />
                            OBJ
                          </a>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* ARCHIVES TAB */}
        {tab === "archives" && (
          <div className="flex-1 p-5 overflow-y-auto flex flex-col">
            {(() => {
              const archivedDrafts = drafts.filter((d) => d.archived);
              if (archivedDrafts.length === 0) {
                return (
                  <div className="flex-1 min-h-[320px] rounded-2xl bg-[#fafafa] flex flex-col items-center justify-center gap-3 text-center px-6">
                    <div className="w-12 h-12 rounded-xl bg-white flex items-center justify-center text-zinc-400">
                      <Icon name="archive" size={24} />
                    </div>
                    <div className="text-sm font-medium text-black">No archived drafts</div>
                  </div>
                );
              }
              return (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
                  {archivedDrafts.map((d) => (
                    <div
                      key={d.id}
                      className="bg-[#fafafa] rounded-xl overflow-hidden flex flex-col"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          handleSelectDraft(d.id);
                          setTab("generate");
                        }}
                        className="aspect-[4/3] bg-[#f4f4f5] p-3 flex items-center justify-center cursor-pointer hover:bg-zinc-200/60 transition-colors"
                      >
                        {d.thumbnail_url ? (
                          <div className="grid grid-cols-2 gap-1.5 w-full h-full">
                            {d.models.slice(0, 4).map((m) => (
                              <div
                                key={m.id}
                                className="bg-white rounded-lg overflow-hidden flex items-center justify-center p-1"
                              >
                                <img
                                  src={assetUrl(m.processed_url)}
                                  alt={m.name}
                                  className="w-full h-full object-contain"
                                />
                              </div>
                            ))}
                          </div>
                        ) : (
                          <Icon name="folder" size={32} className="text-zinc-300" />
                        )}
                      </button>

                      <div className="p-3 space-y-2 flex-1 flex flex-col justify-between">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold truncate">{d.name}</span>
                            <span className="text-[11px] text-zinc-400 shrink-0">
                              {formatDraftSize(d)}
                            </span>
                          </div>
                          {d.description && (
                            <p className="text-[11px] text-zinc-500 line-clamp-2">
                              {d.description}
                            </p>
                          )}
                          <div className="flex items-center justify-between text-[10px] text-zinc-400">
                            <span>
                              {d.model_count} {d.model_count === 1 ? "object" : "objects"}
                            </span>
                            <span>{d.updated_at}</span>
                          </div>
                        </div>

                        <div className="flex items-center gap-1.5 pt-1">
                          <button
                            type="button"
                            onClick={() => handleToggleArchiveDraft(d)}
                            className="flex-1 h-8 rounded-lg bg-black text-white text-xs font-medium flex items-center justify-center gap-1.5 hover:bg-zinc-800 transition-colors cursor-pointer"
                          >
                            <Icon name="unarchive" size={14} />
                            Unarchive
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              setConfirmDelete({ type: "draft", id: d.id, name: d.name })
                            }
                            title="Delete draft"
                            className="w-8 h-8 rounded-lg bg-white text-zinc-700 flex items-center justify-center hover:bg-black hover:text-white transition-colors cursor-pointer"
                          >
                            <Icon name="delete" size={15} />
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              );
            })()}
          </div>
        )}

        {/* SETTINGS / SYSTEM TAB */}
        {tab === "system" && (
          <div className="flex-1 p-5 overflow-y-auto">
            <div className="max-w-3xl mx-auto space-y-5">
              {/* Status Hero Card */}
              <section className="bg-black text-white rounded-2xl p-5 flex flex-col gap-5">
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-xl bg-white/10 flex items-center justify-center shrink-0">
                      <Icon name="deployed_code" size={20} />
                    </div>
                    <div>
                      <div className="text-sm font-semibold">image_to_3d.ckpt</div>
                      <div className="flex items-center gap-2 text-[11px] text-zinc-400 mt-0.5">
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${
                            modelStatus?.loaded ? "bg-white" : "bg-zinc-500"
                          }`}
                        />
                        <span>
                          {modelStatus?.loading
                            ? "Loading model"
                            : modelStatus?.loaded
                            ? `Loaded on ${modelStatus.device}`
                            : "Idle"}
                        </span>
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={refreshSystem}
                    title="Refresh"
                    className="w-9 h-9 rounded-lg bg-white/10 text-white flex items-center justify-center hover:bg-white/20 transition-colors cursor-pointer shrink-0"
                  >
                    <Icon name="refresh" size={18} />
                  </button>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
                  <div className="bg-white/5 rounded-xl p-3">
                    <div className="text-[10px] uppercase tracking-wider text-zinc-400">Size</div>
                    <div className="text-sm font-semibold mt-1">
                      {modelStatus?.checkpoint_size_gb ?? "—"} GB
                    </div>
                  </div>
                  <div className="bg-white/5 rounded-xl p-3">
                    <div className="text-[10px] uppercase tracking-wider text-zinc-400">Load time</div>
                    <div className="text-sm font-semibold mt-1">
                      {modelStatus?.load_time_s ? `${modelStatus.load_time_s}s` : "—"}
                    </div>
                  </div>
                  <div className="bg-white/5 rounded-xl p-3">
                    <div className="text-[10px] uppercase tracking-wider text-zinc-400">CUDA</div>
                    <div className="text-sm font-semibold mt-1">
                      {system?.cuda_available ? system.cuda_version : "Off"}
                    </div>
                  </div>
                  <div className="bg-white/5 rounded-xl p-3">
                    <div className="text-[10px] uppercase tracking-wider text-zinc-400">Target</div>
                    <div className="text-sm font-semibold mt-1 uppercase">
                      {system?.recommended.device ?? "—"}
                    </div>
                  </div>
                </div>
              </section>

              {/* Model Actions Row */}
              <section className="bg-[#fafafa] rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="text-xs font-medium text-zinc-600">Runtime device</div>
                <div className="flex flex-wrap items-center gap-2">
                  {system?.cuda_available && (
                    <button
                      type="button"
                      disabled={busyModelAction || !backendOnline}
                      onClick={() => handleLoadModel("cuda:0")}
                      className="h-9 px-4 rounded-lg bg-black text-white text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-800 disabled:bg-zinc-200 disabled:text-zinc-400 transition-colors cursor-pointer"
                    >
                      <Icon name="developer_board" size={16} />
                      Load CUDA
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={busyModelAction || !backendOnline}
                    onClick={() => handleLoadModel("cpu")}
                    className="h-9 px-4 rounded-lg bg-white text-black text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-200/70 disabled:text-zinc-400 transition-colors cursor-pointer"
                  >
                    <Icon name="memory" size={16} />
                    Load CPU
                  </button>
                  {modelStatus?.loaded && (
                    <button
                      type="button"
                      disabled={busyModelAction}
                      onClick={handleUnloadModel}
                      className="h-9 px-4 rounded-lg bg-white text-black text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-200/70 transition-colors cursor-pointer"
                    >
                      <Icon name="eject" size={16} />
                      Unload
                    </button>
                  )}
                </div>
              </section>

              {/* Hardware Cards */}
              {system ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* GPU Card */}
                  <section className="bg-[#fafafa] rounded-2xl p-5 flex flex-col gap-4">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Icon name="developer_board" size={18} className="text-black" />
                        <h2 className="text-sm font-semibold">GPU</h2>
                      </div>
                      {system.gpus[0] && (
                        <span className="text-[11px] font-medium px-2 py-0.5 rounded-md bg-white text-zinc-600">
                          SM {system.gpus[0].compute_capability}
                        </span>
                      )}
                    </div>

                    {system.gpus.length > 0 ? (
                      system.gpus.map((gpu) => {
                        const pct = Math.min(
                          100,
                          Math.round((gpu.vram_used_gb / Math.max(gpu.vram_total_gb, 0.1)) * 100)
                        );
                        return (
                          <div key={gpu.index} className="space-y-3">
                            <div className="text-xs font-medium text-zinc-700 truncate">
                              {gpu.name}
                            </div>
                            <div className="space-y-1.5">
                              <div className="flex items-baseline justify-between">
                                <span className="text-xl font-semibold tracking-tight">
                                  {gpu.vram_used_gb}
                                  <span className="text-xs font-medium text-zinc-400 ml-1">
                                    / {gpu.vram_total_gb} GB
                                  </span>
                                </span>
                                <span className="text-xs font-medium text-zinc-500">{pct}%</span>
                              </div>
                              <div className="w-full h-2 bg-zinc-200 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-black rounded-full transition-all duration-300"
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                            <div className="text-[11px] text-zinc-400 pt-1">
                              VRAM free: {gpu.vram_free_gb} GB
                            </div>
                          </div>
                        );
                      })
                    ) : (
                      <div className="text-xs text-zinc-500">No CUDA GPU detected</div>
                    )}
                  </section>

                  {/* CPU & RAM Card */}
                  <section className="bg-[#fafafa] rounded-2xl p-5 flex flex-col gap-4">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Icon name="memory" size={18} className="text-black" />
                        <h2 className="text-sm font-semibold">CPU & RAM</h2>
                      </div>
                      <span className="text-[11px] font-medium px-2 py-0.5 rounded-md bg-white text-zinc-600">
                        {system.cpu.cores_physical}P / {system.cpu.cores_logical}T
                      </span>
                    </div>

                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <div className="flex items-baseline justify-between">
                          <span className="text-xl font-semibold tracking-tight">
                            {system.ram.used_gb}
                            <span className="text-xs font-medium text-zinc-400 ml-1">
                              / {system.ram.total_gb} GB
                            </span>
                          </span>
                          <span className="text-xs font-medium text-zinc-500">
                            {system.ram.usage_percent}%
                          </span>
                        </div>
                        <div className="w-full h-2 bg-zinc-200 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-black rounded-full transition-all duration-300"
                            style={{ width: `${system.ram.usage_percent}%` }}
                          />
                        </div>
                      </div>

                      <div className="flex items-center justify-between text-[11px] text-zinc-500 pt-1">
                        <span>CPU load: {system.cpu.usage_percent}%</span>
                        <span>PyTorch {system.torch.split("+")[0]}</span>
                      </div>
                      <div className="text-[11px] text-zinc-400">{system.os}</div>
                    </div>
                  </section>
                </div>
              ) : (
                <div className="bg-[#fafafa] rounded-2xl p-6 text-xs text-zinc-500 text-center">
                  Backend offline
                </div>
              )}
              {/* Legal & About */}
              <section className="bg-[#fafafa] rounded-2xl p-2 flex flex-col">
                <button
                  type="button"
                  onClick={() => setLegalModal("privacy")}
                  className="w-full flex items-center justify-between px-3.5 py-3 rounded-xl text-xs font-medium text-black hover:bg-zinc-200/60 transition-colors cursor-pointer"
                >
                  <span className="flex items-center gap-2.5">
                    <Icon name="privacy_tip" size={17} className="text-zinc-600" />
                    Privacy Policy
                  </span>
                  <Icon name="chevron_right" size={16} className="text-zinc-400" />
                </button>
                <button
                  type="button"
                  onClick={() => setLegalModal("terms")}
                  className="w-full flex items-center justify-between px-3.5 py-3 rounded-xl text-xs font-medium text-black hover:bg-zinc-200/60 transition-colors cursor-pointer"
                >
                  <span className="flex items-center gap-2.5">
                    <Icon name="description" size={17} className="text-zinc-600" />
                    Terms & Conditions
                  </span>
                  <Icon name="chevron_right" size={16} className="text-zinc-400" />
                </button>
                <button
                  type="button"
                  onClick={() => setLegalModal("mit")}
                  className="w-full flex items-center justify-between px-3.5 py-3 rounded-xl text-xs font-medium text-black hover:bg-zinc-200/60 transition-colors cursor-pointer"
                >
                  <span className="flex items-center gap-2.5">
                    <Icon name="balance" size={17} className="text-zinc-600" />
                    MIT License
                  </span>
                  <span className="flex items-center gap-1 text-[11px] text-zinc-400">
                    Free
                    <Icon name="chevron_right" size={16} />
                  </span>
                </button>
              </section>

              {/* Credits */}
              <section className="bg-[#fafafa] rounded-2xl p-5 flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-0.5">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-400">
                    Developed by
                  </div>
                  <div className="text-sm font-semibold text-black">Shaheel Hassan</div>
                </div>
                <div className="flex items-center gap-2">
                  <a
                    href="https://github.com/shaheelhassan"
                    target="_blank"
                    rel="noreferrer"
                    className="h-9 px-3.5 rounded-lg bg-black text-white text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-800 transition-colors"
                  >
                    <Icon name="code" size={15} />
                    github.com/shaheelhassan
                  </a>
                  <a
                    href="https://github.com/shaheelhassan/MeshX"
                    target="_blank"
                    rel="noreferrer"
                    className="h-9 px-3.5 rounded-lg bg-white text-black text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-200/70 transition-colors"
                  >
                    <Icon name="open_in_new" size={15} />
                    MeshX
                  </a>
                </div>
              </section>
            </div>
          </div>
        )}
      </main>

      {/* Create Draft Modal */}
      {createDraftOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setCreateDraftOpen(false)}
        >
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              await handleCreateDraft();
              setCreateDraftOpen(false);
            }}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm bg-white rounded-2xl p-5 space-y-4 shadow-xl"
          >
            <h2 className="text-sm font-semibold">Create draft</h2>
            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-xs font-medium text-zinc-600">Name</label>
                <input
                  type="text"
                  autoFocus
                  value={newDraftName}
                  onChange={(e) => setNewDraftName(e.target.value)}
                  placeholder="Draft name"
                  className="w-full h-10 px-3 rounded-lg bg-[#f4f4f5] text-xs font-medium outline-none"
                />
              </div>
              <div className="space-y-1">
                <label className="text-xs font-medium text-zinc-600">Description</label>
                <textarea
                  rows={3}
                  value={newDraftDesc}
                  onChange={(e) => setNewDraftDesc(e.target.value)}
                  placeholder="Optional note"
                  className="w-full px-3 py-2 rounded-lg bg-[#f4f4f5] text-xs outline-none resize-none"
                />
              </div>
            </div>
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setCreateDraftOpen(false)}
                className="h-9 px-4 rounded-lg bg-[#f4f4f5] text-xs font-medium text-black hover:bg-zinc-200 transition-colors cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="h-9 px-4 rounded-lg bg-black text-xs font-medium text-white hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                Create
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Draft Context Menu (•••) */}
      {draftMenu && (
        <div
          className="fixed inset-0 z-50"
          onClick={() => setDraftMenu(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{ top: draftMenu.y, left: draftMenu.x }}
            className="fixed w-48 bg-white rounded-2xl p-1.5 shadow-[0_12px_36px_rgba(0,0,0,0.14)] text-xs"
          >
            <button
              type="button"
              onClick={() => handleTogglePinDraft(draftMenu.draft)}
              className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-zinc-800 hover:bg-zinc-100 transition-colors cursor-pointer"
            >
              <Icon
                name={draftMenu.draft.pinned ? "keep_off" : "keep"}
                size={16}
                className="text-zinc-600"
              />
              <span>{draftMenu.draft.pinned ? "Unpin" : "Pin"}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                const d = draftMenu.draft;
                setDraftMenu(null);
                setEditingDraft({
                  id: d.id,
                  name: d.name,
                  description: d.description || "",
                });
              }}
              className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-zinc-800 hover:bg-zinc-100 transition-colors cursor-pointer"
            >
              <Icon name="edit" size={16} className="text-zinc-600" />
              <span>Rename</span>
            </button>
            <button
              type="button"
              onClick={() => handleDuplicateDraft(draftMenu.draft)}
              className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-zinc-800 hover:bg-zinc-100 transition-colors cursor-pointer"
            >
              <Icon name="content_copy" size={16} className="text-zinc-600" />
              <span>Duplicate</span>
            </button>
            <div className="my-1 h-px bg-zinc-100 mx-2" />
            <button
              type="button"
              onClick={() => handleToggleArchiveDraft(draftMenu.draft)}
              className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-zinc-800 hover:bg-zinc-100 transition-colors cursor-pointer"
            >
              <Icon
                name={draftMenu.draft.archived ? "unarchive" : "archive"}
                size={16}
                className="text-zinc-600"
              />
              <span>{draftMenu.draft.archived ? "Unarchive" : "Archive"}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                const d = draftMenu.draft;
                setDraftMenu(null);
                setConfirmDelete({ type: "draft", id: d.id, name: d.name });
              }}
              className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-black font-medium hover:bg-zinc-100 transition-colors cursor-pointer"
            >
              <Icon name="delete" size={16} className="text-black" />
              <span>Delete</span>
            </button>
          </div>
        </div>
      )}

      {/* Edit Draft Modal (Name + Description) */}
      {editingDraft && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setEditingDraft(null)}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSaveDraftEdit();
            }}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm bg-white rounded-2xl p-5 space-y-4 shadow-xl"
          >
            <h2 className="text-sm font-semibold">Edit draft</h2>
            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-xs font-medium text-zinc-600">Name</label>
                <input
                  type="text"
                  autoFocus
                  value={editingDraft.name}
                  onChange={(e) =>
                    setEditingDraft({ ...editingDraft, name: e.target.value })
                  }
                  className="w-full h-10 px-3 rounded-xl bg-[#f4f4f5] text-xs font-medium outline-none"
                />
              </div>
              <div className="space-y-1">
                <label className="text-xs font-medium text-zinc-600">Description</label>
                <textarea
                  rows={3}
                  value={editingDraft.description}
                  onChange={(e) =>
                    setEditingDraft({ ...editingDraft, description: e.target.value })
                  }
                  placeholder="Optional note"
                  className="w-full px-3 py-2 rounded-xl bg-[#f4f4f5] text-xs outline-none resize-none"
                />
              </div>
            </div>
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setEditingDraft(null)}
                className="h-9 px-4 rounded-xl bg-[#f4f4f5] text-xs font-medium text-black hover:bg-zinc-200 transition-colors cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="h-9 px-4 rounded-xl bg-black text-xs font-medium text-white hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                Save
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Legal / License Modal */}
      {legalModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setLegalModal(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-lg max-h-[80vh] bg-white rounded-2xl p-5 flex flex-col gap-4 shadow-xl"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">
                {legalModal === "privacy"
                  ? "Privacy Policy"
                  : legalModal === "terms"
                  ? "Terms & Conditions"
                  : "MIT License"}
              </h2>
              <button
                type="button"
                onClick={() => setLegalModal(null)}
                className="w-8 h-8 rounded-lg bg-[#f4f4f5] flex items-center justify-center hover:bg-zinc-200 transition-colors cursor-pointer"
              >
                <Icon name="close" size={16} />
              </button>
            </div>

            <div className="overflow-y-auto text-xs text-zinc-600 leading-relaxed space-y-3 pr-1">
              {legalModal === "privacy" && (
                <>
                  <p className="font-medium text-black">Last updated: December 31, 2026</p>
                  <p>
                    MeshX runs locally on your computer. Uploaded reference images, generated 3D
                    models (.glb / .obj), and draft metadata are stored directly in your local
                    workspace (`backend/outputs/`).
                  </p>
                  <p>
                    No images, models, or usage analytics are transmitted to external servers by
                    MeshX. Deleting a draft or model permanently removes its files from local disk.
                  </p>
                </>
              )}

              {legalModal === "terms" && (
                <>
                  <p className="font-medium text-black">Last updated: December 31, 2026</p>
                  <p>
                    MeshX is provided as-is under the MIT License for personal, educational, and
                    commercial use. You are responsible for ensuring you have the right to process
                    any reference images you upload.
                  </p>
                  <p>
                    The developers are not liable for any damages, data loss, or hardware strain
                    arising from local model execution.
                  </p>
                </>
              )}

              {legalModal === "mit" && (
                <pre className="whitespace-pre-wrap font-sans text-xs text-zinc-700 leading-relaxed">
{`MIT License

Copyright (c) 2026 Shaheel Hassan

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.`}
                </pre>
              )}
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => setLegalModal(null)}
                className="h-9 px-4 rounded-lg bg-black text-white text-xs font-medium hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Delete Confirmation Popup */}
      {confirmDelete && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
          onClick={() => setConfirmDelete(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-xs bg-white rounded-2xl p-5 space-y-4 shadow-xl"
          >
            <div className="space-y-1">
              <h2 className="text-sm font-semibold">Are you sure you want to delete?</h2>
              <p className="text-xs text-zinc-500 truncate">{confirmDelete.name}</p>
            </div>
            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmDelete(null)}
                className="h-9 px-4 rounded-xl bg-[#f4f4f5] text-xs font-medium text-black hover:bg-zinc-200 transition-colors cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                className="h-9 px-4 rounded-xl bg-black text-xs font-medium text-white hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
