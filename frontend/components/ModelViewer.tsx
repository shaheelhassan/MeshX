"use client";

import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { OBJExporter } from "three/examples/jsm/exporters/OBJExporter.js";
import { mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { Icon } from "./Icon";

export type CameraPreset = "front" | "back" | "left" | "right" | "top" | "iso";
export type LightingPreset = "studio" | "soft" | "dramatic" | "sunset" | "flat";
export type ShadingMode = "standard" | "clay" | "normals" | "matcap";

export interface MeshEditState {
  useSolidColor: boolean;
  color: string;
  roughness: number;
  metalness: number;
  opacity: number;
  scale: number;
  rotX: number;
  rotY: number;
  rotZ: number;
  fov: number;
  flatShading: boolean;
  doubleSided: boolean;
  bgColor: string;
  // Step 2: Lighting, shading, shadows & inspection
  lightingPreset: LightingPreset;
  lightIntensity: number;
  lightAngle: number;
  groundShadow: boolean;
  shadingMode: ShadingMode;
  showBBox: boolean;
}

export const DEFAULT_MESH_EDITS: MeshEditState = {
  useSolidColor: false,
  color: "#d4d4d8",
  roughness: 0.72,
  metalness: 0.02,
  opacity: 1,
  scale: 1,
  rotX: 0,
  rotY: 0,
  rotZ: 0,
  fov: 40,
  flatShading: false,
  doubleSided: true,
  bgColor: "#fafafa",
  lightingPreset: "studio",
  lightIntensity: 1,
  lightAngle: 45,
  groundShadow: true,
  shadingMode: "standard",
  showBBox: false,
};

export interface ModelViewerHandle {
  exportGLB: (filename?: string) => Promise<void>;
  exportOBJ: (filename?: string) => void;
  captureSnapshot: (filename?: string, transparent?: boolean) => void;
  recordTurntable: (filename?: string, durationMs?: number) => Promise<void>;
  setCameraPreset: (preset: CameraPreset) => void;
  snapToFloor: () => void;
  toggleFullscreen: () => void;
}

interface ModelViewerProps {
  url: string | null;
  glbUrl?: string | null;
  objUrl?: string | null;
  modelName?: string | null;
  edits?: MeshEditState;
  children?: React.ReactNode;
}

interface LightingConfig {
  hemiSky: number;
  hemiGround: number;
  hemiInt: number;
  keyColor: number;
  keyInt: number;
  keyHeight: number;
  fillColor: number;
  fillInt: number;
  rimColor: number;
  rimInt: number;
}

const LIGHTING_PRESETS: Record<LightingPreset, LightingConfig> = {
  studio: {
    hemiSky: 0xffffff,
    hemiGround: 0xd4d4d8,
    hemiInt: 1.5,
    keyColor: 0xffffff,
    keyInt: 1.8,
    keyHeight: 6,
    fillColor: 0xffffff,
    fillInt: 0.9,
    rimColor: 0xffffff,
    rimInt: 0.7,
  },
  soft: {
    hemiSky: 0xfafafa,
    hemiGround: 0xe4e4e7,
    hemiInt: 2.0,
    keyColor: 0xffffff,
    keyInt: 1.0,
    keyHeight: 7,
    fillColor: 0xf4f4f5,
    fillInt: 1.0,
    rimColor: 0xffffff,
    rimInt: 0.4,
  },
  dramatic: {
    hemiSky: 0x3f3f46,
    hemiGround: 0x18181b,
    hemiInt: 0.5,
    keyColor: 0xffffff,
    keyInt: 2.8,
    keyHeight: 5,
    fillColor: 0xa1a1aa,
    fillInt: 0.3,
    rimColor: 0xe4e4e7,
    rimInt: 1.3,
  },
  sunset: {
    hemiSky: 0xffedd5,
    hemiGround: 0x44403c,
    hemiInt: 1.0,
    keyColor: 0xfdba74,
    keyInt: 2.4,
    keyHeight: 2.8,
    fillColor: 0x93c5fd,
    fillInt: 0.65,
    rimColor: 0xfb923c,
    rimInt: 1.0,
  },
  flat: {
    hemiSky: 0xffffff,
    hemiGround: 0xffffff,
    hemiInt: 2.6,
    keyColor: 0xffffff,
    keyInt: 0.35,
    keyHeight: 6,
    fillColor: 0xffffff,
    fillInt: 0.2,
    rimColor: 0xffffff,
    rimInt: 0.1,
  },
};

/** Generate a smooth procedural studio matcap texture (offline, no downloads). */
function createProceduralMatcap(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;

  ctx.fillStyle = "#52525b";
  ctx.fillRect(0, 0, size, size);

  const base = ctx.createRadialGradient(
    size * 0.42,
    size * 0.36,
    size * 0.04,
    size * 0.5,
    size * 0.5,
    size * 0.52
  );
  base.addColorStop(0, "#ffffff");
  base.addColorStop(0.28, "#d4d4d8");
  base.addColorStop(0.68, "#71717a");
  base.addColorStop(1, "#27272a");
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, size, size);

  // Subtle rim highlight
  const rim = ctx.createRadialGradient(
    size * 0.72,
    size * 0.74,
    size * 0.02,
    size * 0.65,
    size * 0.7,
    size * 0.36
  );
  rim.addColorStop(0, "rgba(255,255,255,0.45)");
  rim.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = rim;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function triggerDownload(blob: Blob, filename: string) {
  const link = document.createElement("a");
  const objUrl = URL.createObjectURL(blob);
  link.href = objUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(objUrl), 500);
}

export const ModelViewer = forwardRef<ModelViewerHandle, ModelViewerProps>(
  function ModelViewer(
    {
      url,
      glbUrl,
      objUrl,
      modelName,
      edits = DEFAULT_MESH_EDITS,
      children,
    },
    ref
  ) {
    const wrapperRef = useRef<HTMLDivElement>(null);
    const containerRef = useRef<HTMLDivElement>(null);
    const sceneRef = useRef<THREE.Scene | null>(null);
    const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
    const gizmoCanvasRef = useRef<HTMLCanvasElement>(null);
    const controlsRef = useRef<OrbitControls | null>(null);
    const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
    const modelRef = useRef<THREE.Group | null>(null);
    const gridRef = useRef<THREE.GridHelper | null>(null);
    const shadowPlaneRef = useRef<THREE.Mesh | null>(null);
    const bboxHelperRef = useRef<THREE.Box3Helper | null>(null);
    const matcapRef = useRef<THREE.CanvasTexture | null>(null);
    const lightsRef = useRef<{
      hemi: THREE.HemisphereLight;
      key: THREE.DirectionalLight;
      fill: THREE.DirectionalLight;
      rim: THREE.DirectionalLight;
    } | null>(null);
    const baseScaleRef = useRef<number>(1);
    const baseCenterRef = useRef<THREE.Vector3>(new THREE.Vector3());
    const floorOffsetRef = useRef<number>(0);
    const editsRef = useRef<MeshEditState>(edits);
    editsRef.current = edits;

    const [bboxDims, setBboxDims] = useState<{ w: string; h: string; d: string } | null>(null);

    const gizmoDragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({
      active: false,
      lastX: 0,
      lastY: 0,
    });

    const [wireframe, setWireframe] = useState(false);
    const [autoRotate, setAutoRotate] = useState(false);
    const [showGrid, setShowGrid] = useState(true);
    const [isFullscreen, setIsFullscreen] = useState(false);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
      const onFsChange = () => {
        setIsFullscreen(document.fullscreenElement === wrapperRef.current);
      };
      document.addEventListener("fullscreenchange", onFsChange);
      return () => document.removeEventListener("fullscreenchange", onFsChange);
    }, []);

    useImperativeHandle(ref, () => ({
      exportGLB: async (filename?: string) => {
        const root = modelRef.current;
        if (!root) return;
        const exporter = new GLTFExporter();
        const name = `${filename || modelName || "model"}-edited.glb`;
        return new Promise<void>((resolve, reject) => {
          exporter.parse(
            root,
            (result) => {
              if (result instanceof ArrayBuffer) {
                triggerDownload(
                  new Blob([result], { type: "model/gltf-binary" }),
                  name
                );
              } else {
                const json = JSON.stringify(result);
                triggerDownload(
                  new Blob([json], { type: "application/json" }),
                  name.replace(/\.glb$/, ".gltf")
                );
              }
              resolve();
            },
            (err) => reject(err),
            { binary: true }
          );
        });
      },

      exportOBJ: (filename?: string) => {
        const root = modelRef.current;
        if (!root) return;
        const exporter = new OBJExporter();
        const text = exporter.parse(root);
        triggerDownload(
          new Blob([text], { type: "text/plain;charset=utf-8" }),
          `${filename || modelName || "model"}-edited.obj`
        );
      },

      captureSnapshot: (filename?: string, transparent = false) => {
        const renderer = rendererRef.current;
        const scene = sceneRef.current;
        const camera = cameraRef.current;
        const grid = gridRef.current;
        if (!renderer || !scene || !camera) return;

        const prevBg = scene.background;
        const prevGridVis = grid ? grid.visible : true;
        const prevAlpha = renderer.getClearAlpha();

        if (grid) grid.visible = false;
        if (transparent) {
          scene.background = null;
          renderer.setClearAlpha(0);
        }

        renderer.render(scene, camera);
        const dataUrl = renderer.domElement.toDataURL("image/png");

        // Restore immediately
        scene.background = prevBg;
        renderer.setClearAlpha(prevAlpha);
        if (grid) grid.visible = prevGridVis;
        renderer.render(scene, camera);

        const link = document.createElement("a");
        link.href = dataUrl;
        link.download = `${filename || modelName || "model"}.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      },

      recordTurntable: async (filename?: string, durationMs = 4000) => {
        const renderer = rendererRef.current;
        const scene = sceneRef.current;
        const camera = cameraRef.current;
        const controls = controlsRef.current;
        if (!renderer || !scene || !camera || !controls) return;
        if (typeof MediaRecorder === "undefined") {
          throw new Error("MediaRecorder is not supported in this browser.");
        }

        const stream = renderer.domElement.captureStream(30);
        const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
          ? "video/webm;codecs=vp9"
          : "video/webm";
        const recorder = new MediaRecorder(stream, { mimeType: mime });
        const chunks: Blob[] = [];

        recorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) chunks.push(ev.data);
        };

        const done = new Promise<void>((resolve) => {
          recorder.onstop = () => {
            const blob = new Blob(chunks, { type: "video/webm" });
            triggerDownload(blob, `${filename || modelName || "model"}-turntable.webm`);
            resolve();
          };
        });

        const prevPos = camera.position.clone();
        const prevTarget = controls.target.clone();
        const prevAuto = controls.autoRotate;
        const offset = prevPos.clone().sub(prevTarget);
        const baseSpherical = new THREE.Spherical().setFromVector3(offset);

        controls.autoRotate = false;
        recorder.start();

        const start = performance.now();
        await new Promise<void>((resolve) => {
          const stepFrame = (now: number) => {
            const t = Math.min(1, (now - start) / durationMs);
            const sph = baseSpherical.clone();
            sph.theta += t * Math.PI * 2;
            const nextOffset = new THREE.Vector3().setFromSpherical(sph);
            camera.position.copy(prevTarget).add(nextOffset);
            camera.lookAt(prevTarget);
            renderer.render(scene, camera);
            if (t < 1) {
              requestAnimationFrame(stepFrame);
            } else {
              resolve();
            }
          };
          requestAnimationFrame(stepFrame);
        });

        recorder.stop();
        await done;

        // Restore camera cleanly
        camera.position.copy(prevPos);
        controls.target.copy(prevTarget);
        controls.autoRotate = prevAuto;
        controls.update();
      },

      setCameraPreset: (preset: CameraPreset) => {
        const camera = cameraRef.current;
        const controls = controlsRef.current;
        if (!camera || !controls) return;
        const dist = camera.position.distanceTo(controls.target) || 3.8;
        controls.autoRotate = false;
        setAutoRotate(false);

        const dirs: Record<CameraPreset, THREE.Vector3> = {
          front: new THREE.Vector3(0, 0, 1),
          back: new THREE.Vector3(0, 0, -1),
          left: new THREE.Vector3(-1, 0, 0),
          right: new THREE.Vector3(1, 0, 0),
          top: new THREE.Vector3(0, 1, 0),
          iso: new THREE.Vector3(0.6, 0.4, 0.7).normalize(),
        };
        const dir = dirs[preset];
        camera.position.copy(controls.target).addScaledVector(dir, dist);
        if (preset === "top") {
          camera.up.set(0, 0, -1);
        } else {
          camera.up.set(0, 1, 0);
        }
        controls.update();
      },

      snapToFloor: () => {
        const root = modelRef.current;
        const grid = gridRef.current;
        const shadowPlane = shadowPlaneRef.current;
        if (!root) return;
        const box = new THREE.Box3().setFromObject(root);
        const gridY = grid ? grid.position.y : -1.0;
        const delta = gridY - box.min.y;
        floorOffsetRef.current += delta;
        root.position.y += delta;
        if (bboxHelperRef.current) {
          bboxHelperRef.current.box.setFromObject(root);
        }
        if (shadowPlane) shadowPlane.position.y = gridY + 0.002;
      },

      toggleFullscreen: () => {
        const el = wrapperRef.current;
        if (!el) return;
        if (document.fullscreenElement === el) {
          document.exitFullscreen().catch(() => {});
        } else {
          el.requestFullscreen().catch(() => {});
        }
      },
    }));

    useEffect(() => {
      const container = containerRef.current;
      if (!container) return;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(editsRef.current.bgColor || "#fafafa");
      sceneRef.current = scene;

      const width = container.clientWidth || 600;
      const height = container.clientHeight || 500;

      const camera = new THREE.PerspectiveCamera(
        editsRef.current.fov || 40,
        width / height,
        0.05,
        100
      );
      camera.position.set(2.4, 1.6, 2.8);
      cameraRef.current = camera;

      const renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance",
      });
      renderer.setSize(width, height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.1;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      container.innerHTML = "";
      container.appendChild(renderer.domElement);
      rendererRef.current = renderer;

      matcapRef.current = createProceduralMatcap();

      // Studio lighting rig (dynamically updated by presets & sliders)
      const hemi = new THREE.HemisphereLight(0xffffff, 0xd4d4d8, 1.5);
      scene.add(hemi);

      const keyLight = new THREE.DirectionalLight(0xffffff, 1.8);
      keyLight.position.set(4, 6, 4);
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(1024, 1024);
      keyLight.shadow.camera.near = 0.5;
      keyLight.shadow.camera.far = 20;
      const sd = 2.8;
      keyLight.shadow.camera.left = -sd;
      keyLight.shadow.camera.right = sd;
      keyLight.shadow.camera.top = sd;
      keyLight.shadow.camera.bottom = -sd;
      keyLight.shadow.bias = -0.0008;
      scene.add(keyLight);

      const fillLight = new THREE.DirectionalLight(0xffffff, 0.9);
      fillLight.position.set(-4, 2, -3);
      scene.add(fillLight);

      const rimLight = new THREE.DirectionalLight(0xffffff, 0.7);
      rimLight.position.set(0, -3, -4);
      scene.add(rimLight);

      lightsRef.current = { hemi, key: keyLight, fill: fillLight, rim: rimLight };

      const grid = new THREE.GridHelper(6, 12, 0x71717a, 0xc4c4cc);
      grid.position.y = -1.0;
      scene.add(grid);
      gridRef.current = grid;

      // Soft ground shadow catcher
      const shadowGeo = new THREE.PlaneGeometry(8, 8);
      const shadowMat = new THREE.ShadowMaterial({ opacity: 0.16 });
      const shadowPlane = new THREE.Mesh(shadowGeo, shadowMat);
      shadowPlane.rotation.x = -Math.PI / 2;
      shadowPlane.position.y = -0.998;
      shadowPlane.receiveShadow = true;
      scene.add(shadowPlane);
      shadowPlaneRef.current = shadowPlane;

      const bboxHelper = new THREE.Box3Helper(new THREE.Box3(), new THREE.Color(0x18181b));
      bboxHelper.visible = false;
      scene.add(bboxHelper);
      bboxHelperRef.current = bboxHelper;

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.06;
      controls.autoRotate = false;
      controls.autoRotateSpeed = 1.4;
      controls.minDistance = 0.8;
      controls.maxDistance = 12;
      controlsRef.current = controls;

      (container as HTMLDivElement & { __scene?: THREE.Scene }).__scene = scene;

      const drawGizmo = () => {
        const canvas = gizmoCanvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        const size = canvas.width;
        const cx = size / 2;
        const cy = size / 2;
        const s = size / 112;
        const radius = size * 0.36;

        ctx.clearRect(0, 0, size, size);

        const invQ = camera.quaternion.clone().invert();
        const axes = [
          { label: "X", dir: new THREE.Vector3(1, 0, 0), color: "#f13a3a", positive: true },
          { label: "-X", dir: new THREE.Vector3(-1, 0, 0), color: "#f13a3a", positive: false },
          { label: "Y", dir: new THREE.Vector3(0, 1, 0), color: "#3abf52", positive: true },
          { label: "-Y", dir: new THREE.Vector3(0, -1, 0), color: "#3abf52", positive: false },
          { label: "Z", dir: new THREE.Vector3(0, 0, 1), color: "#2e84ff", positive: true },
          { label: "-Z", dir: new THREE.Vector3(0, 0, -1), color: "#2e84ff", positive: false },
        ].map((a) => {
          const v = a.dir.clone().applyQuaternion(invQ);
          return { ...a, x: cx + v.x * radius, y: cy - v.y * radius, z: v.z };
        });

        axes.sort((a, b) => a.z - b.z);

        for (const a of axes) {
          const depthFade = a.z < 0 ? 0.55 : 1;

          if (a.positive) {
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(a.x, a.y);
            ctx.strokeStyle = a.color;
            ctx.lineWidth = 2.6 * s;
            ctx.lineCap = "round";
            ctx.globalAlpha = depthFade;
            ctx.stroke();
          }

          const r = (a.positive ? 11 : 7) * s;
          ctx.beginPath();
          ctx.arc(a.x, a.y, r, 0, Math.PI * 2);

          if (a.positive) {
            ctx.globalAlpha = depthFade;
            ctx.fillStyle = a.color;
            ctx.fill();
            ctx.fillStyle = "#ffffff";
            ctx.font = `700 ${10.5 * s}px Poppins, sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(a.label, a.x, a.y + 0.5 * s);
          } else {
            ctx.globalAlpha = a.z < -0.1 ? 0.45 : 0.78;
            ctx.fillStyle = "rgba(255, 255, 255, 0.7)";
            ctx.fill();
            ctx.lineWidth = 1.9 * s;
            ctx.strokeStyle = a.color;
            ctx.stroke();
          }
        }

        ctx.globalAlpha = 0.25;
        ctx.beginPath();
        ctx.arc(cx, cy, 2.2 * s, 0, Math.PI * 2);
        ctx.fillStyle = "#000000";
        ctx.fill();
        ctx.globalAlpha = 1;
      };

      let animId = 0;
      const animate = () => {
        animId = requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
        drawGizmo();
      };
      animate();

      const ro = new ResizeObserver(() => {
        if (!container) return;
        const w = container.clientWidth;
        const h = container.clientHeight;
        if (w > 0 && h > 0) {
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }
      });
      ro.observe(container);

      return () => {
        cancelAnimationFrame(animId);
        ro.disconnect();
        controls.dispose();
        matcapRef.current?.dispose();
        renderer.dispose();
      };
    }, []);

    // Load GLB when URL changes
    useEffect(() => {
      const container = containerRef.current as (HTMLDivElement & { __scene?: THREE.Scene }) | null;
      const scene = container?.__scene;
      if (!scene) return;

      if (modelRef.current) {
        scene.remove(modelRef.current);
        modelRef.current.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            const m = obj as THREE.Mesh;
            m.geometry?.dispose();
            if (Array.isArray(m.material)) m.material.forEach((mat) => mat.dispose());
            else m.material?.dispose();
          }
        });
        modelRef.current = null;
      }

      if (!url) {
        setLoading(false);
        setError(null);
        return;
      }

      setLoading(true);
      setError(null);

      const loader = new GLTFLoader();
      loader.load(
        url,
        (gltf) => {
          const root = gltf.scene;
          const box = new THREE.Box3().setFromObject(root);
          const center = box.getCenter(new THREE.Vector3());
          const size = box.getSize(new THREE.Vector3());
          const maxDim = Math.max(size.x, size.y, size.z) || 1;
          const scale = 2.0 / maxDim;
          baseScaleRef.current = scale;
          baseCenterRef.current.copy(center);

          const curEdits = editsRef.current;
          floorOffsetRef.current = 0;
          const finalScale = scale * curEdits.scale;
          root.scale.setScalar(finalScale);
          root.position.copy(center).multiplyScalar(-finalScale);
          root.rotation.set(
            THREE.MathUtils.degToRad(curEdits.rotX),
            THREE.MathUtils.degToRad(curEdits.rotY),
            THREE.MathUtils.degToRad(curEdits.rotZ)
          );

          root.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const mesh = obj as THREE.Mesh;
              mesh.castShadow = true;
              mesh.receiveShadow = true;
              if (!mesh.geometry.index) {
                const welded = mergeVertices(mesh.geometry, 1e-4);
                welded.computeVertexNormals();
                mesh.geometry.dispose();
                mesh.geometry = welded;
              } else if (!mesh.geometry.attributes.normal) {
                mesh.geometry.computeVertexNormals();
              }

              const existingMat = Array.isArray(mesh.material)
                ? mesh.material[0]
                : mesh.material;
              const stdExisting = existingMat as THREE.MeshStandardMaterial | undefined;
              const bakedMap = stdExisting?.map ?? null;
              const hasVertexColors = !!mesh.geometry.attributes.color;

              if (bakedMap) {
                bakedMap.colorSpace = THREE.SRGBColorSpace;
                bakedMap.needsUpdate = true;
              }

              mesh.userData.__origMap = bakedMap;
              mesh.userData.__hasVertexColors = hasVertexColors;

              mesh.material = new THREE.MeshStandardMaterial({
                map: curEdits.useSolidColor ? null : bakedMap,
                color: curEdits.useSolidColor
                  ? new THREE.Color(curEdits.color)
                  : bakedMap || hasVertexColors
                  ? 0xffffff
                  : 0x27272a,
                vertexColors: !curEdits.useSolidColor && !bakedMap && hasVertexColors,
                roughness: curEdits.roughness,
                metalness: curEdits.metalness,
                transparent: curEdits.opacity < 0.999,
                opacity: curEdits.opacity,
                flatShading: curEdits.flatShading,
                wireframe,
                side: curEdits.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
              });
            }
          });

          scene.add(root);
          modelRef.current = root;

          const scaledBox = new THREE.Box3().setFromObject(root);
          const scaledSize = scaledBox.getSize(new THREE.Vector3());
          setBboxDims({
            w: scaledSize.x.toFixed(2),
            h: scaledSize.y.toFixed(2),
            d: scaledSize.z.toFixed(2),
          });
          if (gridRef.current) {
            gridRef.current.position.y = scaledBox.min.y;
          }
          if (shadowPlaneRef.current) {
            shadowPlaneRef.current.position.y = scaledBox.min.y + 0.002;
          }
          if (bboxHelperRef.current) {
            bboxHelperRef.current.box.copy(scaledBox);
            bboxHelperRef.current.visible = curEdits.showBBox;
          }

          setLoading(false);
        },
        undefined,
        () => {
          setError("Failed to load 3D model");
          setLoading(false);
        }
      );
    }, [url]);

    // Sync live mesh edits (material, shading mode, lighting, shadows, bbox, transform, fov, background)
    useEffect(() => {
      if (sceneRef.current) {
        sceneRef.current.background = new THREE.Color(edits.bgColor || "#fafafa");
      }
      if (cameraRef.current && cameraRef.current.fov !== edits.fov) {
        cameraRef.current.fov = edits.fov;
        cameraRef.current.updateProjectionMatrix();
      }

      // Apply lighting preset + intensity + angle
      if (lightsRef.current) {
        const cfg = LIGHTING_PRESETS[edits.lightingPreset] || LIGHTING_PRESETS.studio;
        const mult = edits.lightIntensity;
        const rad = THREE.MathUtils.degToRad(edits.lightAngle);
        const r = 5.6;

        lightsRef.current.hemi.color.setHex(cfg.hemiSky);
        lightsRef.current.hemi.groundColor.setHex(cfg.hemiGround);
        lightsRef.current.hemi.intensity = cfg.hemiInt * mult;

        lightsRef.current.key.color.setHex(cfg.keyColor);
        lightsRef.current.key.intensity = cfg.keyInt * mult;
        lightsRef.current.key.position.set(
          Math.cos(rad) * r,
          cfg.keyHeight,
          Math.sin(rad) * r
        );
        lightsRef.current.key.castShadow = edits.groundShadow;

        lightsRef.current.fill.color.setHex(cfg.fillColor);
        lightsRef.current.fill.intensity = cfg.fillInt * mult;
        lightsRef.current.fill.position.set(
          -Math.cos(rad) * r * 0.8,
          2,
          -Math.sin(rad) * r * 0.8
        );

        lightsRef.current.rim.color.setHex(cfg.rimColor);
        lightsRef.current.rim.intensity = cfg.rimInt * mult;
      }

      if (shadowPlaneRef.current) {
        shadowPlaneRef.current.visible = edits.groundShadow;
      }

      const root = modelRef.current;
      if (!root) {
        if (bboxHelperRef.current) bboxHelperRef.current.visible = false;
        return;
      }

      const finalScale = baseScaleRef.current * edits.scale;
      root.scale.setScalar(finalScale);
      root.position.set(
        baseCenterRef.current.x * -finalScale,
        baseCenterRef.current.y * -finalScale + floorOffsetRef.current,
        baseCenterRef.current.z * -finalScale
      );
      root.rotation.set(
        THREE.MathUtils.degToRad(edits.rotX),
        THREE.MathUtils.degToRad(edits.rotY),
        THREE.MathUtils.degToRad(edits.rotZ)
      );

      // Update bounding box helper & dimensions
      const updatedBox = new THREE.Box3().setFromObject(root);
      const updatedSize = updatedBox.getSize(new THREE.Vector3());
      setBboxDims({
        w: updatedSize.x.toFixed(2),
        h: updatedSize.y.toFixed(2),
        d: updatedSize.z.toFixed(2),
      });
      if (bboxHelperRef.current) {
        bboxHelperRef.current.box.copy(updatedBox);
        bboxHelperRef.current.visible = edits.showBBox;
      }

      root.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          const origMap = (mesh.userData.__origMap as THREE.Texture | null) ?? null;
          const hasVC = Boolean(mesh.userData.__hasVertexColors);
          const side = edits.doubleSided ? THREE.DoubleSide : THREE.FrontSide;
          const isTransparent = edits.opacity < 0.999;

          if (edits.shadingMode === "normals") {
            const old = mesh.material as THREE.Material;
            if (!(old instanceof THREE.MeshNormalMaterial)) {
              old?.dispose();
              mesh.material = new THREE.MeshNormalMaterial({
                flatShading: edits.flatShading,
                side,
                wireframe,
                transparent: isTransparent,
                opacity: edits.opacity,
              });
            } else {
              old.flatShading = edits.flatShading;
              old.side = side;
              old.wireframe = wireframe;
              old.transparent = isTransparent;
              old.opacity = edits.opacity;
              old.needsUpdate = true;
            }
            return;
          }

          if (edits.shadingMode === "matcap") {
            const old = mesh.material as THREE.Material;
            if (!(old instanceof THREE.MeshMatcapMaterial)) {
              old?.dispose();
              mesh.material = new THREE.MeshMatcapMaterial({
                matcap: matcapRef.current,
                color: edits.useSolidColor ? new THREE.Color(edits.color) : 0xe4e4e7,
                flatShading: edits.flatShading,
                side,
                wireframe,
                transparent: isTransparent,
                opacity: edits.opacity,
              });
            } else {
              old.color.set(edits.useSolidColor ? edits.color : "#e4e4e7");
              old.flatShading = edits.flatShading;
              old.side = side;
              old.wireframe = wireframe;
              old.transparent = isTransparent;
              old.opacity = edits.opacity;
              old.needsUpdate = true;
            }
            return;
          }

          // Standard or Clay mode
          const isClay = edits.shadingMode === "clay";
          let mat = mesh.material as THREE.MeshStandardMaterial;
          if (!(mat instanceof THREE.MeshStandardMaterial)) {
            (mesh.material as THREE.Material)?.dispose?.();
            mat = new THREE.MeshStandardMaterial();
            mesh.material = mat;
          }
          mat.map = isClay || edits.useSolidColor ? null : origMap;
          mat.vertexColors = !isClay && !edits.useSolidColor && !origMap && hasVC;
          mat.color.set(
            isClay
              ? edits.useSolidColor
                ? edits.color
                : "#d4d4d8"
              : edits.useSolidColor
              ? edits.color
              : origMap || hasVC
              ? "#ffffff"
              : "#27272a"
          );
          mat.roughness = isClay ? 0.92 : edits.roughness;
          mat.metalness = isClay ? 0.0 : edits.metalness;
          mat.transparent = isTransparent;
          mat.opacity = edits.opacity;
          mat.flatShading = edits.flatShading;
          mat.side = side;
          mat.wireframe = wireframe;
          mat.needsUpdate = true;
        }
      });
    }, [edits, wireframe]);

    useEffect(() => {
      if (!modelRef.current) return;
      modelRef.current.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mat = (obj as THREE.Mesh).material as THREE.MeshStandardMaterial;
          if (mat) mat.wireframe = wireframe;
        }
      });
    }, [wireframe]);

    useEffect(() => {
      if (controlsRef.current) controlsRef.current.autoRotate = autoRotate;
    }, [autoRotate]);

    useEffect(() => {
      if (gridRef.current) gridRef.current.visible = showGrid;
    }, [showGrid]);

    const resetCamera = () => {
      if (cameraRef.current && controlsRef.current) {
        cameraRef.current.position.set(2.4, 1.6, 2.8);
        cameraRef.current.up.set(0, 1, 0);
        controlsRef.current.target.set(0, 0, 0);
        controlsRef.current.update();
      }
    };

    const toggleFullscreen = () => {
      const el = wrapperRef.current;
      if (!el) return;
      if (document.fullscreenElement === el) {
        document.exitFullscreen().catch(() => {});
      } else {
        el.requestFullscreen().catch(() => {});
      }
    };

    const snapToAxis = (clientX: number, clientY: number) => {
      const canvas = gizmoCanvasRef.current;
      const camera = cameraRef.current;
      const controls = controlsRef.current;
      if (!canvas || !camera || !controls) return;

      const rect = canvas.getBoundingClientRect();
      const dpr = canvas.width / rect.width;
      const px = (clientX - rect.left) * dpr;
      const py = (clientY - rect.top) * dpr;
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      const radius = canvas.width * 0.36;
      const invQ = camera.quaternion.clone().invert();

      const dirs = [
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(-1, 0, 0),
        new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(0, -1, 0),
        new THREE.Vector3(0, 0, 1),
        new THREE.Vector3(0, 0, -1),
      ];

      let best: { dir: THREE.Vector3; dist: number } | null = null;
      for (const d of dirs) {
        const v = d.clone().applyQuaternion(invQ);
        const ax = cx + v.x * radius;
        const ay = cy - v.y * radius;
        const dist = Math.hypot(px - ax, py - ay);
        if (dist < 14 * dpr && (!best || dist < best.dist)) {
          best = { dir: d, dist };
        }
      }

      if (best) {
        const distance = camera.position.distanceTo(controls.target) || 3.8;
        controls.autoRotate = false;
        setAutoRotate(false);
        camera.position.copy(controls.target).addScaledVector(best.dir, distance);
        camera.up.set(
          0,
          Math.abs(best.dir.y) > 0.99 ? 0 : 1,
          Math.abs(best.dir.y) > 0.99 ? (best.dir.y > 0 ? -1 : 1) : 0
        );
        controls.update();
      }
    };

    const handleGizmoPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      gizmoDragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY };
      (e.currentTarget as HTMLCanvasElement & { _startX?: number; _startY?: number })._startX = e.clientX;
      (e.currentTarget as HTMLCanvasElement & { _startX?: number; _startY?: number })._startY = e.clientY;
    };

    const handleGizmoPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!gizmoDragRef.current.active) return;
      const camera = cameraRef.current;
      const controls = controlsRef.current;
      if (!camera || !controls) return;

      const dx = e.clientX - gizmoDragRef.current.lastX;
      const dy = e.clientY - gizmoDragRef.current.lastY;
      gizmoDragRef.current.lastX = e.clientX;
      gizmoDragRef.current.lastY = e.clientY;

      if (Math.abs(dx) > 0 || Math.abs(dy) > 0) {
        controls.autoRotate = false;
        setAutoRotate(false);
        const offset = camera.position.clone().sub(controls.target);
        const spherical = new THREE.Spherical().setFromVector3(offset);
        spherical.theta -= dx * 0.012;
        spherical.phi = Math.max(0.05, Math.min(Math.PI - 0.05, spherical.phi - dy * 0.012));
        offset.setFromSpherical(spherical);
        camera.position.copy(controls.target).add(offset);
        camera.up.set(0, 1, 0);
        controls.update();
      }
    };

    const handleGizmoPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const el = e.currentTarget as HTMLCanvasElement & { _startX?: number; _startY?: number };
      const moved = Math.hypot(
        e.clientX - (el._startX ?? e.clientX),
        e.clientY - (el._startY ?? e.clientY)
      );
      gizmoDragRef.current.active = false;
      if (moved < 5) {
        snapToAxis(e.clientX, e.clientY);
      }
    };

    return (
      <div
        ref={wrapperRef}
        className="relative w-full h-full bg-[#fafafa] rounded-xl overflow-hidden"
      >
        <div ref={containerRef} className="w-full h-full" />

        {children}

        {/* Blender-style interactive XYZ axis gizmo (top-right) */}
        <canvas
          ref={gizmoCanvasRef}
          width={256}
          height={256}
          onPointerDown={handleGizmoPointerDown}
          onPointerMove={handleGizmoPointerMove}
          onPointerUp={handleGizmoPointerUp}
          title="Drag to rotate · Click axis to snap"
          className="absolute top-3 right-3 w-28 h-28 rounded-full hover:bg-black/[0.04] transition-colors cursor-grab active:cursor-grabbing select-none touch-none"
        />

        {!url && !loading && (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-zinc-400">
            <Icon name="deployed_code" size={40} />
            <span className="text-sm font-medium text-zinc-500">No model loaded</span>
          </div>
        )}

        {loading && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/75 backdrop-blur-[1px]">
            <div className="flex items-center gap-2 text-sm font-medium text-black">
              <Icon name="progress_activity" size={18} className="animate-spin" />
              <span>Loading mesh</span>
            </div>
          </div>
        )}

        {error && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/90">
            <span className="text-sm text-black font-medium">{error}</span>
          </div>
        )}

        {/* Bounding box dimensions badge (top-center when enabled) */}
        {edits.showBBox && bboxDims && url && (
          <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 px-2.5 py-1 rounded-md bg-black/80 text-white text-[10px] font-medium tracking-wide">
            {bboxDims.w} × {bboxDims.h} × {bboxDims.d}
          </div>
        )}

        {/* Viewport controls */}
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-1 bg-white rounded-lg p-1 shadow-sm">
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            title="Auto rotate"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
              autoRotate ? "bg-black text-white" : "text-zinc-700 hover:bg-zinc-100"
            }`}
          >
            <Icon name="360" size={16} />
            <span>Spin</span>
          </button>
          <button
            type="button"
            onClick={() => setWireframe((v) => !v)}
            title="Wireframe"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
              wireframe ? "bg-black text-white" : "text-zinc-700 hover:bg-zinc-100"
            }`}
          >
            <Icon name="grid_on" size={16} />
            <span>Wire</span>
          </button>
          <button
            type="button"
            onClick={() => setShowGrid((v) => !v)}
            title="Grid"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
              showGrid ? "bg-black text-white" : "text-zinc-700 hover:bg-zinc-100"
            }`}
          >
            <Icon name="border_outer" size={16} />
            <span>Grid</span>
          </button>
          <button
            type="button"
            onClick={resetCamera}
            title="Reset view"
            className="flex items-center gap-1.5 px-2 py-1.5 rounded-md text-xs font-medium text-zinc-700 hover:bg-zinc-100 transition-colors cursor-pointer"
          >
            <Icon name="center_focus_strong" size={16} />
          </button>
          <button
            type="button"
            onClick={toggleFullscreen}
            title={isFullscreen ? "Exit fullscreen" : "Fullscreen"}
            className="flex items-center gap-1.5 px-2 py-1.5 rounded-md text-xs font-medium text-zinc-700 hover:bg-zinc-100 transition-colors cursor-pointer"
          >
            <Icon name={isFullscreen ? "fullscreen_exit" : "fullscreen"} size={16} />
          </button>

          {glbUrl && objUrl && (
            <>
              <div className="w-px h-5 bg-zinc-200 mx-0.5" />
              <button
                type="button"
                onClick={() => {
                  const root = modelRef.current;
                  if (!root) return;
                  const exporter = new GLTFExporter();
                  const name = `${modelName || "model"}.glb`;
                  exporter.parse(
                    root,
                    (result) => {
                      if (result instanceof ArrayBuffer) {
                        triggerDownload(
                          new Blob([result], { type: "model/gltf-binary" }),
                          name
                        );
                      } else {
                        triggerDownload(
                          new Blob([JSON.stringify(result)], { type: "application/json" }),
                          name.replace(/\.glb$/, ".gltf")
                        );
                      }
                    },
                    () => {},
                    { binary: true }
                  );
                }}
                title="Download GLB (with current edits)"
                className="flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-black text-white text-xs font-medium hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                <Icon name="download" size={15} />
                <span>GLB</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  const root = modelRef.current;
                  if (!root) return;
                  const exporter = new OBJExporter();
                  const text = exporter.parse(root);
                  triggerDownload(
                    new Blob([text], { type: "text/plain;charset=utf-8" }),
                    `${modelName || "model"}.obj`
                  );
                }}
                title="Download OBJ (with current edits)"
                className="flex items-center gap-1 px-2.5 py-1.5 rounded-md bg-zinc-100 text-black text-xs font-medium hover:bg-zinc-200 transition-colors cursor-pointer"
              >
                <Icon name="download" size={15} />
                <span>OBJ</span>
              </button>
            </>
          )}
        </div>
      </div>
    );
  }
);
