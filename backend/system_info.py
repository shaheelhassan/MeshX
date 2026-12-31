import os
import platform
import psutil
import torch
from typing import Dict, Any


def detect_system() -> Dict[str, Any]:
    """Detect GPU/CUDA, CPU, RAM, and compute optimal TripoSR settings."""
    cuda_available = torch.cuda.is_available()
    gpus = []
    recommended_device = "cpu"
    recommended_resolution = 128
    recommended_chunk_size = 4096
    max_vram_gb = 0.0

    if cuda_available:
        device_count = torch.cuda.device_count()
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            total_gb = round(props.total_memory / (1024 ** 3), 2)
            free_bytes, total_bytes = torch.cuda.mem_get_info(i)
            free_gb = round(free_bytes / (1024 ** 3), 2)
            used_gb = round((total_bytes - free_bytes) / (1024 ** 3), 2)
            gpus.append({
                "index": i,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "vram_total_gb": total_gb,
                "vram_free_gb": free_gb,
                "vram_used_gb": used_gb,
                "multi_processor_count": props.multi_processor_count,
            })
            if total_gb > max_vram_gb:
                max_vram_gb = total_gb

        recommended_device = "cuda:0"
        if max_vram_gb >= 10:
            recommended_resolution = 256
            recommended_chunk_size = 16384
        elif max_vram_gb >= 6:
            recommended_resolution = 256
            recommended_chunk_size = 8192
        elif max_vram_gb >= 3.5:
            # 4GB GPUs (e.g. GTX 1050) easily handle large NeRFMLP chunks
            # since the MLP is only 64-wide; keep resolution balanced for 8GB RAM.
            recommended_resolution = 192
            recommended_chunk_size = 16384
        else:
            recommended_device = "cpu"
            recommended_resolution = 128
            recommended_chunk_size = 4096

    vm = psutil.virtual_memory()
    cpu_freq = psutil.cpu_freq()

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if cuda_available else None,
        "cudnn_version": str(torch.backends.cudnn.version()) if cuda_available and torch.backends.cudnn.is_available() else None,
        "gpus": gpus,
        "cpu": {
            "name": platform.processor() or "Unknown CPU",
            "cores_physical": psutil.cpu_count(logical=False) or 1,
            "cores_logical": psutil.cpu_count(logical=True) or 1,
            "usage_percent": psutil.cpu_percent(interval=0.1),
            "freq_mhz": round(cpu_freq.current, 0) if cpu_freq else None,
        },
        "ram": {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "used_gb": round(vm.used / (1024 ** 3), 2),
            "usage_percent": vm.percent,
        },
        "recommended": {
            "device": recommended_device,
            "mc_resolution": recommended_resolution,
            "chunk_size": recommended_chunk_size,
        },
    }


def configure_torch_for_hardware(device_str: str) -> None:
    """Tune PyTorch CPU/CUDA threads and memory behavior for full hardware utilization."""
    logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 4
    torch.set_num_threads(logical_cores)

    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()
