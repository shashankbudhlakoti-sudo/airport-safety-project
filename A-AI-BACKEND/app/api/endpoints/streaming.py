import subprocess
import shutil
import signal
import os
from pathlib import Path
from typing import List, Optional, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.ai_engine import ai_engine
from app.core.config import settings

router = APIRouter()

# Directory where HLS segments/playlists get written, served via the
# existing StaticFiles mount at /data (see main.py: app.mount("/data", ...))
HLS_DIR = settings.DATA_DIR / "hls"
HLS_DIR.mkdir(parents=True, exist_ok=True)

# Tracks running ffmpeg processes per camera_id so we can stop/restart them
# and avoid launching duplicate transcoders for the same camera.
_active_processes: Dict[str, subprocess.Popen] = {}

# Cached result of the NVENC availability check (None = not checked yet)
_nvenc_available: Optional[bool] = None

# Cached GPU VRAM in MiB (None = not checked yet). Used to auto-pick a safe
# hls_list_size per-machine instead of needing a manually-edited/swapped
# file when moving between laptops with very different GPUs (e.g. the old
# RTX 3050 6GB dev laptop vs. the RTX 4090 16GB ASUS Scar 16).
_gpu_vram_mb: Optional[int] = None


class StreamInfo(BaseModel):
    camera_id: str
    hls_url: str
    status: str
    with_detection: Optional[bool] = False


class StreamStatusResponse(BaseModel):
    active_streams: List[StreamInfo]


def _hls_url_for(camera_id: str) -> str:
    return f"/data/hls/{camera_id}/stream.m3u8"


def _is_process_alive(camera_id: str) -> bool:
    proc = _active_processes.get(camera_id)
    return proc is not None and proc.poll() is None


def _check_nvenc_available() -> bool:
    """
    Detect whether ffmpeg's h264_nvenc encoder can actually be used on this
    machine (driver + ffmpeg build support). Result is cached after the
    first check since the driver/hardware doesn't change at runtime.

    We don't just check `nvidia-smi` driver version here - we do a real
    tiny test encode, since driver version alone doesn't guarantee the
    ffmpeg build has nvenc support compiled in.
    """
    global _nvenc_available
    if _nvenc_available is not None:
        return _nvenc_available

    if shutil.which("ffmpeg") is None:
        _nvenc_available = False
        return False

    try:
        test_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=size=256x256:rate=1:duration=1",
            "-c:v", "h264_nvenc", "-f", "null", "-",
        ]
        result = subprocess.run(test_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=15)
        _nvenc_available = result.returncode == 0
    except Exception:
        _nvenc_available = False

    if _nvenc_available:
        print("[streaming] h264_nvenc is available - GPU encoding will be used for new streams")
    else:
        print("[streaming] h264_nvenc is NOT available - falling back to CPU (libx264) encoding")

    return _nvenc_available


def _get_gpu_vram_mb() -> int:
    """
    Query total VRAM (MiB) of GPU 0 via nvidia-smi. Cached after first call.
    Returns 0 if nvidia-smi isn't available or the query fails (treated as
    "assume weak/no GPU" by the caller, so we stay on the safe/larger
    hls_list_size).
    """
    global _gpu_vram_mb
    if _gpu_vram_mb is not None:
        return _gpu_vram_mb

    if shutil.which("nvidia-smi") is None:
        _gpu_vram_mb = 0
        return 0

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, text=True,
        )
        first_line = result.stdout.strip().splitlines()[0].strip()
        _gpu_vram_mb = int(first_line)
    except Exception:
        _gpu_vram_mb = 0

    return _gpu_vram_mb


def _pick_hls_list_size_for_gpu() -> int:
    """
    Choose a live-window size (number of hls_time=1s segments) based on
    available VRAM, so the same file behaves correctly whether it's running
    on a high-end laptop (e.g. RTX 4090 16GB) or a lower-VRAM one (e.g. RTX
    3050 6GB) without needing to hand-edit this file per machine.

    - VRAM >= 10000 MiB (roughly 10GB+, e.g. RTX 4080/4090 class): NVENC has
      dedicated hardware fully separate from CUDA inference load, encode
      timing stays consistent even under full AI-detection load -> safe to
      use a tighter ~2s window for lower latency.
    - Below that (e.g. RTX 3050/3060 laptop GPUs, where NVENC can compete
      more with concurrent CUDA inference under load): keep the larger ~4s
      cushion to avoid the stalling/buffering that was the original reason
      hls_list_size was raised from 2 to 4.
    """
    vram_mb = _get_gpu_vram_mb()
    if vram_mb >= 10000:
        return 2
    return 4


def _start_ffmpeg(camera_id: str, rtsp_url: str) -> subprocess.Popen:
    if shutil.which("ffmpeg") is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "ffmpeg is not installed or not on PATH. Install it and "
                "make sure `ffmpeg -version` works in this terminal."
            ),
        )

    camera_hls_dir = HLS_DIR / camera_id
    camera_hls_dir.mkdir(parents=True, exist_ok=True)
    playlist_path = camera_hls_dir / "stream.m3u8"

    # Camera source is 30fps, but we cap ffmpeg's OUTPUT to 15fps (see -r 15
    # below) to roughly halve encoding work. GOP must match the OUTPUT fps,
    # not the source fps, so keyframes still land on segment boundaries.
    fps = 15
    gop = fps * 1  # 1-second GOP so every 1s HLS segment starts on a keyframe

    cmd = [
        "ffmpeg",
        "-rtsp_transport", "tcp",
        "-i", rtsp_url,
        "-an",
        "-vf", "scale=960:-2,fps=15",     # downscale AND convert to 15fps together in one filter graph pass
        "-fps_mode", "cfr",               # force smooth constant-frame-rate output (prevents bursty/uneven frame drops)
        "-c:v", "libx264",
        "-preset", "ultrafast",          # was "veryfast" -> faster still, less CPU-bound lag
        "-tune", "zerolatency",
        "-g", str(gop),                  # keyframe every 1s
        "-keyint_min", str(gop),
        "-sc_threshold", "0",            # disable scene-cut keyframes (keeps GOP regular)
        "-b:v", "1500k",                 # cap bitrate so encoding time stays predictable
        "-maxrate", "1500k",
        "-bufsize", "3000k",
        "-f", "hls",
        "-hls_time", "1",                # keep at 1s -- with fps=15 this is a clean 15-frame GOP; a 0.5s segment would mean a fractional 7.5-frame GOP, which risks keyframe misalignment
        "-hls_list_size", "4",           # CPU (libx264/ultrafast) fallback path only. Left at 4
                                          # (~4s live window) as a safety cushion for weaker/CPU-bound
                                          # machines where encode time can occasionally lag behind
                                          # real-time. NOT used on the new ASUS Scar 16 as long as
                                          # NVENC is available -- see _start_ffmpeg_gpu below, which is
                                          # the path that actually runs on that machine and has a lower
                                          # value for reduced latency.
        "-hls_flags", "delete_segments+omit_endlist+independent_segments",
        "-y",
        str(playlist_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _active_processes[camera_id] = proc
    return proc


def _start_ffmpeg_gpu(camera_id: str, rtsp_url: str) -> subprocess.Popen:
    """
    GPU-accelerated version using NVDEC (decode) + NVENC (encode). Frees the
    CPU almost entirely for this stream, which matters a lot when the AI
    engine (YOLO + face recognition) is competing for the same CPU cores.
    Only called when _check_nvenc_available() has confirmed nvenc works.

    TUNED FOR: ASUS ROG Strix Scar 16 (RTX 4090, i9-14900HX, 32GB RAM).
    ------------------------------------------------------------------
    On the previous laptop (RTX 3050 6GB), NVENC encoding and the AI
    engine's CUDA inference (YOLO + InsightFace) were competing for the
    same limited GPU, which is part of why hls_list_size was raised to 4
    (a bigger live-window cushion to avoid stalling if encoding ever fell
    behind). The RTX 4090 has dedicated NVENC/NVDEC hardware blocks that
    are physically separate from the CUDA cores used for AI inference, so
    video encoding and AI detection no longer meaningfully contend with
    each other for the same silicon - encode timing should stay far more
    consistent even under full attendance-detection load across multiple
    cameras.

    That removes the main reason for the larger buffer, so hls_list_size
    is lowered here (GPU path only) from 4 to 2, cutting the live window
    from ~4s down to ~2s and reducing player-side lag accordingly. If you
    ever see stalling/buffering return on this path specifically, that's
    the first value to raise back up (try 3 before going back to 4).
    """
    if shutil.which("ffmpeg") is None:
        raise HTTPException(status_code=500, detail="ffmpeg is not installed or not on PATH.")

    camera_hls_dir = HLS_DIR / camera_id
    camera_hls_dir.mkdir(parents=True, exist_ok=True)
    playlist_path = camera_hls_dir / "stream.m3u8"

    fps = 15
    gop = fps * 1
    list_size = _pick_hls_list_size_for_gpu()
    preset = "p2" if _get_gpu_vram_mb() >= 10000 else "p1"

    print(
        f"[streaming] GPU VRAM detected: {_get_gpu_vram_mb()}MiB -> "
        f"using hls_list_size={list_size}, nvenc preset={preset}"
    )

    cmd = [
        "ffmpeg",
        "-hwaccel", "cuda",
        "-hwaccel_output_format", "cuda",   # keep decoded frames on the GPU, avoid a GPU->CPU->GPU copy
        "-rtsp_transport", "tcp",
        "-i", rtsp_url,
        "-an",
        "-vf", f"scale_cuda=960:-2,fps={fps}",  # GPU-based scaling + fps conversion
        "-c:v", "h264_nvenc",               # GPU encoder instead of libx264
        "-preset", preset,                  # p1 (fastest) on lower-VRAM GPUs; p2 (still very fast,
                                             # slightly better quality) on 10GB+ GPUs that have headroom
        "-tune", "ll",                      # low-latency tuning
        "-g", str(gop),
        "-keyint_min", str(gop),
        "-b:v", "1500k",
        "-maxrate", "1500k",
        "-bufsize", "3000k",
        "-f", "hls",
        "-hls_time", "1",
        "-hls_list_size", str(list_size),   # auto-picked: ~2s window on 10GB+ GPUs (e.g. RTX 4090,
                                             # dedicated NVENC hardware separate from CUDA inference),
                                             # ~4s cushion on lower-VRAM GPUs (e.g. RTX 3050) where
                                             # NVENC can compete more with concurrent AI inference load.
                                             # See _pick_hls_list_size_for_gpu() for the reasoning.
        "-hls_flags", "delete_segments+omit_endlist+independent_segments",
        "-y",
        str(playlist_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _active_processes[camera_id] = proc
    return proc


def _start_ffmpeg_auto(camera_id: str, rtsp_url: str) -> subprocess.Popen:
    """Use GPU encoding if available, otherwise fall back to CPU."""
    if _check_nvenc_available():
        try:
            return _start_ffmpeg_gpu(camera_id, rtsp_url)
        except Exception as e:
            print(f"[streaming] GPU path failed to start ({e}), falling back to CPU for camera {camera_id}")
            return _start_ffmpeg(camera_id, rtsp_url)
    return _start_ffmpeg(camera_id, rtsp_url)


def _stop_ffmpeg(camera_id: str):
    proc = _active_processes.get(camera_id)
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    _active_processes.pop(camera_id, None)

    camera_hls_dir = HLS_DIR / camera_id
    if camera_hls_dir.exists():
        shutil.rmtree(camera_hls_dir, ignore_errors=True)


@router.get("/", response_model=StreamStatusResponse)
async def get_stream_status():
    active_streams = []
    for camera_id in list(_active_processes.keys()):
        if _is_process_alive(camera_id):
            active_streams.append(
                StreamInfo(
                    camera_id=camera_id,
                    hls_url=_hls_url_for(camera_id),
                    status="active",
                )
            )
        else:
            _active_processes.pop(camera_id, None)
    return StreamStatusResponse(active_streams=active_streams)


@router.get("/stream-urls", response_model=List[StreamInfo])
async def get_stream_urls():
    status = await get_stream_status()
    return status.active_streams


@router.post("/start/{camera_id}", response_model=StreamInfo)
async def start_stream(camera_id: str, with_detection: bool = False):
    if camera_id not in ai_engine.cameras:
        raise HTTPException(status_code=404, detail="Camera not found")

    is_active = ai_engine.camera_active_status_cache.get(camera_id, False)
    if not is_active:
        raise HTTPException(
            status_code=400,
            detail="Camera stream is not currently reachable/validated as active",
        )

    if not _is_process_alive(camera_id):
        camera_data = ai_engine.cameras.get(camera_id, {})
        rtsp_url = camera_data.get("rtsp_url")
        if not rtsp_url:
            raise HTTPException(status_code=400, detail="Camera has no rtsp_url configured")
        _start_ffmpeg_auto(camera_id, rtsp_url)

    return StreamInfo(
        camera_id=camera_id,
        hls_url=_hls_url_for(camera_id),
        status="active",
        with_detection=with_detection,
    )


@router.post("/stop/{camera_id}")
async def stop_stream(camera_id: str):
    if camera_id not in ai_engine.cameras:
        raise HTTPException(status_code=404, detail="Camera not found")
    _stop_ffmpeg(camera_id)
    return {"camera_id": camera_id, "status": "stopped"}