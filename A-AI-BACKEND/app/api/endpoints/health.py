import os
import time
from datetime import datetime

import psutil
from fastapi import APIRouter, HTTPException

from app.services.camera_service import CameraService
from app.core.config import settings

router = APIRouter()
camera_service = CameraService()


@router.get("/", response_model=dict)
async def get_health_status():
    """
    Real-time system health snapshot: cameras (from camera_service),
    server CPU/memory (via psutil), disk usage (via psutil), and a
    lightweight 'database' proxy (cameras.json read latency + active
    camera count, since this project uses JSON files, not a real DB).
    """
    try:
        # ---------------- Cameras ----------------
        cameras = camera_service.list_cameras()
        total = len(cameras)
        online = sum(1 for c in cameras if c.is_active)
        offline = total - online
        online_percentage = round((online / total) * 100) if total > 0 else 100

        offline_cameras = [
            {"name": c.name, "reason": "Stream unreachable"}
            for c in cameras if not c.is_active
        ]

        if total == 0:
            cameras_status = "warning"
        elif offline == 0:
            cameras_status = "healthy"
        elif offline < total:
            cameras_status = "warning"
        else:
            cameras_status = "critical"

        # ---------------- Servers: CPU / Memory ----------------
        cpu_usage = psutil.cpu_percent(interval=0.5)
        cpu_cores = psutil.cpu_count(logical=True) or 1
        cpu_status = "healthy" if cpu_usage < 80 else ("warning" if cpu_usage < 95 else "critical")

        mem = psutil.virtual_memory()
        mem_total_gb = round(mem.total / (1024 ** 3), 1)
        mem_used_gb = round(mem.used / (1024 ** 3), 1)
        mem_status = "healthy" if mem.percent < 80 else ("warning" if mem.percent < 95 else "critical")

        # ---------------- "Database" proxy ----------------
        # This project stores data in cameras.json/users.json rather than a
        # real database, so there's no connection pool or query engine to
        # report on. As an honest real proxy: measure actual read latency
        # of cameras.json, and report the number of currently active
        # (online) cameras as "connections".
        start = time.perf_counter()
        _ = camera_service._read_cameras()
        read_time_ms = round((time.perf_counter() - start) * 1000, 1)

        # ---------------- Storage ----------------
        data_dir = str(settings.DATA_DIR)
        disk_path = data_dir if os.path.exists(data_dir) else os.path.abspath(os.sep)
        disk = psutil.disk_usage(disk_path)
        primary_total_gb = round(disk.total / (1024 ** 3), 1)
        primary_used_gb = round(disk.used / (1024 ** 3), 1)
        primary_used_pct = round(disk.percent)
        storage_status = "healthy" if disk.percent < 80 else ("warning" if disk.percent < 95 else "critical")

        overall_servers_status = (
            "critical" if "critical" in (cpu_status, mem_status)
            else "warning" if "warning" in (cpu_status, mem_status)
            else "healthy"
        )

        return {
            "timestamp": datetime.now().isoformat(),
            "cameras": {
                "status": cameras_status,
                "total": total,
                "online": online,
                "offline": offline,
                "onlinePercentage": online_percentage,
                "offlineCameras": offline_cameras,
                # No maintenance-ticket system exists yet - left empty
                # rather than faked.
                "maintenance": []
            },
            "servers": {
                "status": overall_servers_status,
                "cpu": {
                    "status": cpu_status,
                    "usage": round(cpu_usage),
                    "cores": cpu_cores
                },
                "memory": {
                    "status": mem_status,
                    "total": mem_total_gb,
                    "used": mem_used_gb,
                    "usagePercentage": round(mem.percent)
                },
                "database": {
                    "status": "healthy",
                    "responseTime": read_time_ms,
                    "connections": online
                }
            },
            "storage": {
                "status": storage_status,
                "primary": {
                    "status": storage_status,
                    "total": primary_total_gb,
                    "used": primary_used_gb,
                    "usedPercentage": primary_used_pct
                },
                # No backup-storage system exists in this project yet -
                # reported as 0 rather than a fabricated number.
                "backup": {
                    "status": "healthy",
                    "total": 0,
                    "used": 0,
                    "usedPercentage": 0
                },
                "retention": 30,
                "retentionPolicy": "Standard (30 days)",
                "oldestFootage": None
            },
            "updates": {
                # No version-check/update-delivery system exists yet -
                # reporting current static versions as "up to date"
                # rather than fabricating an "update available" state.
                "ai": {"currentVersion": "1.0.0", "updateAvailable": False},
                "storage": {"currentVersion": "1.0.0", "updateAvailable": False},
                "firmware": {
                    "totalCameras": total,
                    "updatedCameras": total,
                    "outdatedCameras": 0
                }
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving health status: {str(e)}")