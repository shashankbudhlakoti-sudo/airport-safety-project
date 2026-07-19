import sys
import os

# Explicitly register CUDA/cuDNN DLL directories for onnxruntime-gpu.
# Python 3.8+ restricts DLL search paths for C extensions; setting PATH
# in the shell before launching isn't always sufficient - os.add_dll_directory()
# is the reliable way to ensure onnxruntime's internal LoadLibrary calls
# can find these, regardless of which terminal/session started the app.
if os.name == 'nt':
    os.environ["CUDA_PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
    _cuda_dll_dirs = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        r"C:\Users\shash\OneDrive\Desktop\A-AI-BACKEND\.venv\Lib\site-packages\nvidia\cublas\bin",
        r"C:\Users\shash\OneDrive\Desktop\A-AI-BACKEND\.venv\Lib\site-packages\nvidia\cufft\bin",
        r"C:\Users\shash\OneDrive\Desktop\A-AI-BACKEND\.venv\Lib\site-packages\nvidia\cuda_runtime\bin",
    ]
    for _d in _cuda_dll_dirs:
        if os.path.isdir(_d):
            os.add_dll_directory(_d)

# Force RTSP over TCP (fixes corrupted H.264 frames / dropped packets on UDP)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|"
    "max_delay;500000|"
    "stimeout;5000000|"
    "buffer_size;10485760|"
    "reconnect;1|"
    "reconnect_streamed;1|"
    "reconnect_delay_max;5"
)

import asyncio
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import logging
from contextlib import asynccontextmanager

# Add the parent directory to sys.path if running directly from app/ directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from app.core.config import settings
    from app.api.api import api_router
    from app.ai_engine import ai_engine
    from app.core.websocket_manager import manager
except ModuleNotFoundError:
    # Fallback to relative imports if running from within the app directory
    from core.config import settings
    from api.api import api_router
    from ai_engine import ai_engine
    from core.websocket_manager import manager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('backend.log')
    ]
)
logger = logging.getLogger("backend")

# Define lifespan context manager for startup and shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: create necessary directories
    os.makedirs(settings.DATA_DIR, exist_ok=True)
    logger.info(f"Application startup: Created necessary directories")

    # Capture the main event loop so background threads (e.g. the
    # attendance detection thread inside AttendanceProcessor) can safely
    # broadcast WebSocket messages onto it via run_coroutine_threadsafe.
    manager.set_main_loop(asyncio.get_running_loop())

    # Start AI Engine
    logger.info("Starting AI Engine...")
    ai_engine.start()

    yield  # This is where FastAPI runs and serves requests

    # Shutdown: cleanup tasks
    logger.info("Stopping AI Engine...")
    ai_engine.stop()

    logger.info("Application shutdown: Cleaning up resources")

# Create the FastAPI app with the lifespan
app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Camera Management API",
    version="1.0.0",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
)

# Set up CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(api_router, prefix=settings.API_V1_STR)
from app.api.endpoints import notifications
app.include_router(notifications.router)

@app.get("/ping")
async def ping():
    return {"message": "pong"}

# Mount static files for data directory
print(f"Mounting data files from {settings.DATA_DIR}")
app.mount("/data", StaticFiles(directory=settings.DATA_DIR), name="data")

# Mount static UI files if directory exists
current_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(current_dir, "static")
if os.path.isdir(static_dir):
    print(f"Mounting static files from {static_dir}")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
else:
    print(f"Static directory {static_dir} does not exist, skipping static file mounting")

logger.info("===== REGISTERED ROUTES =====")
for route in app.routes:
    path = getattr(route, "path", None)
    methods = getattr(route, "methods", None)
    if path is not None:
        logger.info(f"{path} -> {methods}")
logger.info("=============================")

if __name__ == "__main__":
    # Use relative path if running from app directory, absolute path otherwise
    module_path = "main:app" if os.path.basename(os.getcwd()) == "app" else "app.main:app"
    uvicorn.run(module_path, host="0.0.0.0", port=8000, reload=True)