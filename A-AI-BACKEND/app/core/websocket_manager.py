from typing import List, Dict, Optional
from fastapi import WebSocket
import asyncio
import logging

logger = logging.getLogger(__name__)


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        # Reference to the main FastAPI/uvicorn event loop, set once at
        # app startup (see main.py lifespan). Needed because attendance
        # detection runs on a plain background thread (not asyncio), so
        # it can't just call `await` or `asyncio.create_task()` directly -
        # there's no running loop on that thread. `run_coroutine_threadsafe`
        # is the correct primitive for scheduling async work onto a
        # *different* thread's running loop from a non-async thread.
        self.main_loop: Optional[asyncio.AbstractEventLoop] = None

    def set_main_loop(self, loop: asyncio.AbstractEventLoop):
        self.main_loop = loop
        logger.info("WebSocket manager: main event loop registered")

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def send_json_message(self, data: dict, websocket: WebSocket):
        await websocket.send_json(data)

    async def broadcast(self, message: str):
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.warning(f"Failed to send to a connection, dropping it: {e}")
                self.disconnect(connection)

    async def broadcast_json(self, data: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(data)
            except Exception as e:
                logger.warning(f"Failed to send to a connection, dropping it: {e}")
                self.disconnect(connection)

    def broadcast_json_threadsafe(self, data: dict):
        """
        Call this from a plain (non-asyncio) background thread - e.g. the
        AttendanceProcessor detection thread - instead of broadcast_json().
        Schedules the broadcast onto the main event loop safely.
        """
        if self.main_loop is None:
            logger.warning(f"Cannot broadcast (main_loop not set yet): {data}")
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast_json(data), self.main_loop)
        except Exception as e:
            logger.error(f"Failed to schedule threadsafe broadcast: {e}")


manager = ConnectionManager()