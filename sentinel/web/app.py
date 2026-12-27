"""FastAPI REST API and WebSocket live spectrum/contact streaming server."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sentinel.engine.scanner import SentinelEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    engine: SentinelEngine | None = None,
    auto_start: bool = False,
) -> FastAPI:
    """Create a FastAPI app bound to a `SentinelEngine` instance."""
    eng = engine or SentinelEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_start:
            try:
                eng.start()
            except Exception as exc:
                eng.tracker.add_event("warning", f"Auto-start skipped: {exc}")
        yield
        if eng.is_running:
            eng.stop()

    app = FastAPI(
        title="HackRF UAS Sentinel",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = eng
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return eng.get_state_payload()

    @app.post("/api/start")
    async def start_scanner() -> dict[str, Any]:
        try:
            hw = eng.start()
            return {
                "ok": True,
                "hardware": {
                    "backend": hw.backend,
                    "online": hw.online,
                    "board_name": hw.board_name,
                    "serial": hw.serial,
                    "error": hw.error,
                },
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/stop")
    async def stop_scanner() -> dict[str, Any]:
        eng.stop()
        return {"ok": True}

    @app.post("/api/reset")
    async def reset_tracks() -> dict[str, Any]:
        eng.tracker.reset()
        eng.tracker.add_event("info", "Contact tracks cleared by operator")
        return {"ok": True}

    @app.patch("/api/config")
    async def patch_config(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            cfg = eng.update_config(payload)
            return {"ok": True, "config": cfg.model_dump()}
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.websocket("/ws")
    async def websocket_stream(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=32)

        def on_message(msg: dict[str, object]) -> None:
            def _enqueue() -> None:
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_enqueue)

        eng.subscribe(on_message)
        try:
            # Push immediate full state snapshot upon connection
            await ws.send_json(eng.get_state_payload())
            while True:
                msg = await queue.get()
                await ws.send_json(msg)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            eng.unsubscribe(on_message)

    return app
