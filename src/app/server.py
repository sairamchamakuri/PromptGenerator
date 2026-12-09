"""FastAPI web server with Firebase Authentication, per-user history, settings, and SSE streaming."""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token
from pydantic import BaseModel, Field

from src.app.auth_store import AuthStore
from src.app.engine import DEFAULT_ADAPTER_DIR, DEFAULT_BASE_MODEL, PromptGeneratorEngine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class SettingsPayload(BaseModel):
    temperature: float = Field(..., ge=0.0, le=0.9)
    max_new_tokens: int = Field(..., ge=128, le=512)
    display_name: str | None = Field(default=None, min_length=1, max_length=40)


class GenerateRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=1000)
    request_id: str | None = Field(default=None, max_length=64)


class RenameHistoryPayload(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


def load_firebase_client_config() -> dict[str, str]:
    """Load Firebase Web App configuration from local .env without overriding explicit env vars."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg = {
        "apiKey": os.getenv("FIREBASE_API_KEY", "").strip(),
        "authDomain": os.getenv("FIREBASE_AUTH_DOMAIN", "").strip(),
        "projectId": os.getenv("FIREBASE_PROJECT_ID", "").strip(),
        "appId": os.getenv("FIREBASE_APP_ID", "").strip(),
    }
    return cfg


def is_firebase_configured(cfg: dict[str, str]) -> bool:
    placeholders = {"", "your_firebase_api_key_here", "your_project.firebaseapp.com", "your_project_id"}
    return (
        cfg.get("apiKey", "") not in placeholders
        and cfg.get("authDomain", "") not in placeholders
        and cfg.get("projectId", "") not in placeholders
    )


def create_app(
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    precision: str = "auto",
    open_url: str | None = None,
) -> FastAPI:
    """Create the FastAPI application backed by PromptGeneratorEngine and Firebase Auth."""
    state: dict[str, Any] = {}
    store = AuthStore()
    firebase_cfg = load_firebase_client_config()
    http_adapter = google_requests.Request()
    active_stops: dict[int, threading.Event] = {}
    stops_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if "engine" not in state:
            print(f"Loading local fine-tuned model ({precision}) from {adapter_dir}...")
            engine = PromptGeneratorEngine(
                base_model=base_model,
                adapter_dir=adapter_dir,
                precision=precision,
            )
            state["engine"] = engine
            print(f"Engine ready: {json.dumps(engine.get_status())}")
        if open_url:
            webbrowser.open(open_url)
        yield
        state.clear()

    app = FastAPI(title="Professional AI Prompt Generator", lifespan=lifespan)

    def require_firebase_user(authorization: str | None) -> dict[str, Any]:
        if not is_firebase_configured(firebase_cfg):
            raise HTTPException(
                status_code=503,
                detail="Firebase is not configured in .env (FIREBASE_API_KEY, FIREBASE_AUTH_DOMAIN, FIREBASE_PROJECT_ID).",
            )
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Firebase Authorization Bearer token.")

        raw_token = authorization.split(" ", 1)[1].strip()
        try:
            claims = id_token.verify_firebase_token(
                raw_token, http_adapter, audience=firebase_cfg["projectId"]
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=401, detail=f"Invalid Firebase token: {exc}") from exc

        uid = str(claims.get("sub") or claims.get("user_id") or "").strip()
        if not uid:
            raise HTTPException(status_code=401, detail="Firebase token missing subject UID.")

        email = str(claims.get("email") or "").strip()
        name = str(claims.get("name") or "").strip()
        return store.upsert_firebase_user(firebase_uid=uid, email=email, display_name=name)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not STATIC_HTML_PATH.exists():
            raise HTTPException(status_code=404, detail="UI template missing.")
        return HTMLResponse(
            STATIC_HTML_PATH.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        engine: PromptGeneratorEngine | None = state.get("engine")
        if engine is None:
            raise HTTPException(status_code=503, detail="Model is still loading.")
        return {"status": "ready"}

    @app.get("/api/auth/config")
    def auth_config() -> dict[str, Any]:
        enabled = is_firebase_configured(firebase_cfg)
        return {
            "enabled": enabled,
            "firebaseConfig": firebase_cfg if enabled else None,
        }

    @app.get("/api/auth/me")
    def me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        user = require_firebase_user(authorization)
        return {"user": user}

    @app.put("/api/settings")
    def update_settings(
        payload: SettingsPayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = require_firebase_user(authorization)
        updated = store.update_settings(
            user["id"],
            payload.temperature,
            payload.max_new_tokens,
            display_name=payload.display_name,
        )
        return {
            "settings": {
                "temperature": updated["temperature"],
                "max_new_tokens": updated["max_new_tokens"],
            },
            "username": updated.get("display_name", user["username"]),
        }

    @app.get("/api/history")
    def get_history(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        user = require_firebase_user(authorization)
        return {"items": store.get_history(user["id"])}

    @app.delete("/api/history")
    def delete_history(authorization: str | None = Header(default=None)) -> dict[str, bool]:
        user = require_firebase_user(authorization)
        store.clear_history(user["id"])
        return {"ok": True}

    @app.patch("/api/history/{item_id}")
    def rename_history_item(
        item_id: int,
        payload: RenameHistoryPayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = require_firebase_user(authorization)
        updated = store.rename_history_item(user["id"], item_id, payload.title)
        if updated is None:
            raise HTTPException(status_code=404, detail="History item not found.")
        return {"item": updated}

    @app.delete("/api/history/{item_id}")
    def delete_history_item(
        item_id: int,
        authorization: str | None = Header(default=None),
    ) -> dict[str, bool]:
        user = require_firebase_user(authorization)
        deleted = store.delete_history_item(user["id"], item_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="History item not found.")
        return {"ok": True}

    @app.post("/api/generate/stop")
    def stop_generation(authorization: str | None = Header(default=None)) -> dict[str, bool]:
        user = require_firebase_user(authorization)
        with stops_lock:
            ev = active_stops.get(user["id"])
            if ev is not None:
                ev.set()
        return {"ok": True}

    @app.post("/api/generate/stream")
    def generate_stream(
        req: GenerateRequest,
        authorization: str | None = Header(default=None),
    ) -> StreamingResponse:
        user = require_firebase_user(authorization)
        engine: PromptGeneratorEngine | None = state.get("engine")
        if engine is None:
            raise HTTPException(status_code=503, detail="Model is still loading.")

        settings = user["settings"]
        temperature = float(settings["temperature"])
        max_new_tokens = int(settings["max_new_tokens"])
        stop_event = threading.Event()
        with stops_lock:
            prev_ev = active_stops.get(user["id"])
            if prev_ev is not None:
                prev_ev.set()
            active_stops[user["id"]] = stop_event

        def event_stream():
            chunks: list[str] = []
            try:
                for delta in engine.stream_prompt(
                    user_input=req.user_input,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    stop_event=stop_event,
                ):
                    if stop_event.is_set():
                        break
                    chunks.append(delta)
                    yield f"data: {json.dumps({'type': 'delta', 'text': delta})}\n\n"
                full_text = "".join(chunks).strip()
                if stop_event.is_set():
                    yield f"data: {json.dumps({'type': 'stopped', 'prompt': full_text})}\n\n"
                    return
                if not full_text:
                    yield f"data: {json.dumps({'type': 'error', 'message': 'Model returned an empty response.'})}\n\n"
                    return
                item = store.add_history(
                    user["id"],
                    req.user_input,
                    full_text,
                    request_id=req.request_id,
                )
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "type": "done",
                            "prompt": full_text,
                            "history_item": item,
                        }
                    )
                    + "\n\n"
                )
            except Exception as exc:  # noqa: BLE001
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
            finally:
                with stops_lock:
                    if active_stops.get(user["id"]) is stop_event:
                        active_stops.pop(user["id"], None)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local Professional Prompt Generator web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "fp16", "4bit"])
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--open-browser", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    open_url = f"http://{args.host}:{args.port}" if args.open_browser else None
    app = create_app(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        precision=args.precision,
        open_url=open_url,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
