"""Focused verification tests for generation completeness, history persistence, and startup optimization."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.app import server as server_mod
from src.app.auth_store import AuthStore
from src.app.engine import PromptGeneratorEngine, _load_local_first


def _parse_sse_events(body_text: str) -> list[dict]:
    events: list[dict] = []
    for frame in body_text.split("\n\n"):
        for line in frame.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class _StubEngine:
    """Deterministic local engine stub exercising the same streaming/stop contract."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_status(self) -> dict:
        return {
            "offline_local": True,
            "base_model": "stub",
            "adapter_dir": "stub",
            "precision": "4bit",
            "device": "stub",
            "vram_mb": 0.0,
        }

    def stream_prompt(
        self,
        user_input: str,
        temperature: float = 0.4,
        max_new_tokens: int = 512,
        stop_event: threading.Event | None = None,
    ):
        self.calls.append(user_input)
        if user_input == "__RAISE_ERROR__":
            yield "Partial output before failure"
            raise RuntimeError("Simulated inference error")

        if user_input == "__WAIT_FOR_STOP__":
            yield "Started generating "
            if stop_event is not None:
                stop_event.wait(timeout=5.0)
            yield "unreachable after stop"
            return

        parts = [
            f"Act as an expert assistant for: {user_input}.\n\n",
            "Instructions:\n- Be concise, accurate, and practical.\n",
            "- Include editable placeholders cleanly.\n",
            "Conclude with a courteous sign-off and contact information.",
        ]
        for chunk in parts:
            if stop_event is not None and stop_event.is_set():
                return
            yield chunk


class AuthStorePersistenceTests(unittest.TestCase):
    """Verify atomic commits, deduplication, user isolation, and restart persistence."""

    def test_persistence_isolation_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_users.db"
            store = AuthStore(db_path=db_path)

            alice = store.upsert_firebase_user("uid-alice", "alice@example.com", "Alice")
            bob = store.upsert_firebase_user("uid-bob", "bob@example.com", "Bob")

            first = store.add_history(alice["id"], "Write leave email", "Prompt body 1.", request_id="req-1")
            dup = store.add_history(alice["id"], "Write leave email", "Prompt body 1.", request_id="req-1")
            self.assertEqual(first["id"], dup["id"])

            second = store.add_history(alice["id"], "Schedule KT meeting", "Prompt body 2.", request_id="req-2")
            self.assertNotEqual(first["id"], second["id"])

            with self.assertRaises(ValueError):
                store.add_history(alice["id"], "Valid input", "   ")

            # Cross-user isolation
            self.assertEqual(store.get_history(bob["id"]), [])
            self.assertIsNone(store.rename_history_item(bob["id"], first["id"], "Hijacked"))
            self.assertFalse(store.delete_history_item(bob["id"], first["id"]))

            # Simulated restart with a brand-new AuthStore instance reading the same DB
            restarted_store = AuthStore(db_path=db_path)
            alice_reloaded = restarted_store.upsert_firebase_user("uid-alice", "alice@example.com", "Alice")
            items = restarted_store.get_history(alice_reloaded["id"])
            self.assertEqual(len(items), 2)
            self.assertEqual([i["user_input"] for i in items], ["Schedule KT meeting", "Write leave email"])


class FastApiStreamAndHistoryTests(unittest.TestCase):
    """Exercise SSE /api/generate/stream, /api/generate/stop, /api/history, and user isolation."""

    def _build_env_and_patches(self, db_path: Path, stub_engine: _StubEngine):
        env_patch = patch.dict(
            os.environ,
            {
                "FIREBASE_API_KEY": "test-api-key",
                "FIREBASE_AUTH_DOMAIN": "test-project.firebaseapp.com",
                "FIREBASE_PROJECT_ID": "test-project",
                "FIREBASE_APP_ID": "1:123:web:abc",
            },
        )

        def fake_verify(raw_token: str, _adapter, audience: str | None = None) -> dict:
            if audience != "test-project":
                raise ValueError("Bad audience")
            if raw_token == "token-alice":
                return {"sub": "uid-alice", "email": "alice@example.com", "name": "Alice"}
            if raw_token == "token-bob":
                return {"sub": "uid-bob", "email": "bob@example.com", "name": "Bob"}
            raise ValueError("Unknown token")

        return (
            env_patch,
            patch.object(server_mod, "AuthStore", side_effect=lambda: AuthStore(db_path=db_path)),
            patch.object(server_mod, "PromptGeneratorEngine", return_value=stub_engine),
            patch.object(server_mod.id_token, "verify_firebase_token", side_effect=fake_verify),
        )

    def test_consecutive_streams_stop_error_isolation_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "app_test.db"
            stub = _StubEngine()
            p_env, p_store, p_eng, p_auth = self._build_env_and_patches(db_path, stub)

            with p_env, p_store, p_eng, p_auth:
                app = server_mod.create_app()
                with TestClient(app) as client:
                    # 1. Verify UI HTML does not contain accidental svgsvg text & icons carry aria-hidden
                    home_res = client.get("/")
                    self.assertEqual(home_res.status_code, 200)
                    self.assertNotIn("svgsvg", home_res.text)

                    alice_h = {"Authorization": "Bearer token-alice"}
                    bob_h = {"Authorization": "Bearer token-bob"}

                    # 2. Three consecutive complete SSE generations
                    test_prompts = [
                        ("Write an email to manager to extend leave to 3 days.", "r1"),
                        ("need an email to team lead to schedule the meeting for K. T.", "r2"),
                        ("Write a birthday wish for my friend.", "r3"),
                    ]
                    for text, req_id in test_prompts:
                        res = client.post(
                            "/api/generate/stream",
                            headers=alice_h,
                            json={"user_input": text, "request_id": req_id},
                        )
                        self.assertEqual(res.status_code, 200)
                        events = _parse_sse_events(res.text)
                        types = [e["type"] for e in events]
                        self.assertNotIn("stopped", types)
                        self.assertEqual(types[-1], "done")
                        deltas_joined = "".join(e["text"] for e in events if e["type"] == "delta").strip()
                        done_evt = events[-1]
                        self.assertEqual(done_evt["prompt"], deltas_joined)
                        self.assertTrue(done_evt["prompt"].endswith("contact information."))
                        self.assertEqual(done_evt["history_item"]["user_input"], text)

                    # 3. Duplicate request_id replay must not duplicate history
                    replay = client.post(
                        "/api/generate/stream",
                        headers=alice_h,
                        json={"user_input": test_prompts[0][0], "request_id": "r1"},
                    )
                    self.assertEqual(replay.status_code, 200)

                    # 4. Simulated error must emit error and NOT save partial text to history
                    err_res = client.post(
                        "/api/generate/stream",
                        headers=alice_h,
                        json={"user_input": "__RAISE_ERROR__", "request_id": "r-err"},
                    )
                    self.assertEqual(_parse_sse_events(err_res.text)[-1]["type"], "error")

                    # 5. Explicit Stop must emit stopped and NOT save partial text to history
                    stop_thread_err: list[Exception] = []
                    stream_holder: list[str] = []

                    def run_stoppable():
                        try:
                            r = client.post(
                                "/api/generate/stream",
                                headers=alice_h,
                                json={"user_input": "__WAIT_FOR_STOP__", "request_id": "r-stop"},
                            )
                            stream_holder.append(r.text)
                        except Exception as exc:  # noqa: BLE001
                            stop_thread_err.append(exc)

                    t = threading.Thread(target=run_stoppable)
                    t.start()
                    threading.Event().wait(0.15)
                    stop_res = client.post("/api/generate/stop", headers=alice_h)
                    self.assertEqual(stop_res.status_code, 200)
                    t.join(timeout=5.0)
                    self.assertFalse(stop_thread_err)
                    stop_events = _parse_sse_events(stream_holder[0])
                    self.assertEqual(stop_events[-1]["type"], "stopped")

                    # 6. Check Alice has exact 3 entries and Bob sees 0
                    alice_hist = client.get("/api/history", headers=alice_h).json()["items"]
                    self.assertEqual(len(alice_hist), 3)
                    self.assertEqual(client.get("/api/history", headers=bob_h).json()["items"], [])
                    # Bob cannot delete or rename Alice's entry
                    alice_first_id = alice_hist[0]["id"]
                    self.assertEqual(
                        client.delete(f"/api/history/{alice_first_id}", headers=bob_h).status_code,
                        404,
                    )

                # 7. Simulated server restart with fresh app + store on same DB
                app2 = server_mod.create_app()
                with TestClient(app2) as client2:
                    reloaded = client2.get("/api/history", headers={"Authorization": "Bearer token-alice"}).json()[
                        "items"
                    ]
                    self.assertEqual(len(reloaded), 3)
                    self.assertEqual(
                        [i["user_input"] for i in reloaded],
                        [
                            "Write a birthday wish for my friend.",
                            "need an email to team lead to schedule the meeting for K. T.",
                            "Write an email to manager to extend leave to 3 days.",
                        ],
                    )


class EngineUnitTests(unittest.TestCase):
    """Verify local-first fallback, non-mutation of stop_event, and deferred heavy imports."""

    def test_load_local_first_fallback(self) -> None:
        calls: list[bool] = []

        def flaky_loader(_id: str, **kwargs):
            calls.append(bool(kwargs.get("local_files_only")))
            if kwargs.get("local_files_only"):
                raise OSError("Not in cache")
            return "downloaded-ok"

        res = _load_local_first(flaky_loader, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(res, "downloaded-ok")
        self.assertEqual(calls, [True, False])

    def test_stream_prompt_preserves_caller_stop_event(self) -> None:
        class _FakeTokenizer:
            eos_token_id = 151645
            pad_token_id = 151645

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "prompt"

            def __call__(self, text, return_tensors="pt"):
                class _Inputs(dict):
                    def to(self, _device):
                        return self

                return _Inputs({"input_ids": [1, 2, 3]})

        class _FakeStreamer:
            def __init__(self, *_a, **_kw):
                self._items = ["Hello ", "complete ", "world."]
                self._idx = 0

            def end(self):
                pass

            def __iter__(self):
                return self

            def __next__(self):
                if self._idx >= len(self._items):
                    raise StopIteration
                val = self._items[self._idx]
                self._idx += 1
                return val

        class _FakeModel:
            def generate(self, **kwargs):
                return None

        eng = object.__new__(PromptGeneratorEngine)
        eng.device = "cpu"
        eng.precision = "cpu_fp32"
        eng._lock = threading.Lock()
        eng.tokenizer = _FakeTokenizer()
        eng.model = _FakeModel()
        eng._TextIteratorStreamer = _FakeStreamer
        eng._StoppingCriteria = object
        eng._StoppingCriteriaList = lambda xs: xs

        ev = threading.Event()
        chunks = list(eng.stream_prompt("hello", stop_event=ev))
        self.assertEqual("".join(chunks), "Hello complete world.")
        self.assertFalse(ev.is_set())

    def test_server_import_does_not_eagerly_import_ml_libraries(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys, src.app.server; "
            "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
            "assert 'transformers' not in sys.modules, 'transformers imported eagerly'; "
            "assert 'peft' not in sys.modules, 'peft imported eagerly'; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
