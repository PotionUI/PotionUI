import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from backend import core_bridge, service


class FakeMedia:
    def __init__(self) -> None:
        self.files: Dict[str, List[Dict[str, Any]]] = {}
        self.status: Dict[str, str] = {}
        self.outputs: Dict[str, str] = {}
        self.library: Dict[str, Dict[str, Any]] = {}
        self.paths: Dict[str, Any] = {}
        self.seeds: Dict[str, int] = {}

    def add_output(self, output_id: str, generation_id: str = "", kind: str = "image", width: int = 640, height: int = 360, seconds: Optional[float] = None) -> str:
        generation_id = generation_id or f"gen-{output_id}"
        entry = {
            "id": output_id,
            "file_type": kind,
            "width": width,
            "height": height,
            "duration_seconds": seconds if seconds is not None else (4.0 if kind == "video" else None),
        }
        self.files.setdefault(generation_id, []).append(entry)
        self.status[generation_id] = "completed"
        self.outputs[output_id] = generation_id
        return output_id

    def add_running(self, generation_id: str, status: str = "running") -> str:
        self.status[generation_id] = status
        return generation_id

    def finish(self, generation_id: str, output_id: str, kind: str = "image", status: str = "completed") -> None:
        if status == "completed":
            self.add_output(output_id, generation_id, kind)
        self.status[generation_id] = status

    def add_library(self, item_id: str, kind: str = "image", path: Any = None) -> str:
        self.library[item_id] = {"media_type": kind, "value": f"uploads/{item_id}.png"}
        if path is not None:
            self.paths[item_id] = path
        return item_id

    def install(self, monkeypatch) -> None:
        def generation_files(user, generation_id, final_only=True):
            if generation_id not in self.files and generation_id not in self.status:
                raise core_bridge.GenerationNotFoundException(generation_id)
            return [dict(item) for item in self.files.get(generation_id, [])]

        def generation_status(user, generation_id):
            return self.status.get(generation_id)

        def resolve_media(user, ref):
            found = self.library.get(ref.get("item_id"))
            if found is None:
                raise core_bridge.MediaRefError("not_found", "missing")
            return {"value": found["value"], "media_type": found["media_type"], "original_filename": None, "origin": None}

        def local_media_path(user, ref):
            if ref.get("kind") == "library":
                return self.paths.get(ref.get("item_id"))
            output_id = ref.get("file_id")
            return self.paths.get(output_id)

        monkeypatch.setattr(core_bridge, "generation_of_output", lambda output_id: self.outputs.get(output_id))
        monkeypatch.setattr(core_bridge, "generation_files", generation_files)
        monkeypatch.setattr(core_bridge, "generation_status", generation_status)
        monkeypatch.setattr(core_bridge, "generation_seed", lambda user, generation_id: self.seeds.get(generation_id))
        monkeypatch.setattr(core_bridge, "resolve_media", resolve_media)
        monkeypatch.setattr(core_bridge, "local_media_path", local_media_path)
        monkeypatch.setattr(core_bridge, "image_size", lambda path: (320, 200))
        monkeypatch.setattr(core_bridge, "probe_video", lambda path: None)


class PushRecorder:
    def __init__(self) -> None:
        self.messages: List[Dict[str, Any]] = []
        self.sockets: List[Any] = []

    def install(self, monkeypatch) -> None:
        def run(coro):
            asyncio.run(coro)

        monkeypatch.setattr(core_bridge, "run_on_app_loop", run)

    def socket(self, user_id: str):
        from backend import events

        recorder = self

        class Socket:
            async def send_json(self, message):
                recorder.messages.append({"user": user_id, **message})

        sock = Socket()
        events.HUB.add(user_id, sock)
        self.sockets.append((user_id, sock))
        return sock

    def close(self) -> None:
        from backend import events

        for user_id, sock in self.sockets:
            events.HUB.remove(user_id, sock)


class People:
    def user(self, user_id: str = "u1", name: str = "Ada", admin: bool = False, key_name: Optional[str] = None):
        grant = SimpleNamespace(name=key_name, key_id="k1") if key_name is not None else None
        account = SimpleNamespace(value="admin" if admin else "user")
        return SimpleNamespace(id=user_id, username=name, account_type=account, key=grant)

    def caller(self, user_id: str = "u1", name: str = "Ada", admin: bool = False):
        return service.caller_from_user(self.user(user_id, name, admin))

    def agent(self, user_id: str = "u1", label: str = "Claude"):
        return service.caller_for_agent(self.user(user_id), label)
