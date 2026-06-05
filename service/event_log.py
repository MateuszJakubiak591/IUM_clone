from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Iterable, Mapping, Any


class JsonlEventLog:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def append_many(self, events: Iterable[Mapping[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as file:
                for event in events:
                    file.write(json.dumps(event, ensure_ascii=False, default=str))
                    file.write("\n")

    def append(self, event: Mapping[str, Any]) -> None:
        self.append_many([event])

