"""Atomic monitor files shared by the trainer and its Windows control panel."""

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

COUNTERS = ("steps", "lines", "spins", "wins", "draws", "losses", "practice_steps", "practice_lines")


def replace_file(source, destination):
    # Windows prevents replacement while a reader has an open handle.
    for attempt in range(8):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.01 * (attempt + 1))


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    try:
        with stream:
            yield stream
        replace_file(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


class LiveStatus:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.data = dict.fromkeys(COUNTERS, 0)
        self.data.update(
            pid=os.getpid(),
            mode="local",
            state="training",
            update=0,
            saved_update=0,
            checkpoint=None,
            saved_at=None,
            target_updates=0,
            steps_per_second=0.0,
        )
        self.next_preview = self.next_heartbeat = 0.0
        self.request = "training"
        self.publish()

    def publish(self, **fields):
        self.data.update(fields, updated_at=time.time())
        write_json(self.directory / "status.json", self.data)
        self.next_heartbeat = time.monotonic() + 1.0

    def desired(self):
        try:
            payload = json.loads((self.directory / "desired.json").read_text(encoding="utf-8-sig"))
            state = payload.get("state") if isinstance(payload, dict) else None
            if state in ("paused", "training", "stop"):
                self.request = state
        except (FileNotFoundError, PermissionError, UnicodeError, json.JSONDecodeError):
            pass
        return self.request

    def preview(self, frame):
        now = time.monotonic()
        if now < self.next_preview:
            return
        self.next_preview = now + 0.1
        with atomic_file(self.directory / "preview.png") as stream:
            Image.fromarray(frame).save(stream, format="PNG", compress_level=1)
        state = "training" if self.desired() == "training" else "pausing"
        if state != self.data["state"] or now >= self.next_heartbeat:
            self.publish(state=state)

    def wait_at_checkpoint(self):
        while self.desired() == "paused":
            if self.data["state"] != "paused" or time.monotonic() >= self.next_heartbeat:
                self.publish(state="paused")
            time.sleep(0.1)
        if self.request == "stop":
            self.publish(state="complete")
            return False
        self.publish(state="training")
        return True
