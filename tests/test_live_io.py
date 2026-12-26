import json
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

from tetris_ai.arena import read_hud
from tetris_ai.live_io import write_json


def test_live_pause_resume_stop_and_periodic_checkpoints(tmp_path):
    monitor = tmp_path / "monitor"
    output = tmp_path / "weights.pt"
    desired = monitor / "desired.json"
    write_json(desired, {"state": "paused"})
    args = [
        sys.executable,
        "-m",
        "tetris_ai.train",
        "--device",
        "cpu",
        "--envs",
        "2",
        "--horizon",
        "4",
        "--epochs",
        "1",
        "--max-ticks",
        "4",
        "--updates",
        "100",
        "--live-dir",
        str(monitor),
        "--save-every",
        "40",
        "--output",
        str(output),
    ]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def wait_for(condition):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if proc.poll() not in (None, 0):
                raise AssertionError(proc.stderr.read())
            path = monitor / "status.json"
            try:
                status = json.loads(path.read_bytes())
            except FileNotFoundError:
                status = None
            if status and condition(status):
                return status
            time.sleep(0.015)
        raise AssertionError("trainer did not reach requested state")

    try:
        paused = wait_for(lambda s: s["state"] == "paused")
        assert paused["saved_update"] == paused["update"] == 1
        assert paused["steps"] == 8 and paused["draws"] == 2
        assert paused["pid"] > 0 and proc.poll() is None
        with Image.open(monitor / "preview.png") as image:
            assert read_hud(np.array(image)) == (0, None)
        write_json(desired, {"state": "training"})
        training = wait_for(lambda s: s["state"] == "training" and s["update"] >= 2)
        assert training["saved_update"] < training["update"]
        write_json(desired, {"state": "paused"})
        paused = wait_for(lambda s: s["state"] == "paused")
        assert paused["update"] == paused["saved_update"]
        write_json(desired, {"state": "training"})
        wait_for(lambda s: s["update"] > paused["update"])
        write_json(desired, {"state": "stop"})
        assert proc.wait(timeout=30) == 0
        final = wait_for(lambda s: s["state"] == "complete")
        assert final["saved_update"] == final["update"] < 100
        assert final["checkpoint"] == str(output.resolve()) and final["saved_at"] > 0
        state = torch.load(output, weights_only=True)
        assert state["update"] == final["update"]
        for key, value in state["lifetime"].items():
            assert value == final[key]
        write_json(desired, {"state": "training"})
        from tetris_ai.train import main

        main(["--resume", str(output), "--updates", "1", "--live-dir", str(monitor)])
        resumed = json.loads((monitor / "status.json").read_text(encoding="utf-8"))
        assert resumed["steps"] == final["steps"] + 8
        assert resumed["saved_update"] == resumed["target_updates"] == final["update"] + 1
    finally:
        if proc.poll() is None:
            write_json(desired, {"state": "stop"})
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stderr.close()
