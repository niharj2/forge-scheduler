"""End-to-end CLI check using an isolated database and a real Docker worker."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

import forge


def cli(*args):
    return subprocess.check_output(
        [sys.executable, "forge.py", *args],
        text=True,
        env=dict(os.environ, FORGE_URL=forge.URL),
        timeout=25,
    ).strip()


with tempfile.TemporaryDirectory() as folder:
    db = Path(folder) / "smoke.sqlite"
    server = subprocess.Popen(
        [sys.executable, "server.py", "--db", str(db), "--port", "0"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        forge.URL = "http://127.0.0.1:" + server.stdout.readline().split()[-1]
        with urlopen(forge.URL, timeout=4) as response:
            assert b"Cluster overview" in response.read()
        first = cli("submit", "examples/regression")
        worker = subprocess.Popen(
            [sys.executable, "forge.py", "worker", "check", "--docker", "--once"],
            env=dict(os.environ, FORGE_URL=forge.URL),
        )
        try:
            for _ in range(100):
                if "epoch" in forge.call("logs", id=int(first))["log"]:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("no live logs")
            cli("cancel", first)
            worker.wait(timeout=15)
            assert forge.call("logs", id=int(first))["state"] == "cancelled"
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
        second = cli("retry", first)
        cli("worker", "check", "--docker", "--once")
        assert "epoch 12" in cli("logs", second)
        out = Path(folder) / "download"
        cli("artifacts", second, str(out))
        print(cli("jobs"))
        weight = json.loads((out / "model.json").read_text())["weight"]
        assert abs(weight - 3) < 0.05
        print("Recovered model weight", weight)
    finally:
        server.terminate()
        server.wait()
