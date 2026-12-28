"""Compare the same burst on isolated local coordinators, using real worker processes."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
import forge

ROOT = Path(__file__).resolve().parent


def stop(process):
    process.terminate()
    process.wait(timeout=15)


def run(fifo, devices, requests, timeout):
    with ExitStack() as stack:
        server = subprocess.Popen(
            [
                sys.executable,
                "server.py",
                "--db",
                ":memory:",
                "--port",
                "0",
                *(["--fifo"] if fifo else []),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
        )
        stack.callback(stop, server)
        forge.URL = "http://127.0.0.1:" + server.stdout.readline().split()[-1]
        for memory in requests:
            forge.call("submit", task="cuda" if devices else "train", memory=memory)
        workers = []
        for index, value in enumerate(devices or [24576, 12288, 8192]):
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "forge.py",
                    "worker",
                    f"worker{index}",
                    "--gpu" if devices else "--memory",
                    str(value),
                ],
                cwd=ROOT,
                env=dict(os.environ, FORGE_URL=forge.URL),
                stdout=subprocess.DEVNULL,
            )
            workers.append(proc)
            stack.callback(stop, proc)
        deadline = time.monotonic() + timeout
        while True:
            jobs = forge.call("jobs")
            for job in jobs:
                if job["state"] == "failed":
                    raise RuntimeError(forge.call("logs", id=job["id"]))
            if all(j["state"] == "done" for j in jobs):
                break
            if time.monotonic() > deadline or any(w.poll() is not None for w in workers):
                raise RuntimeError(f"Worker exited or requests could not finish: {jobs}")
            time.sleep(0.2)
        return dict(
            policy="fifo" if fifo else "best-fit",
            pool="CUDA" if devices else "CPU simulation",
            mean_wait_s=statistics.mean(j["started"] - j["submitted"] for j in jobs),
            elapsed_s=max(j["finished"] for j in jobs) - min(j["submitted"] for j in jobs),
            jobs=jobs,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--requests", type=int, nargs="+")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.gpus:
        import torch

        if len(set(args.gpus)) != len(args.gpus) or not all(
            0 <= d < torch.cuda.device_count() for d in args.gpus
        ):
            parser.error("select distinct, available GPU indices")
        if not args.requests:
            parser.error("specify --requests in MiB for the available hardware")
    requests = args.requests or [6144, 12288, 24576, 6144, 8192, 4096]
    for iteration in range(args.runs):
        for fifo in [True, False] if iteration % 2 == 0 else [False, True]:
            print(json.dumps(run(fifo, args.gpus, requests, args.timeout)), flush=True)
