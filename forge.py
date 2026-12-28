import argparse
from bundles import pack, unpack
from urllib.error import HTTPError
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener

urlopen = build_opener(ProxyHandler({})).open

URL = os.getenv("FORGE_URL", "http://127.0.0.1:8765")


def call(action, **data):
    request = Request(
        URL + "/" + action, json.dumps(data).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urlopen(request, timeout=5) as response:
            return json.load(response)
    except HTTPError as error:
        raise ValueError(error.reason) from error


def container_command(folder, name, device, image):
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=128",
        "--cpus=2",
        "--memory=2g",
        "--log-driver=none",
        "--user",
        f"{os.getuid()}:{os.getgid()}" if os.getuid() else "65534:65534",
        "--tmpfs",
        "/tmp:rw,size=256m",
        "-e",
        "HOME=/tmp",
        "-e",
        "FORGE_OUTPUT=/outputs",
        "-w",
        "/project",
        "-v",
        f"{folder}/project:/project:ro",
        "-v",
        f"{folder}/outputs:/outputs:rw",
    ]
    if device is not None:
        command.extend(["--gpus", "device=" + device])
    return command + ["--entrypoint", "python", image, "-Bu", "train.py"]


def execute(job, device, image="python:3.12-slim"):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        container = None
        if job["task"] in ("docker", "docker-gpu"):
            container = "forge-" + job["token"]
            unpack(job["files"], root / "project")
            (root / "outputs").mkdir()
            if os.getuid() == 0:
                for item in [root / "project", *(root / "project").rglob("*"), root / "outputs"]:
                    os.chown(item, 65534, 65534)
            command = container_command(root, container, device, image)
        else:
            script = Path(__file__).resolve().parent / "workloads" / (job["task"] + ".py")
            command = [sys.executable, "-u", str(script)]
        path = root / "output"
        with path.open("wb") as output, path.open("rb") as reader:
            proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                while True:
                    status = proc.poll()
                    if path.stat().st_size > 4 * 1024 * 1024:
                        call(
                            "heartbeat",
                            id=job["id"],
                            token=job["token"],
                            state="failed",
                            log="Output exceeded 4 MiB",
                        )
                        return
                    state = "running" if status is None else ("done" if status == 0 else "failed")
                    log = reader.read(8000).decode(errors="replace")
                    if reader.tell() < path.stat().st_size:
                        state = "running"
                    payload = {}
                    if container and state == "done":
                        try:
                            payload["outputs"] = pack(root / "outputs")
                        except (ValueError, OSError) as error:
                            state = "failed"
                            log += f"Artifact error: {error}"
                    result = call(
                        "heartbeat",
                        id=job["id"],
                        token=job["token"],
                        log=log,
                        state=state,
                        **payload,
                    )
                    if not result["accepted"] or state != "running":
                        return
                    time.sleep(0.5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                if container:
                    subprocess.run(
                        ["docker", "rm", "-f", container],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )


def worker(args):
    memory = args.memory
    name = "cpu/" + args.name
    if args.gpu is not None:
        name = "cuda/" + args.name
        device = str(args.gpu)
        import torch

        if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
            raise SystemExit("Invalid GPU index")
    else:
        device = None
    if args.docker:
        name = ("docker-gpu/" if device is not None else "docker/") + args.name
        subprocess.run(
            ["docker", "image", "inspect", args.image], check=True, stdout=subprocess.DEVNULL
        )
    while True:
        if device is not None:
            memory = max(1, torch.cuda.mem_get_info(args.gpu)[0] // 1048576)
        try:
            job = call("poll", worker=name, memory=memory)
            if job:
                print(name, "running job", job["id"], flush=True)
                execute(job, device, args.image)
                if args.once:
                    return
            else:
                time.sleep(0.5)
        except OSError as error:
            print(error, file=sys.stderr)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    w = commands.add_parser("worker")
    w.add_argument("name")
    w.add_argument("--memory", type=int, default=8192)
    w.add_argument("--gpu", type=int)
    w.add_argument("--docker", action="store_true")
    w.add_argument("--image", default="python:3.12-slim")
    w.add_argument("--once", action="store_true")
    s = commands.add_parser("submit")
    s.add_argument("task", help="train, cuda, or a directory containing train.py")
    s.add_argument("--gpu", action="store_true", help="route a project to Docker GPU workers")
    for action in ("cancel", "retry", "artifacts"):
        cmd = commands.add_parser(action)
        cmd.add_argument("id", type=int)
        if action == "artifacts":
            cmd.add_argument("destination")
    s.add_argument("--memory", type=int, default=4096)
    s.add_argument("--priority", type=int, default=0)
    commands.add_parser("jobs")
    logs = commands.add_parser("logs")
    logs.add_argument("id", type=int)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args)
    elif args.command == "submit":
        task = args.task
        payload = {}
        if task not in ("train", "cuda"):
            if not (Path(task) / "train.py").is_file():
                parser.error("expected a directory containing train.py")
            payload["files"] = pack(Path(task), project=True)
            task = "docker-gpu" if args.gpu else "docker"
        elif args.gpu:
            parser.error("use submit cuda for the bundled GPU task")
        print(
            call("submit", task=task, memory=args.memory, priority=args.priority, **payload)["id"]
        )
    elif args.command in ("cancel", "retry"):
        print(call(args.command, id=args.id)["id"])
    elif args.command == "artifacts":
        unpack(call("artifacts", id=args.id), args.destination)
    elif args.command == "jobs":
        print("ID   TASK   MiB     PRIORITY  STATE    ATTEMPT WORKER")
        for j in call("jobs"):
            print(
                "{id:<4} {task:<6} {memory:<7} {priority:<9} {state:<8} {attempt:<7} {worker}".format(
                    **j
                )
            )
    else:
        previous = ""
        while True:
            result = call("logs", id=args.id)
            print(result["log"].removeprefix(previous), end="", flush=True)
            previous = result["log"]
            if result["state"] in ("done", "failed", "cancelled"):
                sys.exit(int(result["state"] != "done"))
            time.sleep(0.5)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"forge: {error}")
