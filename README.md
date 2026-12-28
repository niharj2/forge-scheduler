# Forge Scheduler

Run training jobs through a local coordinator and independent worker processes.
Requires Python 3.10+, make and a C++20 compiler on macOS or Linux.

```sh
make
python3 demo.py
make test
```

The demo starts a temporary coordinator and three CPU workers advertising
8, 12 and 24 GiB of simulated capacity. It submits four linear regression
jobs and prints placement and state changes. The fourth job waits for a slot.
The demo deletes its temporary database on exit.

## Interactive run

Start the coordinator and worker in separate terminals in this directory.

```sh
python3 server.py
```

```sh
python3 forge.py worker laptop --memory 8192
```

In another terminal, use the ID printed by submit for logs.

```sh
python3 forge.py submit train --memory 4096 --priority 5
python3 forge.py jobs
python3 forge.py logs 1
```

The server listens on loopback port 8765. Use --port on the server and set
FORGE_URL on clients to change the endpoint. For another host, forward the
loopback port over SSH. Keep the unauthenticated API private. The built-in train and cuda tasks run as local subprocesses. Custom projects run only on Docker workers.

## NVIDIA worker

With CUDA-enabled PyTorch installed and an available device, start one worker
per physical GPU with a unique name. Use default CUDA device visibility.

```sh
python3 forge.py worker gpu0 --gpu 0
python3 forge.py submit cuda --memory 2048
```

The worker advertises free MiB and selects the device for a PyTorch training
subprocess. Memory requests guide placement only. They do not enforce quotas.
CPU and GPU jobs use separate pools. Each worker runs one job at a time.

## Scheduling and recovery

The Python HTTP coordinator serializes SQLite transactions in jobs.sqlite.
On each poll the C++ library computes assignments in descending priority
then arrival order. It chooses the smallest fitting idle worker, skipping
blocked jobs. Only the polling worker's assignment is committed. Start the
server with --fifo for strict arrival order and first fit. An oversized job
can block that entire pool under FIFO. Best fit can starve large jobs.

Workers renew six-second leases while forwarding logs. The next request after
expiry requeues the job or marks it failed after three attempts. A per-attempt
token rejects stale completions. Work can execute more than once, especially
if a worker dies while its subprocess survives. Jobs restart from scratch.
A script exiting with an error fails immediately. Logs retain the last 65,536
characters. Each job uses one worker. There is no multi-GPU training or integration with the Forge web app.

## Run your own Python project

Run these commands from the repository root with Docker running. Use a trusted
local machine and a local Docker daemon. Open http://127.0.0.1:8765 to view
advertised capacity, filter jobs, follow logs, cancel and retry. The page
refreshes every two seconds. Worker memory is advertised capacity, not live
GPU utilization.

```sh
# Terminal 1
make
python3 server.py

# Terminal 2
docker pull python:3.12-slim
python3 forge.py worker local --docker --memory 8192

# Terminal 3
python3 forge.py submit examples/regression --memory 4096 --priority 5
# Replace 1 with the returned ID and use a new output directory.
python3 forge.py logs 1
python3 forge.py artifacts 1 ./results-1
cat results-1/model.json
```

Use `python3 forge.py cancel 1` on a queued or running job. Running
workers stop on the next rejected heartbeat. Use `python3 forge.py retry 1`
on a terminal job to submit a fresh copy with a new ID. The previous run
and any saved results stay intact.

- Submit a dedicated folder with a root-level train.py. All non-hidden
  files except venv, outputs and __pycache__ are included. Keep credentials
  and private data outside this folder. Use simple relative filenames.
- Write results to the directory in os.environ["FORGE_OUTPUT"]. Successful
  runs save outputs in SQLite. Source and output bundles each allow 256
  regular files and 8 MiB total. Links are rejected. This suits small models
  and metrics. Database contents persist until removed by the operator.
- Containers run offline with a read-only project, writable outputs,
  temporary scratch space, 2 CPU cores, 2 GiB host RAM and 128 processes.
  Requests in MiB guide scheduling independently of the container RAM limit.
  Logs over 4 MiB trigger a failure. Output limits are checked after writing.
  Use trusted jobs only. There is no tenant isolation, disk quota, or
  guarantee that orphaned containers stop after a hard worker crash.
- For dependencies, build an image from a reviewed requirements.txt before
  starting the worker. Use the same image on all workers in a Docker pool.
  The scheduler does not match jobs by image. Keep the build context small.

```sh
docker build -f deploy/Dockerfile -t forge-project ./my-project
python3 forge.py worker custom --docker --image forge-project
```

## NVIDIA deployment and measurement

Use a Linux host with NVIDIA drivers, NVIDIA Container Toolkit, Docker,
CUDA-enabled host PyTorch and a trusted local CUDA PyTorch image. Run the
coordinator on the same host or use a private SSH tunnel. For example, from
the coordinator machine, forward the loopback endpoint to the GPU host with
`ssh -N -R 127.0.0.1:8765:127.0.0.1:8765 GPU_HOST`. Use trusted hosts only.
On the worker, from this checkout, run the following with your image tag.

```sh
./deploy/gpu-worker.sh 0 my-pytorch-image
# From the coordinator, target the Docker GPU pool
python3 forge.py submit ./my-project --gpu --memory 4096
```

Run benchmarks separately with idle devices. The benchmark starts its own
temporary coordinator and workers and prints JSON Lines with job timestamps,
mean wait and total time including startup. It uses bundled tasks, not Docker.
Choose requested sizes that fit at least one worker. These are admission
requests, not actual allocations. The two modes use different workloads.

```sh
python3 benchmark.py --runs 3
# On an NVIDIA machine with two GPUs and the compiled placement library
python3 benchmark.py --gpus 0 1 --requests 2048 4096 2048 4096 --runs 3
```

## Verification

```sh
make test
# With Docker running and python:3.12-slim already pulled
TEST_DOCKER=1 make test
python3 smoke.py
```

The smoke test uses a temporary server and database, cancels a running
container, retries the job, and verifies the downloaded regression model.
