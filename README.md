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
loopback port over SSH. Keep the unauthenticated API private. Workers only
execute the two bundled scripts and run with the local user's permissions.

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
characters. This prototype has no container isolation, multi-GPU jobs,
artifact store or integration with the Forge web app.
