import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener

urlopen = build_opener(ProxyHandler({})).open

URL = os.getenv('FORGE_URL', 'http://127.0.0.1:8765')


def call(action, **data):
    request = Request(URL + '/' + action, json.dumps(data).encode(),
                      {'Content-Type': 'application/json'})
    with urlopen(request, timeout=2) as response:
        return json.load(response)


def execute(job, device):
    script = Path(__file__).resolve().parent / 'workloads' / (job['task'] + '.py')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or '')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'output'
        with path.open('wb') as output, path.open('rb') as reader:
            proc = subprocess.Popen([sys.executable, '-u', str(script)], env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
            try:
                while True:
                    status = proc.poll()
                    state = 'running' if status is None else ('done' if status == 0 else 'failed')
                    log = reader.read(8000).decode(errors='replace')
                    if reader.tell() < path.stat().st_size:
                        state = 'running'
                    result = call('heartbeat', id=job['id'], token=job['token'], log=log, state=state)
                    if not result['accepted'] or state != 'running':
                        return
                    time.sleep(0.5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def worker(args):
    memory = args.memory
    name = 'cpu/' + args.name
    if args.gpu is not None:
        name = 'cuda/' + args.name
        device = str(args.gpu)
        import torch
        if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
            raise SystemExit('Invalid GPU index')
    else:
        device = None
    while True:
        if device is not None:
            memory = max(1, torch.cuda.mem_get_info(args.gpu)[0] // 1048576)
        try:
            job = call('poll', worker=name, memory=memory)
            if job:
                print(name, 'running job', job['id'], flush=True)
                execute(job, device)
                if args.once:
                    return
            else:
                time.sleep(0.5)
        except OSError as error:
            print(error, file=sys.stderr)
            time.sleep(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    w = commands.add_parser('worker')
    w.add_argument('name')
    w.add_argument('--memory', type=int, default=8192)
    w.add_argument('--gpu', type=int)
    w.add_argument('--once', action='store_true')
    s = commands.add_parser('submit')
    s.add_argument('task', choices=['train', 'cuda'])
    s.add_argument('--memory', type=int, default=4096)
    s.add_argument('--priority', type=int, default=0)
    commands.add_parser('jobs')
    logs = commands.add_parser('logs')
    logs.add_argument('id', type=int)
    args = parser.parse_args()
    if args.command == 'worker':
        worker(args)
    elif args.command == 'submit':
        print(call('submit', task=args.task, memory=args.memory, priority=args.priority)['id'])
    elif args.command == 'jobs':
        print('ID   TASK   MiB     PRIORITY  STATE    ATTEMPT WORKER')
        for j in call('jobs'):
            print('{id:<4} {task:<6} {memory:<7} {priority:<9} {state:<8} {attempt:<7} {worker}'.format(**j))
    else:
        previous = ''
        while True:
            result = call('logs', id=args.id)
            print(result['log'].removeprefix(previous), end='', flush=True)
            previous = result['log']
            if result['state'] in ('done', 'failed'):
                sys.exit(int(result['state'] == 'failed'))
            time.sleep(0.5)
