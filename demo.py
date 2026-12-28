"""Simulate three GPU slots with CPU training processes."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import forge

root = Path(__file__).resolve().parent
children = []


def launch(*args):
    child = subprocess.Popen([sys.executable, *args], cwd=root,
                             env=dict(os.environ, FORGE_URL=forge.URL))
    children.append(child)
    return child


with tempfile.TemporaryDirectory() as folder:
    try:
        server = subprocess.Popen([sys.executable, 'server.py', '--port', '0', '--db',
                                   str(Path(folder)/'demo.sqlite')], cwd=root,
                                  stdout=subprocess.PIPE, text=True)
        children.append(server)
        forge.URL = 'http://127.0.0.1:' + server.stdout.readline().strip().split()[-1]
        for size in (24, 12, 8):
            launch('forge.py', 'worker', str(size)+'GiB', '--memory', str(size*1024))
        deadline = time.monotonic() + 30
        while len(forge.call('workers')) < 3:
            if time.monotonic() > deadline:
                raise TimeoutError('worker registration')
            time.sleep(0.1)
        for size in (6, 12, 24, 6):
            forge.call('submit', task='train', memory=size*1024)
        last = {}
        while True:
            jobs = forge.call('jobs')
            for j in reversed(jobs):
                if last.get(j['id']) != j['state']:
                    print('Job', j['id'], j['memory']//1024, 'GiB', j['state'], j['worker'] or '', flush=True)
                    last[j['id']] = j['state']
            if all(j['state']=='done' for j in jobs):
                break
            if time.monotonic() > deadline or any(j['state']=='failed' for j in jobs):
                raise RuntimeError(jobs)
            time.sleep(0.2)
    finally:
        for child in reversed(children):
            child.terminate()
            child.wait()
