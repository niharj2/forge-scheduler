"""Single coordinator. Each request runs inside a serialized SQLite transaction."""
import argparse
import ctypes as c
import json
import secrets
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

choose = c.CDLL(str(Path(__file__).resolve().with_name("placement.so"))).select_job
choose.argtypes = [c.POINTER(c.c_int), c.c_int, c.POINTER(c.c_int), c.c_int, c.c_int, c.c_bool]
LEASE = 6


class Queue:
    def __init__(self, path, fifo=False):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.fifo = fifo
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(
                id INTEGER PRIMARY KEY, task TEXT, memory INTEGER, priority INTEGER,
                state TEXT DEFAULT 'queued', attempt INTEGER DEFAULT 0,
                worker TEXT, token TEXT, deadline REAL, log TEXT DEFAULT '',
                submitted REAL, started REAL, finished REAL);
            CREATE TABLE IF NOT EXISTS workers(name TEXT PRIMARY KEY, memory INTEGER, seen REAL);
        """)

    def request(self, action, data):
        now = time.time()
        sql = self.db.execute
        with self.db:
            sql("""UPDATE jobs SET state=CASE WHEN attempt>=3 THEN 'failed' ELSE 'queued' END,
                   token=NULL, worker=NULL, deadline=NULL, finished=CASE WHEN attempt>=3 THEN ? END,
                   log=log || '[lease expired]' || char(10)
                   WHERE state='running' AND deadline<=?""", (now, now))
            if action == 'workers':
                return [dict(r) for r in sql('SELECT name,memory FROM workers WHERE seen>?', (now-LEASE,))]
            if action == 'jobs':
                return [dict(r) for r in sql("""SELECT id,task,memory,priority,state,attempt,worker,
                    submitted,started,finished FROM jobs ORDER BY id DESC""")]
            if action == 'logs':
                row = sql("SELECT log,state FROM jobs WHERE id=?", (data['id'],)).fetchone()
                if not row:
                    raise ValueError('unknown job')
                return dict(row)
            if action in ('submit', 'poll'):
                mem = data['memory']
                if type(mem) != int or not 0 < mem <= 1000000:
                    raise ValueError('invalid memory in MiB')
            if action == 'submit':
                task, priority = data['task'], data.get('priority', 0)
                if task not in ('train', 'cuda') or type(priority) != int or abs(priority) > 100:
                    raise ValueError('invalid task or priority')
                job = sql("INSERT INTO jobs(task,memory,priority,submitted) VALUES(?,?,?,?)",
                          (task, mem, priority, now))
                return {'id': job.lastrowid}
            if action == 'poll':
                name = data['worker']
                if not isinstance(name, str) or not name or len(name) > 100:
                    raise ValueError('invalid worker')
                sql("""INSERT INTO workers VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET
                       memory=excluded.memory,seen=excluded.seen""", (name, mem, now))
                # CPU simulation and real CUDA workers have separate pools.
                pool = 'cuda' if name.startswith('cuda/') else 'train'
                workers = list(sql("""SELECT name,memory FROM workers WHERE seen>?
                    AND (name LIKE 'cuda/%')=? AND name NOT IN
                    (SELECT worker FROM jobs WHERE state='running') ORDER BY rowid""",
                    (now - LEASE, pool == 'cuda')))
                names = [w['name'] for w in workers]
                if name not in names:
                    return {}
                order = 'id' if self.fifo else 'priority DESC,id'
                jobs = list(sql("SELECT id,task,memory FROM jobs WHERE state='queued' AND task=? ORDER BY " + order, (pool,)))
                def sizes(rows):
                    return (c.c_int * len(rows))(*(r['memory'] for r in rows))
                index = choose(sizes(jobs), len(jobs), sizes(workers), len(workers),
                               names.index(name), self.fifo)
                if index < 0:
                    return {}
                job = dict(jobs[index])
                token = secrets.token_hex(16)
                sql("""UPDATE jobs SET state='running',worker=?,token=?,deadline=?,started=?,
                       attempt=attempt+1 WHERE id=?""", (name, token, now+LEASE, now, job['id']))
                return dict(job, token=token)
            if action == 'heartbeat':
                state = data.get('state', 'running')
                log = data.get('log', '')
                if state not in ('running','failed','done') or not isinstance(log, str):
                    raise ValueError('invalid update')
                updated = sql("""UPDATE jobs SET state=?,log=substr(log || ?,-65536),
                    deadline=?,finished=? WHERE id=? AND token=? AND state='running'""",
                    (state, log, now+LEASE, None if state=='running' else now,
                     data['id'], data['token']))
                return {'accepted': bool(updated.rowcount)}
            raise ValueError('unknown route')


class Handler(BaseHTTPRequestHandler):
    timeout = 4
    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 131072:
                raise ValueError('invalid body size')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('expected object')
            result = self.server.queue.request(self.path[1:], data)
        except (ValueError, TypeError, KeyError, OverflowError, sqlite3.ProgrammingError) as error:
            self.send_error(400, str(error))
            return
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--db', default='jobs.sqlite')
    parser.add_argument('--fifo', action='store_true')
    args = parser.parse_args()
    with HTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.queue = Queue(args.db, args.fifo)
        print('Listening on', server.server_port, flush=True)
        server.serve_forever()
