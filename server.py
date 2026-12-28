"""Single coordinator. Each request runs inside a serialized SQLite transaction."""

import argparse
from bundles import validate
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
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs(
                id INTEGER PRIMARY KEY, task TEXT, memory INTEGER, priority INTEGER,
                state TEXT DEFAULT 'queued', attempt INTEGER DEFAULT 0,
                worker TEXT, token TEXT, deadline REAL, log TEXT DEFAULT '',
                submitted REAL, started REAL, finished REAL);
            CREATE TABLE IF NOT EXISTS bundles(
                job INTEGER PRIMARY KEY REFERENCES jobs(id), source TEXT, outputs TEXT);
            CREATE TABLE IF NOT EXISTS workers(name TEXT PRIMARY KEY, memory INTEGER, seen REAL);
        """
        )

    def request(self, action, data):
        now = time.time()
        sql = self.db.execute
        with self.db:
            sql(
                """UPDATE jobs SET state=CASE WHEN attempt>=3 THEN 'failed' ELSE 'queued' END,
                   token=NULL, worker=NULL, deadline=NULL, finished=CASE WHEN attempt>=3 THEN ? END,
                   log=log || '[lease expired]' || char(10)
                   WHERE state='running' AND deadline<=?""",
                (now, now),
            )
            if action == "cancel":
                changed = sql(
                    """UPDATE jobs SET state='cancelled',finished=?,token=NULL,deadline=NULL
                                 WHERE id=? AND state IN ('queued','running')""",
                    (now, data["id"]),
                )
                if not changed.rowcount:
                    raise ValueError("job is not active")
                return {"id": data["id"]}
            if action == "retry":
                new = sql(
                    """INSERT INTO jobs(task,memory,priority,submitted)
                             SELECT task,memory,priority,? FROM jobs WHERE id=?
                             AND state IN ('done','failed','cancelled')""",
                    (now, data["id"]),
                )
                if not new.rowcount:
                    raise ValueError("expected a finished job")
                sql(
                    "INSERT INTO bundles(job,source) SELECT ?,source FROM bundles WHERE job=?",
                    (new.lastrowid, data["id"]),
                )
                return {"id": new.lastrowid}
            if action == "artifacts":
                row = sql("SELECT outputs FROM bundles WHERE job=?", (data["id"],)).fetchone()
                if not row or not row[0]:
                    raise ValueError("no artifacts available")
                return json.loads(row[0])
            if action == "workers":
                return [
                    dict(r)
                    for r in sql("SELECT name,memory FROM workers WHERE seen>?", (now - LEASE,))
                ]
            if action == "jobs":
                return [
                    dict(r)
                    for r in sql(
                        """SELECT id,task,memory,priority,state,attempt,worker,
                    submitted,started,finished FROM jobs ORDER BY id DESC"""
                    )
                ]
            if action == "logs":
                row = sql("SELECT log,state FROM jobs WHERE id=?", (data["id"],)).fetchone()
                if not row:
                    raise ValueError("unknown job")
                return dict(row)
            if action in ("submit", "poll"):
                mem = data["memory"]
                if type(mem) != int or not 0 < mem <= 1000000:
                    raise ValueError("invalid memory in MiB")
            if action == "submit":
                task, priority = data["task"], data.get("priority", 0)
                if (
                    task not in ("train", "cuda", "docker", "docker-gpu")
                    or type(priority) != int
                    or abs(priority) > 100
                ):
                    raise ValueError("invalid task or priority")
                job = sql(
                    "INSERT INTO jobs(task,memory,priority,submitted) VALUES(?,?,?,?)",
                    (task, mem, priority, now),
                )
                if task.startswith("docker"):
                    files = validate(data["files"])
                    if "train.py" not in files:
                        raise ValueError("project needs train.py")
                    sql(
                        "INSERT INTO bundles(job,source) VALUES(?,?)",
                        (job.lastrowid, json.dumps(files)),
                    )
                return {"id": job.lastrowid}
            if action == "poll":
                name = data["worker"]
                if not isinstance(name, str) or not name or len(name) > 100:
                    raise ValueError("invalid worker")
                sql(
                    """INSERT INTO workers VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET
                       memory=excluded.memory,seen=excluded.seen""",
                    (name, mem, now),
                )
                prefix = name.partition("/")[0]
                pool = prefix if prefix in ("cuda", "docker", "docker-gpu") else "train"
                workers = list(
                    sql(
                        """SELECT name,memory FROM workers WHERE seen>?
                    AND CASE WHEN name GLOB 'cuda/*' THEN 'cuda'
                             WHEN name GLOB 'docker/*' THEN 'docker'
                             WHEN name GLOB 'docker-gpu/*' THEN 'docker-gpu'
                             ELSE 'train' END=? AND name NOT IN
                    (SELECT worker FROM jobs WHERE state='running') ORDER BY rowid""",
                        (now - LEASE, pool),
                    )
                )
                names = [w["name"] for w in workers]
                if name not in names:
                    return {}
                order = "id" if self.fifo else "priority DESC,id"
                jobs = list(
                    sql(
                        "SELECT id,task,memory FROM jobs WHERE state='queued' AND task=? ORDER BY "
                        + order,
                        (pool,),
                    )
                )

                def sizes(rows):
                    return (c.c_int * len(rows))(*(r["memory"] for r in rows))

                index = choose(
                    sizes(jobs),
                    len(jobs),
                    sizes(workers),
                    len(workers),
                    names.index(name),
                    self.fifo,
                )
                if index < 0:
                    return {}
                job = dict(jobs[index])
                token = secrets.token_hex(16)
                sql(
                    """UPDATE jobs SET state='running',worker=?,token=?,deadline=?,started=?,
                       attempt=attempt+1 WHERE id=?""",
                    (name, token, now + LEASE, now, job["id"]),
                )
                if pool.startswith("docker"):
                    job["files"] = json.loads(
                        sql("SELECT source FROM bundles WHERE job=?", (job["id"],)).fetchone()[0]
                    )
                return dict(job, token=token)
            if action == "heartbeat":
                state = data.get("state", "running")
                log = data.get("log", "")
                if state not in ("running", "failed", "done") or not isinstance(log, str):
                    raise ValueError("invalid update")
                updated = sql(
                    """UPDATE jobs SET state=?,log=substr(log || ?,-65536),
                    deadline=?,finished=? WHERE id=? AND token=? AND state='running'""",
                    (
                        state,
                        log,
                        now + LEASE,
                        None if state == "running" else now,
                        data["id"],
                        data["token"],
                    ),
                )
                if updated.rowcount:
                    sql(
                        "UPDATE workers SET seen=? WHERE name=(SELECT worker FROM jobs WHERE id=?)",
                        (now, data["id"]),
                    )
                    if state == "done" and "outputs" in data:
                        sql(
                            "UPDATE bundles SET outputs=? WHERE job=?",
                            (json.dumps(validate(data["outputs"])), data["id"]),
                        )
                return {"accepted": bool(updated.rowcount)}
            raise ValueError("unknown route")


class Handler(BaseHTTPRequestHandler):
    timeout = 4

    def allowed(self):
        host = self.headers.get("Host", "")
        return (
            host.split(":")[0] in ("127.0.0.1", "localhost")
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def do_GET(self):
        if not self.allowed() or self.path != "/":
            return self.send_error(404)
        body = Path(__file__).with_name("dashboard.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 13 * 1024 * 1024:
                raise ValueError("invalid body size")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("expected object")
            result = self.server.queue.request(self.path[1:], data)
        except (ValueError, TypeError, KeyError, OverflowError, sqlite3.ProgrammingError) as error:
            self.send_error(400, str(error))
            return
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default="jobs.sqlite")
    parser.add_argument("--fifo", action="store_true")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.queue = Queue(args.db, args.fifo)
        print("Listening on", server.server_port, flush=True)
        server.serve_forever()
