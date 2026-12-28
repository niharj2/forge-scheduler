import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import forge
from bundles import pack, unpack, validate
from server import Queue


class Projects(unittest.TestCase):
    def setUp(self):
        queue = Queue(":memory:")
        self.addCleanup(queue.db.close)
        self.call = lambda route, **data: queue.request(route, data)
        self.files = pack(Path("examples/regression"), project=True)
        self.id = self.call("submit", task="docker", memory=4, files=self.files)["id"]

    def test_cancel_retry(self):
        self.assertFalse(self.call("poll", worker="cpu/a", memory=8))
        self.assertFalse(self.call("poll", worker="docker-gpu/a", memory=8))
        job = self.call("poll", worker="docker/a", memory=8)
        self.call("cancel", id=self.id)
        self.assertFalse(
            self.call(
                "heartbeat", id=self.id, token=job["token"], state="done", outputs=self.files
            )["accepted"]
        )
        new = self.call("retry", id=self.id)
        self.assertNotEqual(new["id"], self.id)
        retry = self.call("poll", worker="docker/a", memory=8)
        self.assertEqual(retry["files"], self.files)
        self.assertEqual(retry["id"], new["id"])

    def test_paths(self):
        for name in ("../x", "/tmp/x", "foo/../x", ".ssh/key", "x//y"):
            with self.assertRaises(ValueError):
                validate({name: ""})
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):
                unpack(self.files, d)

    @unittest.skipUnless(os.getenv("TEST_DOCKER"), "set TEST_DOCKER=1")
    def test_container(self):
        job = self.call("poll", worker="docker/a", memory=8)
        with patch.object(forge, "call", self.call):
            forge.execute(job, None)
        result = self.call("logs", id=self.id)
        self.assertEqual(result["state"], "done", result["log"])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            unpack(self.call("artifacts", id=self.id), out)
            self.assertGreater(json.loads((out / "model.json").read_text())["weight"], 2.9)
