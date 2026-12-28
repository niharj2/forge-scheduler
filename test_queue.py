import subprocess
import sys
import os
import threading
import unittest
from unittest.mock import patch
from server import Handler, HTTPServer, Queue, LEASE
import forge


class Tests(unittest.TestCase):
    def setUp(self):
        self.q = Queue(':memory:')
        self.addCleanup(self.q.db.close)
        self.call = lambda action, **data: self.q.request(action, data)

    def poll(self, name='cpu/a', memory=8):
        return self.call('poll', worker=name, memory=memory)

    def submit(self, memory, priority=0):
        return self.call('submit', memory=memory, priority=priority, task='train')['id']

    def test_best_fit(self):
        for name, size in [('large', 24), ('medium', 12), ('small', 8)]:
            self.poll(name, size)
        ids = [self.submit(size) for size in [6, 12, 24]]
        self.assertEqual(self.poll('large', 24)['id'], ids[2])
        self.assertEqual(self.poll('medium', 12)['id'], ids[1])
        self.assertEqual(self.poll('small', 8)['id'], ids[0])

    def test_priority_and_backfill(self):
        self.submit(32)
        self.submit(2)
        first = self.submit(4, 2)
        self.assertEqual(self.poll()['id'], first)
        self.assertFalse(self.poll())

    def test_fifo(self):
        self.q.fifo = True
        self.submit(32)
        self.submit(2)
        self.assertFalse(self.poll())

    def test_device_pool(self):
        self.submit(1)
        self.assertFalse(self.poll('cuda/a'))

    def test_expiry_and_stale_response(self):
        job = self.submit(4)
        with patch('server.time.time') as clock:
            clock.return_value = 10
            first = self.poll()
            for attempt in range(1, 3):
                clock.return_value += LEASE + 1
                self.assertEqual(self.poll()['id'], job)
                self.assertFalse(self.call('heartbeat', id=job, token=first['token'], state='done')['accepted'])
            clock.return_value += LEASE + 1
            self.assertFalse(self.poll())
            self.assertEqual(self.call('jobs')[0]['state'], 'failed')

    def test_http_worker(self):
        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            ready = threading.Event()
            def serve():
                server.queue = Queue(':memory:')
                ready.set()
                server.serve_forever()
                server.queue.db.close()
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            ready.wait(3)
            url = 'http://127.0.0.1:' + str(server.server_port)
            try:
                with patch.object(forge, 'URL', url):
                    job = forge.call('submit', task='train', memory=10)
                    subprocess.run([sys.executable, 'forge.py', 'worker', 'demo', '--once'],
                                   env=dict(os.environ, FORGE_URL=url), check=True, timeout=12)
                    result = forge.call('logs', id=job['id'])
                    self.assertEqual(result['state'], 'done')
                    self.assertIn('epoch=9', result['log'])
            finally:
                server.shutdown()
                thread.join()
