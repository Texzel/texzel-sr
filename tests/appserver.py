"""The router app (texzel_sr.app) on a free port in a thread, for the tests that go through real HTTP."""
import socket
import threading
import time

import uvicorn

from texzel_sr.app import app


class AppServer:
    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]}, daemon=True)
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started and time.time() < deadline:
            time.sleep(0.01)

    def shutdown(self):
        self.server.should_exit = True
        self.thread.join(10)
        self.sock.close()
