import threading
from unittest.mock import MagicMock

from litserve.server import LitServer


def test_perform_graceful_shutdown_handles_threading_thread():
    server = LitServer.__new__(LitServer)
    server._transport = MagicMock()
    server.uvicorn_graceful_timeout = 0.01
    server.active_servers = []
    server.inference_workers = []

    thread = MagicMock(spec=threading.Thread)
    thread.ident = 12345
    thread.name = "uvicorn-thread"
    thread.is_alive.side_effect = [True, False]

    server._perform_graceful_shutdown(uvicorn_workers={0: thread}, manager=MagicMock())

    thread.join.assert_called_once_with(timeout=0.01)
    assert not hasattr(thread, "terminate") or not thread.terminate.called
