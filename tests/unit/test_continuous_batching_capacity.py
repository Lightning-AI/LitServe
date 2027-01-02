# Copyright The Lightning AI team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time
from queue import Queue

import pytest

import litserve as ls
from litserve.loops.continuous_batching_loop import ContinuousBatchingLoop, DefaultContinuousBatchingLoop
from litserve.transport.base import MessageTransport
from litserve.utils import LitAPIStatus


class RecordingQueue(Queue):
    def __init__(self):
        super().__init__()
        self.get_calls = []

    def get(self, block=True, timeout=None):
        self.get_calls.append((block, timeout))
        return super().get(block=block, timeout=timeout)


class RecordingTransport(MessageTransport):
    def __init__(self):
        self.messages = []

    def send(self, item, consumer_id):
        self.messages.append((consumer_id, item))

    async def areceive(self, timeout=None, consumer_id=None):
        raise AssertionError("areceive is not used in these tests")


class SlotAPI(ls.LitAPI):
    def __init__(self, max_batch_size=1):
        super().__init__(stream=True, max_batch_size=max_batch_size)
        self.running = []

    def decode_request(self, request):
        return request

    def encode_response(self, output):
        return output

    def add_request(self, uid, request):
        self.running.append(uid)

    def has_capacity(self):
        return len(self.running) < self.max_batch_size

    def has_active_requests(self):
        return bool(self.running)


def put_request(request_queue, uid, payload):
    request_queue.put((0, uid, time.monotonic(), payload, {}))


@pytest.mark.asyncio
async def test_full_default_loop_does_not_dequeue_shared_request():
    api = SlotAPI(max_batch_size=1)
    lit_loop = DefaultContinuousBatchingLoop(sleep_delay=0)
    lit_loop._restart_workers = True
    transport = RecordingTransport()
    request_queue = RecordingQueue()
    put_request(request_queue, "req-1", "first")
    put_request(request_queue, "req-2", "second")

    pending_requests = await lit_loop.prefill([], api, None, request_queue, transport)

    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["req-1"]
    assert request_queue.qsize() == 1
    assert request_queue.get_calls == [(True, 1)]
    assert [message[1][0] for message in transport.messages] == ["req-1"]
    response_queue_id, (uid, (_, status, _, _)) = transport.messages[0]
    assert (response_queue_id, uid, status) == (0, "req-1", LitAPIStatus.START)
    assert request_queue.get_nowait()[1] == "req-2"


@pytest.mark.asyncio
async def test_default_loop_refills_freed_slot_in_order():
    api = SlotAPI(max_batch_size=2)
    lit_loop = DefaultContinuousBatchingLoop(sleep_delay=0)
    lit_loop._restart_workers = True
    transport = RecordingTransport()
    request_queue = RecordingQueue()
    put_request(request_queue, "req-1", "first")
    put_request(request_queue, "req-2", "second")
    put_request(request_queue, "req-3", "third")

    pending_requests = await lit_loop.prefill([], api, None, request_queue, transport)

    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["req-1", "req-2"]
    assert request_queue.qsize() == 1
    assert request_queue.get_calls == [(True, 1), (True, 1)]
    assert [message[1][0] for message in transport.messages] == ["req-1", "req-2"]

    lit_loop.mark_completed("req-1")
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)

    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["req-2", "req-3"]
    assert request_queue.empty()
    assert request_queue.get_calls == [(True, 1)] * 3
    assert [message[1][0] for message in transport.messages] == ["req-1", "req-2", "req-3"]


@pytest.mark.asyncio
async def test_pending_requests_wait_without_polling_shared_queue(monkeypatch):
    api = SlotAPI(max_batch_size=1)
    api.running.append("busy")
    lit_loop = ContinuousBatchingLoop(sleep_delay=0)
    lit_loop._restart_workers = True
    lit_loop.active_sequences["busy"] = {"input": "busy"}
    lit_loop.response_queue_ids["busy"] = 0
    transport = RecordingTransport()
    request_queue = RecordingQueue()

    original_get_request = lit_loop.get_request

    def guarded_get_request(*args, **kwargs):
        assert api.has_capacity(), "get_request called while the worker is full"
        return original_get_request(*args, **kwargs)

    monkeypatch.setattr(lit_loop, "get_request", guarded_get_request)

    pending_requests = [(0, "pending-1", "first"), (0, "pending-2", "second")]
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)
    assert pending_requests == [(0, "pending-1", "first"), (0, "pending-2", "second")]
    assert list(lit_loop.active_sequences) == ["busy"]
    assert request_queue.empty()
    assert request_queue.get_calls == []
    assert transport.messages == []

    put_request(request_queue, "queued-1", "queued")
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)
    assert pending_requests == [(0, "pending-1", "first"), (0, "pending-2", "second")]
    assert list(lit_loop.active_sequences) == ["busy"]
    assert request_queue.qsize() == 1
    assert request_queue.get_calls == []
    assert transport.messages == []

    lit_loop.mark_completed("busy")
    api.running.remove("busy")
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)
    assert pending_requests == [(0, "pending-2", "second")]
    assert list(lit_loop.active_sequences) == ["pending-1"]
    assert request_queue.qsize() == 1
    assert request_queue.get_calls == []
    assert transport.messages == []

    lit_loop.mark_completed("pending-1")
    api.running.remove("pending-1")
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)
    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["pending-2"]
    assert request_queue.qsize() == 1
    assert request_queue.get_calls == []
    assert transport.messages == []

    lit_loop.mark_completed("pending-2")
    api.running.remove("pending-2")
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)
    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["queued-1"]
    assert request_queue.empty()
    assert request_queue.get_calls == [(True, 1)]
    assert [message[1][0] for message in transport.messages] == ["queued-1"]


@pytest.mark.asyncio
async def test_no_pending_requests_keeps_active_batch_exclusive():
    api = SlotAPI(max_batch_size=2)
    api.running.append("active")
    lit_loop = ContinuousBatchingLoop(no_pending_requests=True, sleep_delay=0)
    lit_loop._restart_workers = True
    lit_loop.active_sequences["active"] = {"input": "active"}
    lit_loop.response_queue_ids["active"] = 0
    transport = RecordingTransport()
    request_queue = RecordingQueue()
    put_request(request_queue, "queued-1", "queued")

    pending_requests = await lit_loop.prefill([], api, None, request_queue, transport)
    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["active"]
    assert request_queue.qsize() == 1
    assert request_queue.get_calls == []
    assert transport.messages == []

    lit_loop.mark_completed("active")
    api.running.remove("active")
    pending_requests = await lit_loop.prefill(pending_requests, api, None, request_queue, transport)
    assert pending_requests == []
    assert list(lit_loop.active_sequences) == ["queued-1"]
    assert request_queue.empty()
    assert request_queue.get_calls == [(True, 1)]
    assert [message[1][0] for message in transport.messages] == ["queued-1"]
