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
import multiprocessing as mp
import os
from queue import Empty

import pytest

from litserve import LitAPI, LitServer
from litserve.loops import ContinuousBatchingLoop
from litserve.utils import WorkerSetupStatus, wrap_litserve_start


class ResourceAPI(LitAPI):
    def __init__(self, events, **kwargs):
        super().__init__(**kwargs)
        self.events = events

    def setup(self, device):
        self.events.put(("setup", os.getpid()))

    def teardown(self):
        self.events.put(("teardown", os.getpid()))


class ContinuousResourceAPI(ResourceAPI):
    def has_active_requests(self):
        return False

    def step(self, prev_outputs):
        return []


def test_teardown_runs_once_in_each_inference_worker():
    events = mp.get_context("spawn").Queue()
    streaming = ContinuousResourceAPI(events, api_path="/stream", stream=True, loop=ContinuousBatchingLoop())
    server = LitServer([ResourceAPI(events), streaming], accelerator="cpu", workers_per_device=[2, 1])

    with wrap_litserve_start(server):
        pids = {worker.pid for worker in server.inference_workers}
        assert len(pids) == 3
        assert {events.get(timeout=30) for _ in pids} == {("setup", pid) for pid in pids}

    assert {events.get(timeout=5) for _ in pids} == {("teardown", pid) for pid in pids}
    assert all(worker.exitcode == 0 for worker in server.inference_workers)
    with pytest.raises(Empty):
        events.get_nowait()


class FailingResourceAPI(ResourceAPI):
    def setup(self, device):
        raise RuntimeError("setup failed")


def test_teardown_skipped_if_setup_fails():
    events = mp.get_context("spawn").Queue()
    server = LitServer(FailingResourceAPI(events), accelerator="cpu")

    with wrap_litserve_start(server):
        worker = server.inference_workers[0]
        worker.join(timeout=30)
        assert worker.exitcode == 0
        assert server.workers_setup_status["predict_0"] == WorkerSetupStatus.ERROR

    with pytest.raises(Empty):
        events.get_nowait()
