"""Throttle OpenAI-compatible requests across workers on one dispatcher."""

from contextlib import ExitStack
import fcntl
from importlib import import_module
import json
import os
from pathlib import Path
import time

from openai import DefaultHttpxClient
from performance_profile import begin_hosted_attempt


GATE_ENV = "CHEMEAGLE_HOSTED_REQUEST_GATE"
_SLOT_RETRY_SECONDS = .05
# Match the SDK transport's stream types, including SDKs using httpx2.
httpx = import_module(DefaultHttpxClient.__mro__[1].__module__.split(".", 1)[0])


class _LeasedStream(httpx.SyncByteStream):
    def __init__(self, stream, lease, on_close):
        self.stream = stream
        self.lease = lease
        self.on_close = on_close

    def __iter__(self):
        try:
            yield from self.stream
        finally:
            self.close()

    def close(self):
        if self.lease is not None:
            lease, self.lease = self.lease, None
            try:
                self.stream.close()
            finally:
                try:
                    if self.on_close is not None:
                        self.on_close()
                finally:
                    lease.close()


class GatedHostedClient(DefaultHttpxClient):
    def __init__(self, directory, slots, requests_per_minute, **kwargs):
        super().__init__(**kwargs)
        self.directory = Path(directory)
        self.slots = slots
        self.interval = 60 / requests_per_minute if requests_per_minute else 0

    def _try_slot(self, lease):
        for slot in range(self.slots):
            file = (self.directory / f"slot-{slot}").open("a")
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                file.close()
                continue
            except BaseException:
                file.close()
                raise
            lease.enter_context(file)
            return True
        return False

    def _acquire(self, lease):
        if not self.interval:
            while self.slots and not self._try_slot(lease):
                time.sleep(_SLOT_RETRY_SECONDS)
            return

        # Only one contender polls the shared cadence and transport capacity.
        # A separate lock leaves the cadence record available to older workers.
        with (self.directory / "admission-turn").open("a") as turn:
            fcntl.flock(turn, fcntl.LOCK_EX)
            self._acquire_paced(lease)

    def _acquire_paced(self, lease):
        while True:
            with (self.directory / "next-start").open("a+") as file:
                fcntl.flock(file, fcntl.LOCK_EX)
                file.seek(0)
                wait = float(file.read() or 0) - time.monotonic()
                # A reboot can leave a timestamp from an earlier monotonic clock.
                if not 0 < wait <= self.interval:
                    if not self.slots or self._try_slot(lease):
                        file.seek(0)
                        file.truncate()
                        file.write(str(time.monotonic() + self.interval))
                        return
                    wait = min(_SLOT_RETRY_SECONDS, self.interval / 2)
            time.sleep(wait)

    def send(self, request, *, stream=False, **kwargs):
        queued_at = time.perf_counter()
        with ExitStack() as lease:
            self._acquire(lease)
            finish = begin_hosted_attempt(queued_at)
            try:
                response = super().send(request, stream=stream, **kwargs)
            except BaseException:
                if finish is not None:
                    finish(None)
                raise
            if stream and (self.slots or finish is not None) and not response.is_closed:
                on_close = None if finish is None else lambda status=response.status_code: finish(status)
                response.stream = _LeasedStream(response.stream, lease.pop_all(), on_close)
            elif finish is not None:
                finish(response.status_code)
            return response


def configured_hosted_client():
    config = os.getenv(GATE_ENV)
    return GatedHostedClient(**json.loads(config)) if config else None
