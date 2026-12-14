"""In-process background JobManager with CancelToken, SSE ring buffer, and reconnect replay."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import traceback
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from pa_agent.security.secrets import redact_secrets
from pa_agent.util.logging import get_masked_secrets
from pa_agent.util.threading import CancelToken
from pa_agent.util.timefmt import now_local_ms
from pa_agent.web.schemas import JobKind, JobStatus

logger = logging.getLogger(__name__)

DEFAULT_MAX_WORKERS = 6
DEFAULT_MAX_EVENTS_PER_JOB = 2000
DEFAULT_KEEPALIVE_INTERVAL_S = 15.0
TERMINAL_STATUSES: frozenset[JobStatus] = frozenset({"completed", "cancelled", "failed"})


class JobCancelledError(Exception):
    """Raised by a job worker when cooperative cancellation stops execution."""


class JobNotFoundError(KeyError):
    """Raised when querying or streaming an unknown ``job_id``."""


@dataclass(frozen=True)
class JobEvent:
    """One sequenced SSE event emitted by a job."""

    id: int
    event: str
    data: dict[str, Any]
    sticky: bool = False


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable point-in-time view of a job's state."""

    job_id: str
    kind: JobKind
    status: JobStatus
    created_at_ms: int
    started_at_ms: int | None
    finished_at_ms: int | None
    metadata: dict[str, Any]
    result: Any = None
    error: dict[str, Any] | None = None
    last_event_id: int = 0

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES


def parse_after_id(last_event_id: str | None, after_id: int | None) -> int:
    """Resolve the replay cursor from ``Last-Event-ID`` header and ``after_id`` query param."""
    candidates: list[int] = [0]
    if last_event_id is not None:
        with contextlib.suppress(ValueError):
            candidates.append(int(last_event_id.strip()))
    if after_id is not None:
        candidates.append(int(after_id))
    return max(candidates)


def format_sse_event(event: JobEvent) -> str:
    """Serialize *event* into a standard Server-Sent Events frame."""
    payload = json.dumps(event.data, ensure_ascii=False, separators=(",", ":"))
    return f"id: {event.id}\nevent: {event.event}\ndata: {payload}\n\n"


class _Subscriber:
    __slots__ = ("loop", "queue")

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[JobEvent | None],
    ) -> None:
        self.loop = loop
        self.queue = queue

    def push_threadsafe(self, item: JobEvent | None) -> None:
        if self.loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self._enqueue_nowait, item)

    def _enqueue_nowait(self, item: JobEvent | None) -> None:
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            # Drop oldest delta if a slow client lags behind, never drop terminal sentinel
            if item is None:
                with contextlib.suppress(asyncio.QueueEmpty):
                    self.queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    self.queue.put_nowait(None)


@dataclass
class _JobRecord:
    job_id: str
    kind: JobKind
    cancel_token: CancelToken
    created_at_ms: int
    max_events: int
    metadata: dict[str, Any] = field(default_factory=dict)
    status: JobStatus = "queued"
    started_at_ms: int | None = None
    finished_at_ms: int | None = None
    result: Any = None
    error: dict[str, Any] | None = None
    next_event_id: int = 0
    ring_events: deque[JobEvent] = field(default_factory=deque)
    sticky_events: list[JobEvent] = field(default_factory=list)
    subscribers: list[_Subscriber] = field(default_factory=list)
    future: Future[Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.ring_events = deque(maxlen=self.max_events)

    def snapshot_unlocked(self) -> JobSnapshot:
        return JobSnapshot(
            job_id=self.job_id,
            kind=self.kind,
            status=self.status,
            created_at_ms=self.created_at_ms,
            started_at_ms=self.started_at_ms,
            finished_at_ms=self.finished_at_ms,
            metadata=dict(self.metadata),
            result=self.result,
            error=dict(self.error) if self.error is not None else None,
            last_event_id=self.next_event_id,
        )

    def buffered_events_after_unlocked(self, after_id: int) -> list[JobEvent]:
        by_id: dict[int, JobEvent] = {}
        for ev in self.sticky_events:
            if ev.id > after_id:
                by_id[ev.id] = ev
        for ev in self.ring_events:
            if ev.id > after_id:
                by_id[ev.id] = ev
        return [by_id[k] for k in sorted(by_id)]


class JobContext:
    """Execution handle passed into every background job worker."""

    def __init__(self, record: _JobRecord) -> None:
        self._record = record

    @property
    def job_id(self) -> str:
        return self._record.job_id

    @property
    def cancel_token(self) -> CancelToken:
        return self._record.cancel_token

    def is_cancelled(self) -> bool:
        return self._record.cancel_token.is_set()

    def update_metadata(self, **updates: Any) -> None:
        with self._record.lock:
            self._record.metadata.update(updates)

    def emit(
        self,
        event: str,
        data: dict[str, Any],
        *,
        sticky: bool = False,
    ) -> JobEvent:
        """Append an event to the job's buffer and broadcast it to all SSE listeners."""
        envelope = dict(data)
        envelope.setdefault("job_id", self._record.job_id)
        envelope.setdefault("ts_ms", now_local_ms())

        with self._record.lock:
            self._record.next_event_id += 1
            job_event = JobEvent(
                id=self._record.next_event_id,
                event=event,
                data=envelope,
                sticky=sticky,
            )
            if sticky:
                self._record.sticky_events.append(job_event)
            else:
                self._record.ring_events.append(job_event)
            subs = list(self._record.subscribers)

        for sub in subs:
            sub.push_threadsafe(job_event)
        return job_event


JobWorker = Callable[[JobContext], Any]


class JobManager:
    """In-process background task runner with SSE buffering and replay."""

    def __init__(
        self,
        *,
        max_workers: int = DEFAULT_MAX_WORKERS,
        max_events_per_job: int = DEFAULT_MAX_EVENTS_PER_JOB,
        keepalive_interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
        subscriber_queue_size: int = 2048,
        secret_provider: Callable[[], Iterable[str]] | None = None,
    ) -> None:
        self._max_events_per_job = max(1, int(max_events_per_job))
        self._keepalive_interval_s = max(0.05, float(keepalive_interval_s))
        self._subscriber_queue_size = max(16, int(subscriber_queue_size))
        self._secret_provider = secret_provider
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="pa-web-job",
        )
        self._jobs: dict[str, _JobRecord] = {}
        self._jobs_lock = threading.Lock()
        self._shutdown = False

    def set_secret_provider(self, provider: Callable[[], Iterable[str]] | None) -> None:
        """Register a dynamic callback providing secret strings to redact from job failure logs."""
        self._secret_provider = provider

    def _collect_active_secrets(self) -> tuple[str, ...]:
        collected: list[str] = list(get_masked_secrets())
        if self._secret_provider is not None:
            try:
                provided = self._secret_provider()
                collected.extend(s for s in provided if isinstance(s, str) and s.strip())
            except Exception:
                pass
        return tuple(dict.fromkeys(s.strip() for s in collected if s.strip()))

    def submit(
        self,
        kind: JobKind,
        worker: JobWorker,
        *,
        job_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> JobSnapshot:
        """Schedule *worker* on the background thread pool and return its initial snapshot."""
        resolved_id = job_id or uuid.uuid4().hex
        record = _JobRecord(
            job_id=resolved_id,
            kind=kind,
            cancel_token=CancelToken(),
            created_at_ms=now_local_ms(),
            max_events=self._max_events_per_job,
            metadata=dict(metadata or {}),
        )
        with self._jobs_lock:
            if self._shutdown:
                raise RuntimeError("JobManager has been shut down")
            self._jobs[resolved_id] = record

        ctx = JobContext(record)
        record.future = self._executor.submit(self._run_worker, record, ctx, worker)
        with record.lock:
            return record.snapshot_unlocked()

    def _run_worker(
        self,
        record: _JobRecord,
        ctx: JobContext,
        worker: JobWorker,
    ) -> None:
        with record.lock:
            if record.status == "cancelled" or record.cancel_token.is_set():
                record.status = "cancelled"
                record.finished_at_ms = record.finished_at_ms or now_local_ms()
                subs = list(record.subscribers)
                should_run = False
            else:
                record.status = "running"
                record.started_at_ms = now_local_ms()
                subs = []
                should_run = True

        if not should_run:
            for sub in subs:
                sub.push_threadsafe(None)
            return

        try:
            result = worker(ctx)
        except BaseException as exc:
            is_cancel = (
                isinstance(exc, (JobCancelledError, asyncio.CancelledError))
                or type(exc).__name__ == "CancelledError"
                or record.cancel_token.is_set()
            )
            if is_cancel:
                self._finish(record, status="cancelled")
            else:
                active_secrets = self._collect_active_secrets()
                safe_msg = redact_secrets(str(exc), active_secrets)
                raw_tb = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
                safe_tb = redact_secrets(raw_tb, active_secrets)
                logger.error(
                    "Web job %s (%s) failed: %s\n%s",
                    record.job_id,
                    record.kind,
                    safe_msg,
                    safe_tb,
                )
                self._finish(
                    record,
                    status="failed",
                    error={"code": "job_failed", "message": safe_msg},
                )
            return

        if record.cancel_token.is_set() and result is None:
            self._finish(record, status="cancelled")
        else:
            self._finish(record, status="completed", result=result)

    def _finish(
        self,
        record: _JobRecord,
        *,
        status: JobStatus,
        result: Any = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        with record.lock:
            record.status = status
            record.result = result
            record.error = error
            record.finished_at_ms = now_local_ms()
            subs = list(record.subscribers)
        for sub in subs:
            sub.push_threadsafe(None)

    def get_job(self, job_id: str) -> JobSnapshot | None:
        with self._jobs_lock:
            record = self._jobs.get(job_id)
        if record is None:
            return None
        with record.lock:
            return record.snapshot_unlocked()

    def list_jobs(
        self,
        *,
        kind: JobKind | None = None,
        limit: int = 50,
    ) -> list[JobSnapshot]:
        with self._jobs_lock:
            records = list(self._jobs.values())
        snapshots: list[JobSnapshot] = []
        for rec in records:
            if kind is not None and rec.kind != kind:
                continue
            with rec.lock:
                snapshots.append(rec.snapshot_unlocked())
        snapshots.sort(key=lambda s: s.created_at_ms, reverse=True)
        return snapshots[: max(1, int(limit))]

    def cancel(self, job_id: str) -> bool:
        """Signal cooperative cancellation for *job_id*. Returns True if the job exists."""
        with self._jobs_lock:
            record = self._jobs.get(job_id)
        if record is None:
            return False

        record.cancel_token.set()
        subs_to_close: list[_Subscriber] = []
        with record.lock:
            if record.status == "queued":
                if record.future is not None:
                    record.future.cancel()
                record.status = "cancelled"
                record.finished_at_ms = now_local_ms()
                subs_to_close = list(record.subscribers)
        for sub in subs_to_close:
            sub.push_threadsafe(None)
        return True

    async def iter_sse(
        self,
        job_id: str,
        *,
        after_id: int = 0,
    ) -> AsyncIterator[str]:
        """Yield formatted SSE frames for *job_id*, replaying events strictly after *after_id*."""
        with self._jobs_lock:
            record = self._jobs.get(job_id)
        if record is None:
            raise JobNotFoundError(job_id)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[JobEvent | None] = asyncio.Queue(
            maxsize=self._subscriber_queue_size
        )
        sub = _Subscriber(loop=loop, queue=queue)

        with record.lock:
            initial_events = record.buffered_events_after_unlocked(after_id)
            is_terminal = record.status in TERMINAL_STATUSES
            if not is_terminal:
                record.subscribers.append(sub)

        last_sent_id = after_id
        try:
            for ev in initial_events:
                last_sent_id = max(last_sent_id, ev.id)
                yield format_sse_event(ev)

            if is_terminal:
                return

            while True:
                try:
                    item = await asyncio.wait_for(
                        queue.get(), timeout=self._keepalive_interval_s
                    )
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue

                if item is None:
                    break
                if item.id <= last_sent_id:
                    continue
                last_sent_id = item.id
                yield format_sse_event(item)
        finally:
            with record.lock:
                if sub in record.subscribers:
                    record.subscribers.remove(sub)

    def shutdown(self, *, wait: bool = False) -> None:
        """Cancel all active jobs and shut down the worker thread pool."""
        with self._jobs_lock:
            self._shutdown = True
            records = list(self._jobs.values())
        for rec in records:
            rec.cancel_token.set()
            with rec.lock:
                subs = list(rec.subscribers)
            for sub in subs:
                sub.push_threadsafe(None)
        self._executor.shutdown(wait=wait, cancel_futures=True)
