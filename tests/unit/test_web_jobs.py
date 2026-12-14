"""Tests for in-process JobManager: non-blocking ThreadPool, SSE replay, and cancellation."""
from __future__ import annotations

import asyncio
import json
import threading
import time

from pa_agent.web.jobs import (
    JobCancelledError,
    JobContext,
    JobManager,
    parse_after_id,
)


def _parse_sse_frame(frame: str) -> tuple[int, str, dict[str, object]]:
    event_id = 0
    event_name = ""
    data_str = ""
    for line in frame.strip().splitlines():
        if line.startswith("id:"):
            event_id = int(line.split(":", 1)[1].strip())
        elif line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_str = line.split(":", 1)[1].strip()
    return event_id, event_name, json.loads(data_str)


def test_parse_after_id_prefers_explicit_query_or_header() -> None:
    assert parse_after_id(None, None) == 0
    assert parse_after_id("12", None) == 12
    assert parse_after_id("12", 20) == 20
    assert parse_after_id("25", 10) == 25
    assert parse_after_id("not-an-int", None) == 0
    assert parse_after_id("-5", -2) == 0


def test_job_manager_runs_blocking_worker_without_stalling_event_loop() -> None:
    async def _run() -> None:
        manager = JobManager(max_workers=2)
        started = threading.Event()
        release = threading.Event()

        def worker(ctx: JobContext) -> dict[str, str]:
            started.set()
            ctx.emit("stage_status", {"stage": "running"}, sticky=True)
            release.wait(timeout=5.0)
            ctx.emit("result", {"value": "done"}, sticky=True)
            return {"value": "done"}

        try:
            job = manager.submit("analysis", worker, metadata={"symbol": "300725"})
            assert await asyncio.to_thread(started.wait, 2.0)

            # Event loop stays responsive while blocking thread waits
            t0 = time.monotonic()
            await asyncio.sleep(0.01)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.5

            release.set()
            frames: list[str] = []
            async for chunk in manager.iter_sse(job.job_id, after_id=0):
                if chunk.startswith(":"):
                    continue
                frames.append(chunk)

            parsed = [_parse_sse_frame(f) for f in frames]
            assert [(eid, name) for eid, name, _ in parsed] == [
                (1, "stage_status"),
                (2, "result"),
            ]
            assert parsed[0][2]["job_id"] == job.job_id
            assert isinstance(parsed[0][2]["ts_ms"], int)

            snap = manager.get_job(job.job_id)
            assert snap is not None
            assert snap.status == "completed"
            assert snap.result == {"value": "done"}
            assert snap.last_event_id == 2
        finally:
            manager.shutdown(wait=True)

    asyncio.run(_run())


def test_job_manager_replays_missed_events_and_preserves_sticky_events_in_ring_buffer() -> None:
    async def _run() -> None:
        manager = JobManager(max_workers=2, max_events_per_job=4)

        def worker(ctx: JobContext) -> dict[str, int]:
            ctx.emit("stage_status", {"stage": "started"}, sticky=True)
            for idx in range(1, 9):
                ctx.emit("stage1_reasoning", {"delta": f"chunk-{idx}"})
            ctx.emit("result", {"count": 8}, sticky=True)
            return {"count": 8}

        try:
            job = manager.submit("analysis", worker)
            # Wait for completion before reconnecting
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                snap = manager.get_job(job.job_id)
                if snap is not None and snap.status == "completed":
                    break
                await asyncio.sleep(0.01)

            # Reconnect from after_id=0: sticky event #1 + last 4 buffer events (id 6..9) + sticky #10
            replayed_all: list[tuple[int, str, dict[str, object]]] = []
            async for chunk in manager.iter_sse(job.job_id, after_id=0):
                if not chunk.startswith(":"):
                    replayed_all.append(_parse_sse_frame(chunk))

            ids_all = [eid for eid, _, _ in replayed_all]
            assert ids_all == sorted(ids_all)
            assert 1 in ids_all  # sticky started event preserved
            assert 10 in ids_all  # sticky result event preserved
            assert 2 not in ids_all  # evicted non-sticky delta from bounded buffer
            assert {6, 7, 8, 9}.issubset(set(ids_all))

            # Reconnect with Last-Event-ID / after_id=7 -> strictly > 7 only
            replayed_tail: list[tuple[int, str, dict[str, object]]] = []
            async for chunk in manager.iter_sse(job.job_id, after_id=7):
                if not chunk.startswith(":"):
                    replayed_tail.append(_parse_sse_frame(chunk))
            assert [eid for eid, _, _ in replayed_tail] == [8, 9, 10]
        finally:
            manager.shutdown(wait=True)

    asyncio.run(_run())


def test_job_manager_live_stream_broadcast_and_cooperative_cancellation() -> None:
    async def _run() -> None:
        manager = JobManager(max_workers=2)
        worker_started = threading.Event()

        def worker(ctx: JobContext) -> dict[str, str]:
            worker_started.set()
            ctx.emit("stage_status", {"stage": "stage1_started"}, sticky=True)
            for i in range(100):
                if ctx.is_cancelled():
                    ctx.emit("stage_status", {"stage": "cancelled"}, sticky=True)
                    raise JobCancelledError("Cancelled by client")
                ctx.emit("stage1_reasoning", {"delta": f"tok-{i}"})
                time.sleep(0.01)
            return {"ok": "never"}

        try:
            job = manager.submit("analysis", worker)
            assert await asyncio.to_thread(worker_started.wait, 2.0)

            received: list[tuple[int, str, dict[str, object]]] = []

            async def consume() -> None:
                async for chunk in manager.iter_sse(job.job_id, after_id=0):
                    if chunk.startswith(":"):
                        continue
                    frame = _parse_sse_frame(chunk)
                    received.append(frame)
                    if len(received) == 3:
                        assert manager.cancel(job.job_id) is True

            await asyncio.wait_for(consume(), timeout=5.0)

            snap = manager.get_job(job.job_id)
            assert snap is not None
            assert snap.status == "cancelled"
            assert any(
                name == "stage_status" and data.get("stage") == "cancelled"
                for _, name, data in received
            )
        finally:
            manager.shutdown(wait=True)

    asyncio.run(_run())


def test_job_manager_records_failure_and_cancels_queued_jobs() -> None:
    async def _run() -> None:
        manager = JobManager(max_workers=1)
        gate = threading.Event()
        first_running = threading.Event()

        def blocking_job(_ctx: JobContext) -> str:
            first_running.set()
            gate.wait(timeout=5.0)
            return "first_done"

        def failing_job(_ctx: JobContext) -> str:
            raise RuntimeError("boom-upstream")

        try:
            j1 = manager.submit("scanner", blocking_job)
            assert await asyncio.to_thread(first_running.wait, 2.0)

            # j2 sits in queue behind j1 -> cancel before execution
            j2 = manager.submit("scanner", blocking_job)
            assert manager.cancel(j2.job_id) is True
            snap2 = manager.get_job(j2.job_id)
            assert snap2 is not None
            assert snap2.status == "cancelled"

            # j3 runs after j1 and fails
            j3 = manager.submit("backtest", failing_job)
            gate.set()

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                snap3 = manager.get_job(j3.job_id)
                if snap3 is not None and snap3.status == "failed":
                    break
                await asyncio.sleep(0.01)

            snap3 = manager.get_job(j3.job_id)
            assert snap3 is not None
            assert snap3.status == "failed"
            assert snap3.error is not None
            assert "boom-upstream" in str(snap3.error.get("message", ""))

            # list_jobs filters by kind
            scanner_jobs = manager.list_jobs(kind="scanner")
            assert {j.job_id for j in scanner_jobs} == {j1.job_id, j2.job_id}
        finally:
            manager.shutdown(wait=True)

    asyncio.run(_run())


def test_job_manager_redacts_secrets_from_chained_exception_logs_and_error() -> None:
    import logging

    class _ListHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.messages: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.messages.append(self.format(record))

    secret_key = "sk-chained-secret-key-8899"
    secret_hook = "https://open.feishu.cn/open-apis/bot/v2/hook/chained-hook-6677"

    async def _run() -> None:
        handler = _ListHandler()
        jobs_logger = logging.getLogger("pa_agent.web.jobs")
        jobs_logger.addHandler(handler)
        manager = JobManager(
            max_workers=1,
            secret_provider=lambda: (secret_key, secret_hook),
        )

        def failing_chained(_ctx: JobContext) -> str:
            try:
                raise ConnectionError(f"upstream rejected {secret_key} via {secret_hook}")
            except ConnectionError as cause:
                raise RuntimeError(f"wrapper saw {secret_key}") from cause

        try:
            job = manager.submit("analysis", failing_chained)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                snap = manager.get_job(job.job_id)
                if snap is not None and snap.status == "failed":
                    break
                await asyncio.sleep(0.01)

            snap = manager.get_job(job.job_id)
            assert snap is not None
            assert snap.status == "failed"
            assert snap.error is not None
            assert secret_key not in str(snap.error.get("message", ""))

            combined_logs = "\n".join(handler.messages)
            assert "failed" in combined_logs
            assert secret_key not in combined_logs
            assert secret_hook not in combined_logs
            assert "chained-hook-6677" not in combined_logs
        finally:
            jobs_logger.removeHandler(handler)
            manager.shutdown(wait=True)

    asyncio.run(_run())
