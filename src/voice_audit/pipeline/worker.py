"""Multi-threaded worker pool with leased claiming, crash-recovery, and drain."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from voice_audit.ingest.queue import WorkQueue
from voice_audit.pipeline.auditor import CallAuditor


class WorkerPool:
    """Concurrent worker pool polling a WorkQueue with lease recovery."""

    def __init__(
        self,
        queue: WorkQueue,
        auditor: CallAuditor,
        *,
        num_workers: int = 4,
        batch_size: int = 32,
        lease_seconds: float = 30.0,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        self.queue = queue
        self.auditor = auditor
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.lease_seconds = lease_seconds
        self._stop_event = threading.Event()
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future[None]] = []

    def _process_one_batch(self, worker_id: str) -> int:
        rows = self.queue.claim(
            worker_id,
            batch_size=self.batch_size,
            lease_seconds=self.lease_seconds,
        )
        if not rows:
            return 0
        raw_pairs = [(r.call_id, r.payload_json) for r in rows]
        verdicts = self.auditor.audit_batch_raw(raw_pairs)
        for verdict in verdicts:
            self.queue.ack(verdict)
        return len(verdicts)

    def _worker_loop(self, worker_id: str, *, exit_when_empty: bool) -> None:
        while not self._stop_event.is_set():
            processed = self._process_one_batch(worker_id)
            if processed == 0:
                if exit_when_empty and self.queue.active_depth() == 0:
                    return
                time.sleep(0.005)

    def drain(self) -> None:
        """Process all queued and lease-expired items until queue depth reaches zero."""
        self._stop_event.clear()
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures = [
                pool.submit(self._worker_loop, f"worker-{i}", exit_when_empty=True)
                for i in range(self.num_workers)
            ]
            for fut in futures:
                fut.result()

    def start_background(self) -> None:
        """Start continuous background worker threads."""
        if self._executor is not None:
            return
        self._stop_event.clear()
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
        self._futures = [
            self._executor.submit(self._worker_loop, f"bg-worker-{i}", exit_when_empty=False)
            for i in range(self.num_workers)
        ]

    def stop(self) -> None:
        """Signal background workers to stop and await clean shutdown."""
        self._stop_event.set()
        if self._executor is not None:
            for fut in self._futures:
                fut.result(timeout=10.0)
            self._executor.shutdown(wait=True)
            self._executor = None
            self._futures.clear()
