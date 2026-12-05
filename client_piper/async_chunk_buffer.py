from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

from client_piper.config import AsyncChunkConfig


@dataclass
class BufferTelemetry:
    remaining_steps: int
    total_chunks_ingested: int
    in_flight: bool
    last_latency_ms: float
    avg_latency_ms: float
    last_skipped_steps: int
    stall_duration_s: float
    total_stall_ticks: int


class AsyncChunkBuffer:
    """Thread-safe Asynchronous Action Chunk Buffer (RTC-compatible) for remote VLA inference.

    Decouples the fixed-frequency local robot control loop (30-50 Hz) from variable-latency
    remote GPU inference (40-150 ms over SSH/WebSocket):
      1. Motor control loop pops 1 action per tick and NEVER blocks on the network.
      2. When remaining actions <= refill_threshold, a background thread prefetches the next chunk.
      3. Upon arrival, latency compensation skips already-elapsed prefix steps
         (`current_tick - capture_tick`) and cosine-blends the seam across `blend_steps`
         to guarantee jerk-free continuity between consecutive chunks.
      4. If the remote GPU stalls, the buffer yields `fallback_action` (hold pose) and reports
         `stall_duration_s` so the motor watchdog heartbeat stays alive safely.
    """

    def __init__(self, cfg: AsyncChunkConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._queue: Deque[List[float]] = deque()
        self._in_flight = False
        self._generation = 0  # Incremented on clear() to reject stale in-flight chunks

        # Telemetry
        self._total_chunks = 0
        self._latency_sum_ms = 0.0
        self._last_latency_ms = 0.0
        self._last_skipped = 0
        self._stall_started_at: Optional[float] = None
        self._total_stall_ticks = 0

    def remaining(self) -> int:
        with self._lock:
            return len(self._queue)

    def snapshot_tail(self) -> Optional[List[List[float]]]:
        """Return a thread-safe copy of unexecuted actions for RTC server prefix conditioning."""
        with self._lock:
            if not self._queue:
                return None
            return [list(step) for step in self._queue]

    def try_begin_request(self) -> Optional[int]:
        """Atomically claim an inference slot if refill is needed and no request is in flight.

        Returns the current buffer generation token if a request should be dispatched, else None.
        """
        with self._lock:
            if self._in_flight:
                return None
            if len(self._queue) > self.cfg.refill_threshold:
                return None
            self._in_flight = True
            return self._generation

    def abort_request(self, generation: int) -> None:
        with self._lock:
            if generation == self._generation:
                self._in_flight = False

    def ingest_chunk(
        self,
        chunk: Sequence[Sequence[float]],
        capture_tick: int,
        current_tick: int,
        latency_ms: float,
        generation: int,
        last_commanded: Optional[Sequence[float]] = None,
    ) -> bool:
        """Align a newly arrived remote action chunk and smoothly stitch it into the active queue."""
        with self._lock:
            if generation != self._generation:
                # Buffer was cleared (e.g., grasp failure recovery triggered) while this chunk was in flight
                return False
            self._in_flight = False

            if not chunk:
                return False

            raw_actions = [[float(x) for x in step] for step in chunk]

            # 1. Latency compensation: skip actions corresponding to ticks elapsed during network+GPU RTT
            skip = 0
            if self.cfg.compensate_latency:
                delay_ticks = max(0, current_tick - capture_tick)
                skip = min(delay_ticks, self.cfg.max_skip_steps, max(0, len(raw_actions) - 1))
            aligned = raw_actions[skip:]
            self._last_skipped = skip

            # 2. Smooth cosine cross-fade stitching with leftover previous chunk (or last commanded pose)
            old_tail = list(self._queue)
            blend_n = min(self.cfg.blend_steps, len(aligned))
            stitched: List[List[float]] = []

            for i, new_act in enumerate(aligned):
                if i < blend_n and (old_tail or last_commanded is not None):
                    if i < len(old_tail):
                        ref_act = old_tail[i]
                    elif old_tail:
                        ref_act = old_tail[-1]
                    else:
                        ref_act = [float(x) for x in last_commanded]  # type: ignore[arg-type]

                    # Cosine weight increases smoothly from ~0 to ~1 across the seam
                    w = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / (blend_n + 1)))
                    blended = [
                        (1.0 - w) * r + w * n for r, n in zip(ref_act, new_act)
                    ]
                    stitched.append(blended)
                else:
                    stitched.append(new_act)

            self._queue.clear()
            self._queue.extend(stitched)

            self._total_chunks += 1
            self._last_latency_ms = latency_ms
            self._latency_sum_ms += latency_ms
            self._stall_started_at = None
            return True

    def pop_next(
        self, fallback_action: Sequence[float], now: Optional[float] = None
    ) -> Tuple[List[float], bool, float]:
        """Pop the next scheduled action without ever blocking.

        Returns:
            (action_7d, from_buffer, stall_duration_s)
        """
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self._queue:
                self._stall_started_at = None
                return self._queue.popleft(), True, 0.0

            if self._stall_started_at is None:
                self._stall_started_at = ts
            self._total_stall_ticks += 1
            stall_s = max(0.0, ts - self._stall_started_at)
            return [float(x) for x in fallback_action], False, stall_s

    def clear(self) -> None:
        """Flush buffered actions and invalidate any stale in-flight remote inference."""
        with self._lock:
            self._queue.clear()
            self._in_flight = False
            self._generation += 1
            self._stall_started_at = None

    def telemetry(self, now: Optional[float] = None) -> BufferTelemetry:
        ts = time.monotonic() if now is None else now
        with self._lock:
            avg_ms = (
                self._latency_sum_ms / self._total_chunks
                if self._total_chunks > 0
                else 0.0
            )
            stall_s = (
                0.0
                if self._stall_started_at is None
                else max(0.0, ts - self._stall_started_at)
            )
            return BufferTelemetry(
                remaining_steps=len(self._queue),
                total_chunks_ingested=self._total_chunks,
                in_flight=self._in_flight,
                last_latency_ms=self._last_latency_ms,
                avg_latency_ms=avg_ms,
                last_skipped_steps=self._last_skipped,
                stall_duration_s=stall_s,
                total_stall_ticks=self._total_stall_ticks,
            )
