"""Dispatch whole LLM requests against a shared context-token budget.

The runner computes each reservation. Reservations account for in-flight
requests and do not track physical KV pages retained by the server.
"""
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import math
import time

import httpx


CAPACITY_POLICIES = ('capacity_cap', 'capacity_predicted')
SCHEDULER_POLICIES = ('task_fifo', *CAPACITY_POLICIES)


class AdmissionRejected(ValueError):
    """A request exceeds the standalone capacity limit."""


class SchedulerAborted(RuntimeError):
    """An interrupted request may still be running on the server."""


@dataclass(eq=False)
class _Request:
    task_id: str
    step: int
    reservation: int
    hard_reservation: int
    reservation_source: str | None
    run: Callable[[], Awaitable[object]]
    future: asyncio.Future
    ready_at: float
    started: bool = False
    last_defer: tuple | None = None


class RequestScheduler:
    """Backfill fitting requests until the oldest waiter ages out.

    Returning tasks take precedence among fitting requests. An aged waiter
    takes precedence over returning tasks and can drain active reservations.
    """

    def __init__(self, concurrency, context_budget, aging_seconds, log, *, clock=time.monotonic):
        if type(concurrency) is not int or concurrency <= 0:
            raise ValueError('concurrency must be a positive integer')
        if type(context_budget) is not int or context_budget <= 0:
            raise ValueError('context_budget must be a positive integer')
        if not math.isfinite(aging_seconds) or aging_seconds < 0:
            raise ValueError('aging_seconds must be finite and nonnegative')
        self.concurrency = concurrency
        self.context_budget = context_budget
        self.aging_seconds = aging_seconds
        self.log = log
        self._clock = clock
        self._pending = []
        self._active = {}
        self._reserved = 0
        self._dispatch_scheduled = False
        self._closed = False
        self._abort_error = None

    async def submit(self, task_id, step, reservation, run, *, hard_reservation=None, reservation_source=None):
        """Queue one async callback, which includes the request's completion telemetry."""
        if self._closed:
            raise RuntimeError('request scheduler is closed')
        if self._abort_error is not None:
            raise self._aborted_request(task_id, step)
        if hard_reservation is None:
            hard_reservation = reservation
        if (type(reservation) is not int or type(hard_reservation) is not int
                or not 0 <= reservation <= hard_reservation):
            raise ValueError('reservations must be integers with 0 <= reservation <= hard_reservation')
        accounting = dict(reservation_tokens=reservation,
                          hard_reservation_tokens=hard_reservation,
                          budget_tokens=self.context_budget,
                          reservation_source=reservation_source)
        if hard_reservation > self.context_budget:
            self.log('request_reject', task_id=task_id, step=step,
                     reason='request_exceeds_capacity', **accounting)
            raise AdmissionRejected(
                f'request requires {hard_reservation} context tokens at its output cap, '
                f'exceeds budget {self.context_budget}')
        item = _Request(task_id, step, reservation, hard_reservation, reservation_source,
                        run, asyncio.get_running_loop().create_future(), self._clock())
        self._pending.append(item)
        self.log('request_ready', task_id=task_id, step=step, **accounting)
        self._schedule_dispatch()
        try:
            return await item.future
        except asyncio.CancelledError:
            if item in self._pending:
                self._pending.remove(item)
            if not self._closed:
                self._cancel_active(item)
            self._schedule_dispatch()
            raise

    def _schedule_dispatch(self):
        if not self._dispatch_scheduled and not self._closed and self._abort_error is None:
            self._dispatch_scheduled = True
            asyncio.get_running_loop().call_soon(self._dispatch)

    def _select(self):
        now = self._clock()
        oldest = self._pending[0]
        available = self.context_budget - self._reserved
        if now - oldest.ready_at >= self.aging_seconds:
            if oldest.reservation <= available:
                return oldest, 'aged'
            reason = 'aged_draining'
        else:
            candidate = min((item for item in self._pending if item.reservation <= available),
                            key=lambda item: item.step == 0, default=None)
            if candidate is not None:
                return candidate, 'returning' if candidate.step > 0 else 'new'
            reason = 'capacity'

        defer = (reason, self._reserved)
        if oldest.last_defer != defer:
            oldest.last_defer = defer
            self.log('request_defer', task_id=oldest.task_id, step=oldest.step,
                     reason=reason, ready_wait_s=round(now - oldest.ready_at, 6),
                     reservation_tokens=oldest.reservation, reserved_tokens=self._reserved,
                     budget_tokens=self.context_budget)
        return None, None

    def _dispatch(self):
        self._dispatch_scheduled = False
        if self._closed or self._abort_error is not None:
            return
        # The submitter's cancellation handler may still be waiting to resume.
        for item in self._active:
            if item.future.cancelled():
                self._cancel_active(item)
        self._pending[:] = [item for item in self._pending if not item.future.cancelled()]
        while self._pending and len(self._active) < self.concurrency:
            item, reason = self._select()
            if item is None:
                break
            self._pending.remove(item)
            self._reserved += item.reservation
            self.log('request_dispatch', task_id=item.task_id, step=item.step,
                     reason=reason, ready_wait_s=round(self._clock() - item.ready_at, 6),
                     reservation_tokens=item.reservation, hard_reservation_tokens=item.hard_reservation,
                     reserved_tokens=self._reserved, budget_tokens=self.context_budget,
                     in_flight_requests=len(self._active) + 1, reservation_source=item.reservation_source)
            runner = asyncio.create_task(self._run(item))
            self._active[item] = runner
            # The completion callback also handles cancellation before _run starts.
            runner.add_done_callback(lambda task, request=item: self._finish(request, task))

    async def _run(self, item):
        if item.future.cancelled():
            raise asyncio.CancelledError
        item.started = True
        try:
            return await item.run()
        except asyncio.CancelledError as exc:
            self._abort(item, 'client_cancellation_backend_state_unknown', exc)
            raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            self._abort(item, 'client_timeout_backend_state_unknown', exc)
            raise
        except (ConnectionError, httpx.TransportError) as exc:
            self._abort(item, 'transport_error_backend_state_unknown', exc)
            raise

    def _finish(self, item, runner):
        del self._active[item]
        self._reserved -= item.reservation
        self.log('request_release', task_id=item.task_id, step=item.step,
                 reservation_tokens=item.reservation, reserved_tokens=self._reserved,
                 in_flight_requests=len(self._active))
        if runner.cancelled():
            item.future.cancel()
        else:
            error = runner.exception()
            if not item.future.done():
                if error is None:
                    item.future.set_result(runner.result())
                else:
                    item.future.set_exception(error)
        self._schedule_dispatch()

    def _cancel_active(self, item):
        runner = self._active.get(item)
        if runner is None or runner.done() or runner.cancelling():
            return
        if item.started:
            self._abort(item, 'client_cancellation_backend_state_unknown', asyncio.CancelledError())
        runner.cancel()

    def _aborted_request(self, task_id, step):
        self.log('request_reject', task_id=task_id, step=step,
                 reason='scheduler_aborted', error=self._abort_error)
        return SchedulerAborted(self._abort_error)

    def _abort(self, item, reason, error):
        if self._abort_error is not None or self._closed:
            return
        self._abort_error = 'scheduler stopped admitting requests because backend idleness is unknown'
        self.log('scheduler_abort', task_id=item.task_id, step=item.step,
                 reason=reason, error=repr(error)[:300])
        for pending in self._pending:
            if not pending.future.done():
                pending.future.set_exception(self._aborted_request(pending.task_id, pending.step))
        self._pending.clear()

    async def close(self):
        """Stop admissions and await cleanup of outstanding request callbacks."""
        self._closed = True
        for item in self._pending:
            item.future.cancel()
        self._pending.clear()
        running = list(self._active.values())
        for runner in running:
            if not runner.cancelling():
                runner.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
