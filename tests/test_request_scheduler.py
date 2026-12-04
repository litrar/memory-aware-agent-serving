"""Exercise request admission and queue safety without an inference server."""

import asyncio
import unittest

import httpx

from request_scheduler import AdmissionRejected, RequestScheduler, SchedulerAborted


class RequestSchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.ready = {}
        self.submissions = []
        self.now = 0.0
        self.scheduler = RequestScheduler(2, 10, 1, self.log, clock=lambda: self.now)

    async def asyncTearDown(self):
        await self.scheduler.close()
        await asyncio.gather(*self.submissions, return_exceptions=True)

    def log(self, event, **fields):
        self.events.append((event, fields))
        if event == 'request_ready':
            self.ready.setdefault(fields['task_id'], asyncio.Event()).set()

    async def submit(self, task_id, reservation, run, *, step=0, **kwargs):
        task = asyncio.create_task(self.scheduler.submit(task_id, step, reservation, run, **kwargs))
        self.submissions.append(task)
        await asyncio.wait_for(self.ready.setdefault(task_id, asyncio.Event()).wait(), timeout=2)
        return task

    async def test_aged_request_drains_capacity_before_younger_work(self):
        blocker_started = asyncio.Event()
        release = asyncio.Event()
        started = []

        async def blocker():
            blocker_started.set()
            await release.wait()

        async def old():
            started.append('old')

        async def young():
            started.append('young')

        await self.submit('blocker', 6, blocker)
        await asyncio.wait_for(blocker_started.wait(), timeout=2)
        old_request = await self.submit('old', 8, old)
        self.now = 2.0
        young_request = await self.submit('young', 4, young, step=1)
        self.assertEqual(started, [])
        release.set()
        await asyncio.wait_for(asyncio.gather(old_request, young_request), timeout=2)
        self.assertEqual(started, ['old', 'young'])
        dispatches = [row for name, row in self.events if name == 'request_dispatch']
        self.assertEqual(dispatches[1]['reason'], 'aged')
        self.assertTrue(all(row['reserved_tokens'] <= 10 and row['in_flight_requests'] <= 2
                            for row in dispatches))

    async def test_returning_request_overtakes_unaged_new_work(self):
        release = asyncio.Event()
        started = []

        async def blocker():
            await release.wait()

        async def new():
            started.append('new')

        async def returning():
            started.append('returning')

        await self.submit('blocker', 10, blocker)
        new_request = await self.submit('new', 10, new)
        returning_request = await self.submit('returning', 10, returning, step=1)
        release.set()
        await asyncio.wait_for(asyncio.gather(new_request, returning_request), timeout=2)
        self.assertEqual(started, ['returning', 'new'])

    async def test_hard_oversize_is_rejected_even_when_the_forecast_fits(self):
        async def should_not_run():
            self.fail('oversized request reached the backend')

        async def fits():
            return 'ok'

        with self.assertRaises(AdmissionRejected):
            await self.scheduler.submit('oversize', 0, 8, should_not_run, hard_reservation=11)
        self.assertEqual(await self.scheduler.submit('fits', 0, 10, fits), 'ok')
        self.assertTrue(any(name == 'request_reject' and row['task_id'] == 'oversize'
                            for name, row in self.events))

    async def test_ambiguous_timeout_stops_queued_and_future_dispatch(self):
        timeout = asyncio.Event()

        async def running():
            await timeout.wait()
            raise httpx.ReadTimeout('backend status unknown')

        async def should_not_run():
            self.fail('work reached the backend after an ambiguous timeout')

        failed = await self.submit('running', 10, running)
        pending = await self.submit('pending', 10, should_not_run)
        timeout.set()
        with self.assertRaises(httpx.ReadTimeout):
            await asyncio.wait_for(failed, timeout=2)
        with self.assertRaises(SchedulerAborted):
            await asyncio.wait_for(pending, timeout=2)
        with self.assertRaises(SchedulerAborted):
            await self.scheduler.submit('future', 0, 1, should_not_run)
        self.assertEqual([row['task_id'] for name, row in self.events if name == 'request_dispatch'],
                         ['running'])
