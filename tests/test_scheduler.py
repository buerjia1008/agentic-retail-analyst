import unittest

from app import BoundedScheduler


class BoundedSchedulerTests(unittest.TestCase):
    def test_bounded_concurrency_and_queue_rejection(self):
        scheduler = BoundedScheduler(max_concurrent=2, max_queue=1, timeout_seconds=0.2)
        ok1, _, _ = scheduler.acquire()
        ok2, _, _ = scheduler.acquire()
        self.assertTrue(ok1 and ok2)
        # third one is admitted into the queue (waiting), fourth is rejected because queue is full
        ok3, _, reason3 = scheduler.acquire()  # noqa: F841 - blocks until timeout (no release)
        self.assertFalse(ok3)
        self.assertEqual(reason3, "queue_timeout")
        scheduler.release()
        scheduler.release()
        ok4, _, _ = scheduler.acquire()
        self.assertTrue(ok4)
        scheduler.release()
        self.assertEqual(scheduler.metrics()["active"], 0)

    def test_queue_full_fast_rejection(self):
        scheduler = BoundedScheduler(max_concurrent=1, max_queue=0, timeout_seconds=0.5)
        ok1, _, _ = scheduler.acquire()
        self.assertTrue(ok1)
        ok2, retry_after, reason = scheduler.acquire()
        self.assertFalse(ok2)
        self.assertEqual(reason, "queue_full")
        self.assertGreater(retry_after, 0)
        self.assertEqual(scheduler.metrics()["rejected_overload"], 1)


if __name__ == "__main__":
    unittest.main()
