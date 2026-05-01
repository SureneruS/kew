import asyncio

import pytest

from kew import QueueConfig, QueuePriority, TaskQueueManager
from kew.models import ScheduleConfig
from kew.scheduler import TaskScheduler


async def dummy_task() -> str:
    return "done"


@pytest.mark.asyncio
async def test_register_schedule():
    """Registering a schedule stores it and starts a coroutine."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="sched_q", max_workers=2)
        )

        scheduler = TaskScheduler(manager)
        await scheduler.register_schedule(
            ScheduleConfig(
                name="test-schedule",
                queue_name="sched_q",
                task_func=dummy_task,
                interval_seconds=60,
            )
        )

        assert "test-schedule" in scheduler._schedules
        assert scheduler._schedules["test-schedule"]["task"] is not None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_register_duplicate_schedule_rejected():
    """Registering two schedules with the same name raises ValueError."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="sched_q", max_workers=2)
        )

        scheduler = TaskScheduler(manager)
        await scheduler.register_schedule(
            ScheduleConfig(
                name="dup-schedule",
                queue_name="sched_q",
                task_func=dummy_task,
                interval_seconds=60,
            )
        )

        with pytest.raises(ValueError, match="already registered"):
            await scheduler.register_schedule(
                ScheduleConfig(
                    name="dup-schedule",
                    queue_name="sched_q",
                    task_func=dummy_task,
                    interval_seconds=60,
                )
            )
    finally:
        await manager.shutdown()


async def simple_scheduled_task(value: int) -> int:
    await asyncio.sleep(0.01)
    return value * 2


@pytest.mark.asyncio
async def test_basic_interval_submits_tasks():
    """Schedule with 1s interval submits tasks at boundary-aligned intervals."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="interval_q", max_workers=2)
        )

        scheduler = TaskScheduler(manager)
        await scheduler.register_schedule(
            ScheduleConfig(
                name="basic-interval",
                queue_name="interval_q",
                task_func=simple_scheduled_task,
                interval_seconds=1,
                priority=QueuePriority.MEDIUM,
                kwargs={"value": 5},
            )
        )

        await asyncio.sleep(3.5)

        task_count = 0
        async for key in manager._redis.scan_iter("task:basic-interval:*"):
            task_count += 1

        assert task_count >= 2, (
            f"Expected at least 2 tasks, got {task_count}"
        )

    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_multi_schedule_independent():
    """Multiple schedules run independently on different intervals."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="multi_q", max_workers=4)
        )

        scheduler = TaskScheduler(manager)

        await scheduler.register_schedule(
            ScheduleConfig(
                name="fast-schedule",
                queue_name="multi_q",
                task_func=simple_scheduled_task,
                interval_seconds=1,
                kwargs={"value": 1},
            )
        )

        await scheduler.register_schedule(
            ScheduleConfig(
                name="slow-schedule",
                queue_name="multi_q",
                task_func=simple_scheduled_task,
                interval_seconds=2,
                kwargs={"value": 2},
            )
        )

        await asyncio.sleep(4.5)

        fast_count = 0
        slow_count = 0
        async for key in manager._redis.scan_iter("task:fast-schedule:*"):
            fast_count += 1
        async for key in manager._redis.scan_iter("task:slow-schedule:*"):
            slow_count += 1

        assert fast_count >= 2, f"Expected >=2 fast tasks, got {fast_count}"
        assert slow_count >= 1, f"Expected >=1 slow tasks, got {slow_count}"
        assert fast_count > slow_count

    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_schedule_continues_submitting_after_worker_error():
    """Schedule keeps submitting tasks even when the worker fails executing one."""
    call_count = 0

    async def flaky_task() -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("First call fails")
        return "ok"

    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="error_q", max_workers=2)
        )

        scheduler = TaskScheduler(manager)
        await scheduler.register_schedule(
            ScheduleConfig(
                name="flaky-schedule",
                queue_name="error_q",
                task_func=flaky_task,
                interval_seconds=1,
            )
        )

        await asyncio.sleep(3.5)

        task_count = 0
        async for key in manager._redis.scan_iter("task:flaky-schedule:*"):
            task_count += 1

        assert task_count >= 2, (
            f"Expected >=2 tasks submitted, got {task_count}"
        )

    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_dedup_two_schedulers_same_process():
    """Two in-process schedulers with same config produce one task per tick."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="dedup_q", max_workers=2)
        )

        scheduler_a = TaskScheduler(manager)
        scheduler_b = TaskScheduler(manager)

        config = ScheduleConfig(
            name="dedup-schedule",
            queue_name="dedup_q",
            task_func=simple_scheduled_task,
            interval_seconds=1,
            kwargs={"value": 10},
        )

        await scheduler_a.register_schedule(config)
        await scheduler_b.register_schedule(config)

        await asyncio.sleep(3.5)

        task_count = 0
        async for key in manager._redis.scan_iter("task:dedup-schedule:*"):
            task_count += 1

        assert task_count >= 2, f"Expected >=2 tasks, got {task_count}"
        assert task_count <= 4, (
            f"Expected <=4 tasks (dedup prevents doubles), got {task_count}"
        )

    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_shutdown_stops_coroutines():
    """manager.shutdown() stops all schedule coroutines."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    await manager.create_queue(
        QueueConfig(name="shutdown_q", max_workers=2)
    )

    scheduler = TaskScheduler(manager)
    await scheduler.register_schedule(
        ScheduleConfig(
            name="shutdown-test",
            queue_name="shutdown_q",
            task_func=simple_scheduled_task,
            interval_seconds=1,
            kwargs={"value": 1},
        )
    )

    await asyncio.sleep(1.5)
    await manager.shutdown()
    await asyncio.sleep(0.1)

    sched_task = scheduler._schedules["shutdown-test"]["task"]
    assert sched_task.done(), (
        "Schedule coroutine should be done after shutdown"
    )


@pytest.mark.asyncio
async def test_no_catchup_after_late_start():
    """Starting late does not trigger catch-up of missed runs."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="catchup_q", max_workers=2)
        )

        scheduler = TaskScheduler(manager)
        await scheduler.register_schedule(
            ScheduleConfig(
                name="catchup-test",
                queue_name="catchup_q",
                task_func=simple_scheduled_task,
                interval_seconds=1,
                kwargs={"value": 1},
            )
        )

        await asyncio.sleep(3.5)

        task_count = 0
        async for key in manager._redis.scan_iter("task:catchup-test:*"):
            task_count += 1

        assert task_count <= 4, (
            f"Expected <=4 tasks (no catch-up), got {task_count}"
        )

    finally:
        await manager.shutdown()


# --- Validation and edge-case tests ---


def test_schedule_config_rejects_zero_interval():
    with pytest.raises(ValueError, match="interval_seconds must be positive"):
        ScheduleConfig(
            name="bad",
            queue_name="q",
            task_func=dummy_task,
            interval_seconds=0,
        )


def test_schedule_config_rejects_negative_interval():
    with pytest.raises(ValueError, match="interval_seconds must be positive"):
        ScheduleConfig(
            name="bad",
            queue_name="q",
            task_func=dummy_task,
            interval_seconds=-5,
        )


@pytest.mark.asyncio
async def test_scheduler_rejects_uninitialized_manager():
    manager = TaskQueueManager(redis_url="redis://localhost:6379")
    with pytest.raises(RuntimeError, match="must be initialized"):
        TaskScheduler(manager)


@pytest.mark.asyncio
async def test_permanent_error_stops_schedule():
    """A permanent error (e.g. nonexistent queue) stops the schedule coroutine."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        scheduler = TaskScheduler(manager)
        await scheduler.register_schedule(
            ScheduleConfig(
                name="bad-queue-schedule",
                queue_name="nonexistent_queue",
                task_func=dummy_task,
                interval_seconds=1,
            )
        )

        await asyncio.sleep(2.5)

        sched_task = scheduler._schedules["bad-queue-schedule"]["task"]
        assert sched_task.done(), (
            "Schedule should stop after permanent error (nonexistent queue)"
        )
    finally:
        await manager.shutdown()
