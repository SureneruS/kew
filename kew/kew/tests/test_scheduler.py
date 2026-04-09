import asyncio

import pytest

from kew import QueueConfig, QueuePriority, TaskQueueManager, TaskStatus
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
        scheduler.register_schedule(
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
        scheduler.register_schedule(
            ScheduleConfig(
                name="dup-schedule",
                queue_name="sched_q",
                task_func=dummy_task,
                interval_seconds=60,
            )
        )

        with pytest.raises(ValueError, match="already registered"):
            scheduler.register_schedule(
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
    """Schedule with 1s interval submits tasks at ~1s intervals."""
    manager = TaskQueueManager(
        redis_url="redis://localhost:6379", cleanup_on_start=True
    )
    await manager.initialize()

    try:
        await manager.create_queue(
            QueueConfig(name="interval_q", max_workers=2)
        )

        scheduler = TaskScheduler(manager)
        scheduler.register_schedule(
            ScheduleConfig(
                name="basic-interval",
                queue_name="interval_q",
                task_func=simple_scheduled_task,
                interval_seconds=1,
                priority=QueuePriority.MEDIUM,
                kwargs={"value": 5},
            )
        )

        # Wait for at least 2 tasks to be submitted
        await asyncio.sleep(2.5)

        # Check that tasks were created in Redis
        task_count = 0
        async for key in manager._redis.scan_iter("task:basic-interval:*"):
            task_count += 1

        assert task_count >= 2, (
            f"Expected at least 2 tasks, got {task_count}"
        )

    finally:
        await manager.shutdown()
