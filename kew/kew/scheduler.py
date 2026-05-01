import asyncio
import logging
import time
from typing import Any, Dict

import redis.asyncio as aioredis

from .exceptions import TaskAlreadyExistsError
from .manager import TaskQueueManager
from .models import ScheduleConfig

logger = logging.getLogger(__name__)


class TaskScheduler:
    """Periodic task scheduler that submits tasks to kew queues on intervals."""

    def __init__(self, manager: TaskQueueManager) -> None:
        if manager._redis is None:
            raise RuntimeError(
                "TaskQueueManager must be initialized before creating "
                "TaskScheduler. Call 'await manager.initialize()' first."
            )
        self._manager = manager
        self._redis = manager._redis
        self._shutdown_event = manager._shutdown_event
        self._schedules: Dict[str, Dict[str, Any]] = {}

    async def register_schedule(self, config: ScheduleConfig) -> None:
        if config.name in self._schedules:
            raise ValueError(
                f"Schedule '{config.name}' already registered"
            )

        task = asyncio.create_task(
            self._run_schedule(config),
            name=f"kew-schedule-{config.name}",
        )
        self._schedules[config.name] = {"config": config, "task": task}
        logger.info(
            f"Registered schedule '{config.name}' "
            f"(every {config.interval_seconds}s on queue "
            f"'{config.queue_name}')"
        )

    def _calculate_next_run(self, config: ScheduleConfig) -> float:
        """Calculate next run as epoch timestamp, aligned to interval boundaries."""
        now = time.time()
        interval_s = config.interval_seconds
        next_boundary = (int(now / interval_s) + 1) * interval_s
        return next_boundary

    async def _run_schedule(self, config: ScheduleConfig) -> None:
        """Per-schedule coroutine that submits tasks at each interval."""
        while not self._shutdown_event.is_set():
            try:
                next_run = self._calculate_next_run(config)
                sleep_duration = max(0, next_run - time.time())

                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=sleep_duration,
                    )
                    break
                except asyncio.TimeoutError:
                    pass

                if self._shutdown_event.is_set():
                    break

                task_id = f"{config.name}:{int(next_run * 1000)}"

                # Fast-path dedup: skip serialization if task already exists.
                # The real atomicity guarantee is in submit_task's Lua script
                # (TaskAlreadyExistsError below).
                task_key = f"{self._manager.TASK_KEY_PREFIX}{task_id}"
                if await self._redis.exists(task_key):
                    logger.debug(
                        f"Schedule '{config.name}' task {task_id} "
                        "already exists (skipping)"
                    )
                    continue

                try:
                    await self._manager.submit_task(
                        task_id,
                        config.queue_name,
                        config.task_type,
                        config.task_func,
                        config.priority,
                        *config.args,
                        **config.kwargs,
                    )
                    logger.info(
                        f"Schedule '{config.name}' submitted task {task_id}"
                    )
                except TaskAlreadyExistsError:
                    logger.debug(
                        f"Schedule '{config.name}' task {task_id} "
                        "already submitted by another process (dedup)"
                    )

            except (
                aioredis.ConnectionError,
                aioredis.TimeoutError,
            ) as e:
                logger.warning(
                    f"Schedule '{config.name}' transient Redis error: {e}"
                )
                await asyncio.sleep(1)
            except Exception as e:
                logger.error(
                    f"Schedule '{config.name}' error "
                    f"({type(e).__name__}): {e}",
                    exc_info=True,
                )
                break
