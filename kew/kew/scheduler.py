import asyncio
import logging
import time
from typing import Any, Dict

from .exceptions import TaskAlreadyExistsError
from .manager import TaskQueueManager
from .models import ScheduleConfig

logger = logging.getLogger(__name__)


class TaskScheduler:
    """Periodic task scheduler that submits tasks to kew queues on intervals."""

    def __init__(self, manager: TaskQueueManager) -> None:
        self._manager = manager
        self._redis = manager._redis
        self._shutdown_event = manager._shutdown_event
        self._schedules: Dict[str, Dict[str, Any]] = {}

    def register_schedule(self, config: ScheduleConfig) -> None:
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

                # Sleep until next boundary, but wake if shutdown
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=sleep_duration,
                    )
                    break  # shutdown signaled
                except asyncio.TimeoutError:
                    pass  # normal: sleep completed

                if self._shutdown_event.is_set():
                    break

                task_id = f"{config.name}:{int(next_run * 1000)}"

                # Dedup: check if already submitted by another process
                task_key = f"{self._manager.TASK_KEY_PREFIX}{task_id}"
                if await self._redis.exists(task_key):
                    continue

                try:
                    await self._manager.submit_task(
                        task_id=task_id,
                        queue_name=config.queue_name,
                        task_type=config.task_type,
                        task_func=config.task_func,
                        priority=config.priority,
                        *config.args,
                        **config.kwargs,
                    )
                    logger.info(
                        f"Schedule '{config.name}' submitted task {task_id}"
                    )
                except TaskAlreadyExistsError:
                    pass

            except Exception as e:
                logger.error(f"Schedule '{config.name}' error: {e}")
                await asyncio.sleep(1)
