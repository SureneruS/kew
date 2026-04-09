import asyncio
import logging
import time
from typing import Any, Dict

import redis.asyncio as redis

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

    def _wrap_with_lock_release(
        self, func: Any, lock_key: str
    ) -> Any:
        """Wrap task_func to release Redis lock after completion."""
        redis_url = self._manager._redis_url

        async def _wrapped(*args: Any, **kwargs: Any) -> Any:
            r = redis.from_url(redis_url)
            try:
                return await func(*args, **kwargs)
            finally:
                await r.delete(lock_key)
                await r.aclose()

        return _wrapped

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

                # Overlap prevention: acquire lock if configured
                if config.wait_for_completion:
                    lock_key = f"kew:schedule_lock:{config.name}"
                    acquired = await self._redis.set(
                        lock_key,
                        task_id,
                        nx=True,
                        ex=config.timeout_seconds,
                    )
                    if not acquired:
                        logger.warning(
                            f"Schedule '{config.name}' skipped "
                            "— previous run still active"
                        )
                        continue

                # Dedup: check if already submitted by another process
                task_key = f"{self._manager.TASK_KEY_PREFIX}{task_id}"
                if await self._redis.exists(task_key):
                    continue

                # Wrap task_func to release lock on completion
                submit_func = config.task_func
                if config.wait_for_completion:
                    submit_func = self._wrap_with_lock_release(
                        config.task_func,
                        f"kew:schedule_lock:{config.name}",
                    )

                try:
                    await self._manager.submit_task(
                        task_id=task_id,
                        queue_name=config.queue_name,
                        task_type=config.task_type,
                        task_func=submit_func,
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
