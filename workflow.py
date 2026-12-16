"""Selective recovery for pure tasks that consume and return integers."""

from collections.abc import Callable
from dataclasses import dataclass
from graphlib import TopologicalSorter


@dataclass(frozen=True)
class Task:
    inputs: tuple[str, ...]
    compute: Callable[..., int]


class Workflow:
    """Cache one validated snapshot. An exception leaves the previous snapshot intact."""

    def __init__(self, sources, tasks):
        self._sources = frozenset(sources)
        self._tasks = dict(tasks)
        if self._sources.intersection(tasks):
            raise ValueError("A source cannot also be a computed value")
        deps = {name: task.inputs for name, task in tasks.items()}
        order = tuple(TopologicalSorter(deps).static_order())
        if set(order) - self._sources - tasks.keys():
            raise ValueError("Unknown input")
        self._order = [name for name in order if name in tasks]
        self._snapshot = {}

    def update(self, sources, *, validate, full=False):
        """Pass all current sources, including unchanged ones, and a release check."""
        if sources.keys() != self._sources or any(
            type(v) is not int for v in sources.values()
        ):
            raise ValueError("Expected an integer for every declared source")
        candidate = dict(sources)
        changed = {k for k, value in sources.items() if self._snapshot.get(k) != value}
        executed = []
        for name in self._order:
            task = self._tasks[name]
            if full or name not in self._snapshot or changed.intersection(task.inputs):
                result = task.compute(*(candidate[k] for k in task.inputs))
                if type(result) is not int:
                    raise ValueError(f"Invalid result for {name}")
                executed.append(name)
                changed.add(name)
                candidate[name] = result
            else:
                candidate[name] = self._snapshot[name]
        if validate(candidate.copy()) is not True:
            raise ValueError("Release check failed")
        self._snapshot = candidate
        return candidate.copy(), tuple(executed)
