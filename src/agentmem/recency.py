"""A fixed-capacity baseline that keeps the latest observations."""

from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class RecencyMemory(Generic[T]):
    """Keep up to capacity items in arrival order. Zero disables retention."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an integer")
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self._items: deque[T] = deque(maxlen=capacity)

    def write(self, item: T) -> None:
        """Append one item, evicting the oldest at capacity."""
        self._items.append(item)

    def read(self) -> tuple[T, ...]:
        """Return a shallow snapshot, oldest first."""
        return tuple(self._items)

    def clear(self) -> None:
        """Drop the stored items before an independent run."""
        self._items.clear()
