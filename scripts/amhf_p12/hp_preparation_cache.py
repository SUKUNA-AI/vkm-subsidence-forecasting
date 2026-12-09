"""Byte-bounded retention of owner-supplied, deterministic FP64 rows."""

from collections import OrderedDict
from threading import Lock


class HPPreparationCache:
    """Retain immutable owned arrays and perform one build per admitted key.

    Callers copy the returned values into their own minibatch. The reservation
    bounds cache-owned rows, separately from output batches, solver workspace,
    NumPy mapping pages and pinned staging.
    """

    def __init__(self, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError("HP row cache requires a nonnegative byte budget")
        self.budget_bytes = budget_bytes
        self.resident_bytes = 0
        self.hits = self.misses = self.evictions = 0
        self._entries = OrderedDict()
        self._lock = Lock()

    def get(self, key, size, build):
        if type(size) is not int or size <= 0:
            raise ValueError("HP row cache needs a positive byte reservation")
        with self._lock:
            if key in self._entries:
                amount, rows = self._entries[key]
                if amount != size:
                    raise ValueError("HP row cache key was rebound to a different reservation")
                self.hits += 1
                self._entries.move_to_end(key)
                return rows
            self.misses += 1
            if size > self.budget_bytes:
                return build()
            while self.resident_bytes + size > self.budget_bytes:
                _, (amount, _) = self._entries.popitem(last=False)
                self.resident_bytes -= amount
                self.evictions += 1
            rows = build()
            if sum(row.nbytes for row in rows) != size:
                raise ValueError("HP row cache bytes differ from the reservation")
            for row in rows:
                row.setflags(write=False)
            self._entries[key] = size, rows
            self.resident_bytes += size
            return rows

    def clear(self):
        with self._lock:
            self._entries.clear()
            self.resident_bytes = 0
