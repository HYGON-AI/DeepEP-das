class RDMABytes:
    """RDMA buffer sizes for the two rocSHMEM symmetric heaps.

    ``send`` is the HDP heap requirement and ``recv`` the XDP heap
    requirement.  The class is intentionally not an ``int`` subclass: the
    two heaps are independent, and a single scalar cannot describe both
    without losing one side.

    ``a < b`` keeps the framework buffer-cache semantics: it is True when
    ``a`` cannot satisfy ``b`` on at least one side.  It is not a numeric
    ordering.

    ``max(a, b)`` is made element-wise by ``__gt__``: Python's built-in
    max returns its second operand when ``b > a`` is true, so ``__gt__``
    merges the first operand into ``self`` in place before returning.
    This keeps existing ``max(hint, previous)`` call sites correct.
    ``previous`` must be a temporary accumulator, not a stored Buffer
    attribute.

    Only ``0`` is supported as the plain-int operand to the built-in
    ``max``; the known call sites use ``max(hint, 0)`` /
    ``max(hint, previous)``.  Other ints are treated as uniform in
    comparisons, but ``max(hint, v)`` would return the int ``v`` itself if
    the hint is insufficient.
    """

    def __init__(self, send: int, recv: int):
        self.send = int(send)
        self.recv = int(recv)

    @property
    def total(self) -> int:
        return self.send + self.recv

    @staticmethod
    def _pair(other):
        if isinstance(other, RDMABytes):
            return other.send, other.recv
        if isinstance(other, (tuple, list)) and len(other) == 2:
            return int(other[0]), int(other[1])
        value = int(other)
        return value, value

    def __lt__(self, other):
        send, recv = self._pair(other)
        return self.send < send or self.recv < recv

    def __gt__(self, other):
        if isinstance(other, RDMABytes):
            # Built-in max evaluates ``item > maxitem`` and then returns
            # ``item``.  Merge maxitem into item so the returned object
            # satisfies both operands.
            self.send = max(self.send, other.send)
            self.recv = max(self.recv, other.recv)
            return True
        return self.total > int(other)

    def __eq__(self, other):
        # Keep the old int-subclass equality semantics: compare totals.
        if isinstance(other, RDMABytes):
            return self.total == other.total
        if isinstance(other, int):
            return self.total == other
        return NotImplemented

    def __hash__(self):
        return hash(self.total)

    def __bool__(self):
        return self.total > 0

    def __int__(self):
        return self.total

    def __truediv__(self, other):
        return self.total / other

    def __format__(self, spec):
        return format(self.total, spec)

    def __str__(self):
        return str(self.total)

    def __repr__(self):
        return (f"RDMABytes(send={self.send}, recv={self.recv}, "
                f"total={self.total})")
