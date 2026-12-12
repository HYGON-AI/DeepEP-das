class RDMABytes(int):
    """RDMA buffer sizes for the two rocSHMEM symmetric heaps.

    ``send`` is the HDP heap requirement and ``recv`` the XDP heap
    requirement.  The class is an ``int`` subclass so callers that validate
    ``isinstance(hint, int)`` (e.g. the vLLM HCU DeepEP low-latency hint
    validation) keep working without framework changes.  The integer value
    is initialized to ``send + recv``; the authoritative heap sizes remain
    the mutable ``send`` / ``recv`` attributes.

    All Python protocol methods that the supported frameworks use
    (comparisons, ``max``, hashing/equality, int/string/format conversion,
    pickling) read ``send`` / ``recv`` / ``total`` rather than the frozen
    PyLong payload, because ``max`` may merge another hint into this object
    in place after construction.  Do not pass a merged instance to C APIs
    that read PyLong digits directly (or format it with ``%d``): those
    bypass these overrides and observe the construction-time value.

    ``a < b`` keeps the framework buffer-cache semantics: it is True when
    ``a`` cannot satisfy ``b`` on at least one side.  It is not a numeric
    ordering.

    ``max(a, b)`` is made element-wise by ``__gt__``: Python's built-in
    max returns its second operand when ``b > a`` is true, so ``__gt__``
    merges the first operand into ``self`` in place before returning.
    This keeps existing ``max(hint, previous)`` call sites correct.
    ``previous`` must be a temporary accumulator, not a stored Buffer
    attribute.
    """

    def __new__(cls, send: int, recv: int):
        send_i = int(send)
        recv_i = int(recv)
        obj = super().__new__(cls, send_i + recv_i)
        obj.send = send_i
        obj.recv = recv_i
        return obj

    def __init__(self, send: int, recv: int):
        # Attributes are initialized in __new__ because int is immutable.
        pass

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

    def __le__(self, other):
        if isinstance(other, RDMABytes):
            return self.send <= other.send and self.recv <= other.recv
        return self.total <= int(other)

    def __ge__(self, other):
        if isinstance(other, RDMABytes):
            return self.send >= other.send and self.recv >= other.recv
        return self.total >= int(other)

    def __eq__(self, other):
        # Keep the old int-subclass equality semantics: compare totals.
        if isinstance(other, RDMABytes):
            return self.total == other.total
        if isinstance(other, int):
            return self.total == other
        return NotImplemented

    def __ne__(self, other):
        eq = self.__eq__(other)
        if eq is NotImplemented:
            return NotImplemented
        return not eq

    def __hash__(self):
        return hash(self.total)

    def __bool__(self):
        return self.total > 0

    def __int__(self):
        return self.total

    def __index__(self):
        return self.total

    def __reduce__(self):
        return (self.__class__, (self.send, self.recv))

    def __truediv__(self, other):
        return self.total / other

    def __format__(self, spec):
        return format(self.total, spec)

    def __str__(self):
        return str(self.total)

    def __repr__(self):
        return (f"RDMABytes(send={self.send}, recv={self.recv}, "
                f"total={self.total})")
