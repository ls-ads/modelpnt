"""Model-independent closed-loop load sweep with FIFO collection."""
from collections import deque
from time import perf_counter


def grid(items, levels=(1, 2, 4)):
    if not levels or levels[0] != 1 or sorted(set(levels)) != list(levels):
        raise ValueError("levels must increase from one")
    for width in levels:
        if items % width:
            raise ValueError("partial batches would bias the comparison")
    return sorted(((depth, width) for width in levels for depth in levels if depth*width <= items),
                  key=lambda pair: (max(pair), pair[0]*pair[1], pair[0]))


def measure(items, depth, width, submit, collect, clock=perf_counter):
    """Bound outstanding jobs, including those running or awaiting retrieval."""
    if min(depth, width) < 1 or depth*width > len(items) or len(items) % width:
        raise ValueError("incomplete load cell")
    pending = deque()
    records = []
    start = clock()

    def receive():
        offset, ticket, sent = pending.popleft()
        receipt = collect(ticket)
        now = clock()
        records.append(dict(offset=offset, sent=sent-start, received=now-start, receipt=receipt))

    for offset in range(0, len(items), width):
        if len(pending) == depth:
            receive()
        sent = clock()
        pending.append((offset, submit(items[offset:offset+width]), sent))
    while pending:
        receive()
    return dict(depth=depth, width=width, seconds=records[-1]["received"], records=records)
