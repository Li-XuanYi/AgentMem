"""Finite progress for up to two ordered stages of one or two go-to tasks."""
from dataclasses import dataclass

MODES = ("expert", "ledger", "serial", "skip", "early", "late", "boundary")


@dataclass(frozen=True)
class Program:
    groups: tuple[int, ...]
    targets: tuple[tuple[str, str | None], ...]

    @property
    def start(self):
        return (1 << len(self.targets)) - 1

    def matches(self, obj, color):
        return sum(1 << i for i,(kind,attr) in enumerate(self.targets)
                   if kind == obj and (attr is None or attr == color))

    def advance(self, pending, hits, mode="ledger", omit=False):
        """An arrival is processed only after a real action, never at reset.

        omit is a diagnostic single intervention chosen by the evaluator. The
        deployed ledger needs only the mask. A second group can use this
        action iff it was already active or the first group just finished.
        """
        crossed = False
        for j,group in enumerate(self.groups):
            todo = pending & group
            if not todo:
                continue
            front = todo & -todo
            found = todo & hits
            if not (front & found):
                # Only here can a match require an out-of-order receipt.
                if (mode == "serial" or (mode == "skip" and omit)
                        or (mode == "early" and j < len(self.groups)-1)
                        or (mode == "late" and j == len(self.groups)-1)
                        or (mode == "boundary" and crossed)):
                    found = 0
            pending ^= found
            if pending & group:
                break
            crossed = True
        return pending


def decode_stages(widths):
    if len(widths) not in (1,2) or any(w not in (1,2) for w in widths):
        raise ValueError("unsupported program")
    groups, offset = [], 0
    for width in widths:
        groups.append(((1 << width)-1) << offset)
        offset += width
    return tuple(groups)


def replay(widths, matches):
    """Independent reference semantics on materialized observation prefixes.

    A stage is done at the max of its individual first-hit times. Reuse the
    closing action of one stage in the next. Never used to select an action.
    """
    first_allowed = 0
    offset = 0
    remaining = (1 << sum(widths)) - 1
    for width in widths:
        finish = []
        for k in range(offset,offset+width):
            for t in range(first_allowed,len(matches)):
                if matches[t] & (1 << k):
                    remaining &= ~(1 << k)
                    finish.append(t)
                    break
        if len(finish) != width:
            break
        first_allowed = max(finish)
        offset += width
    return remaining
