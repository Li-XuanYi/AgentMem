"""Full-recall controllers using only the rank at the last selected position."""


class Full:
    """Choose when to collect known pairs, keeping exploration order fixed.

    peak_held counts all revealed, uncollected positions, including a first
    flip and both cards of a mismatch. peak_clean samples only immediately
    before the first new card of an exploration turn.
    """

    def __init__(self, mode):
        if mode not in ("eager", "defer", "cap13"):
            raise ValueError(mode)
        self.mode = mode
        self._reset()

    def _reset(self):
        self._known = [[] for _ in range(13)]
        self._unseen = [4] * 13
        self._cursor = 0
        self._first = None
        self._held = 0
        self.peak_held = 0
        self.peak_clean = 0

    def _explore(self):
        if self._cursor == 52:
            raise RuntimeError("No unseen cards left")
        self._last = self._cursor
        self._cursor += 1
        return self._last

    def _pair_start(self):
        # Among eligible pairs, start with the oldest remembered position.
        if self._cursor < 52:
            if self.mode == "defer":
                return None
            if self.mode == "cap13":
                safe = min(
                    (row[0] for r, row in enumerate(self._known)
                     if len(row) >= 2 and (self._unseen[r] == 0 or len(row) == 3)),
                    default=None,
                )
                if safe is not None or self._held <= 13:
                    return safe
                # All remaining pairs have two unseen copies of their rank.
        return min((row[0] for row in self._known if len(row) >= 2), default=None)

    def act(self, obs, reward):
        """Process the last flip and return one position. None starts a game."""
        if reward is None:
            self._reset()
            return self._explore()

        p = self._last
        rank = obs[p]
        row = self._known[rank]
        if p not in row:
            row.append(p)
            self._unseen[rank] -= 1
            self._held += 1

        if self._first is None:
            self._first = (p, rank)
            self.peak_held = max(self.peak_held, self._held)
            if len(row) == 1:
                return self._explore()
            self._last = row[0] if row[0] != p else row[1]
            return self._last

        q, first_rank = self._first
        self._first = None
        if first_rank == rank:
            row.remove(q)
            row.remove(p)
            self._held -= 2
        self.peak_held = max(self.peak_held, self._held)
        pair = self._pair_start()
        if pair is not None:
            self._last = pair
            return pair
        self.peak_clean = max(self.peak_clean, self._held)
        return self._explore()
