"""
Left players. Each one sees the ball LATE (reaction time), guesses where it will arrive like a person
does, aims with a small error and obeys the same speed limit as a visitor. Styles:
  tracker : follows the ball and returns it with the middle of the paddle
  edge    : hits with the edges on purpose, for steep angles
  smash   : like edge, always away from where the AI stands
  kickoff : two steep returns after every serve, then calm play (Youssouf's strategy)
  switch  : steep returns, one up, one down. NEVER used in training: it is the surprise of the exam
"""
from collections import deque
import numpy as np
from .duel import BALL_X, BALL_Y, SERVE

STYLES = ("tracker", "edge", "smash", "kickoff"); UNSEEN = "switch"


class Scripted:
    def __init__(self, style, delay=(6, 14), error=(0.5, 3.0), wobble=(0.0, 6.0)):
        self.style, self.delay_range, self.error_range, self.wobble_range = style, delay, error, wobble

    def reset(self, rng):
        self.rng = rng; self.delay = int(rng.integers(self.delay_range[0], self.delay_range[1] + 1))
        self.error = float(rng.uniform(*self.error_range)); self.slip = 0.0
        lo, hi = self.wobble_range                                                   # extra error on steep shots, like a person (0 = never)
        self.wobble = lo if lo == hi else 0.0 if rng.random() < 0.3 else float(rng.uniform(lo, hi))   # training: 3 in 10 are perfect
        self.seen = deque(maxlen=self.delay + 5)
        self.coming, self.returns, self.aim, self.side = False, 0, 0.0, 1

    def _choose(self, ram):
        """One aim per return: where the ball should touch the paddle (0 = middle, about 8 = edge)."""
        steep = self.style in ("edge", "smash", UNSEEN) or (self.style == "kickoff" and self.returns < 2)
        if self.style == "smash": self.side = 1 if ram[51] > 120 else -1
        elif self.style == UNSEEN: self.side = -self.side
        else: self.side = 1 if self.rng.random() < 0.5 else -1
        self.aim = (self.side * self.rng.uniform(5, 8) if steep else 0.0) + self.rng.normal(0, self.error)
        if self.wobble: self.slip = self.rng.normal(0, self.wobble)

    def move(self, pad, ram):
        if ram[SERVE]: self.returns = 0
        self.seen.append((int(ram[BALL_X]), int(ram[BALL_Y])))
        (x0, y0), (x, y) = self.seen[0], self.seen[min(4, len(self.seen) - 1)]     # 4 frames apart, both late
        if not y or not y0 or abs(x - x0) > 40: self.coming = False; return         # no ball on screen
        coming = x < x0
        if coming and not self.coming: self._choose(ram)
        if self.coming and not coming: self.returns += 1
        self.coming = coming
        if not coming: pad.follow(120); return                                       # wait near the middle
        land = y + (y - y0) * max(0, x - 69) / (x0 - x)                              # straight line to the paddle
        span = 2 * (204 - 48); land = (land - 48) % span                             # bounces on the walls
        land = 48 + (land if land <= 156 else span - land)
        pad.follow(land - 4 + self.aim + self.slip * min(3.0, abs(y - y0) / (x0 - x)))


class Frozen:
    """A past version of the AI on the left. Its action is computed outside, from the mirrored view."""
    def __init__(self): self.action = 0
    def reset(self, rng): self.action = 0
    def move(self, pad, ram): pad.keys({2: -1, 4: -1, 3: 1, 5: 1}.get(self.action, 0))
