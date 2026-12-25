"""
Two-player Pong on the real Atari game, for training and exams.

The Arcade Learning Environment only gives commands to the RIGHT paddle (our AI). The LEFT one is
driven through the console memory, in the same way as in web/atari.js:
  - RAM 23, bit 4 = "the left player is the computer". Cleared, the cartridge stops moving that paddle.
  - RAM 59 = position of the left player's controller. The game copies it itself, so the bounces,
    the collisions and the serves stay those of the original game.
  - The single frame that launches a serve (RAM 11 == 1) is left untouched: that branch needs the bit.
"""
import cv2, numpy as np
from ale_py import ALEInterface, LoggerMode, roms

ACTIONS = (0, 1, 3, 4, 11, 12)                  # what the 6 network outputs mean (0 = stay, 2/4 = up, 3/5 = down)
BALL_X, BALL_Y, SERVE, FLAGS, LEFT_Y, LEFT_POT = 49, 54, 11, 23, 21, 59
Y_MIN, Y_MAX, SPEED = 38, 202, 6                # left paddle limits; at most 6 rows per frame, like the AI's paddle
LEFT_GREY, RIGHT_GREY = 148, 147

cv2.setNumThreads(1)


def make_ale(seed):
    ALEInterface.setLoggerMode(LoggerMode.Error)
    ale = ALEInterface(); ale.setInt("random_seed", int(seed)); ale.setFloat("repeat_action_probability", 0.0)
    ale.loadROM(roms.get_rom_path("pong"))
    return ale


def mirror(screen):
    """The same moment seen by the other player (a frozen AI then plays on the left)."""
    m = screen[:, ::-1].copy(); m[:24] = np.roll(screen[:24], 80, axis=1)      # swap sides, keep the digits readable
    m[:2, :8], m[:2, 80:88] = screen[:2, :8], screen[:2, 80:88]
    left, right = m == LEFT_GREY, m == RIGHT_GREY
    m[left], m[right] = RIGHT_GREY, LEFT_GREY
    return m


def small(screen):
    return cv2.resize(screen, (84, 84), interpolation=cv2.INTER_AREA)


class LeftPaddle:
    """Movement rules shared by every left player, and by the visitor on the site: 2, 4, then 6 rows per frame."""
    def __init__(self): self.y, self.v = 120, 0
    def keys(self, direction):                   # -1 up, 0 nothing, +1 down
        if direction == 0: self.v = 0; return
        self.v = min(SPEED, self.v + 2) if self.v * direction > 0 or self.v == 0 else 2
        self.v = abs(self.v) * direction if direction > 0 else -abs(self.v)
        self._add(self.v)
    def follow(self, target):                    # mouse or finger
        d = int(max(-SPEED, min(SPEED, target - self.y))); self._add(int(d / 2) * 2)
    def _add(self, d): self.y = max(Y_MIN, min(Y_MAX, self.y + d))


STEEP = 1.5                                      # rows per column: a shot this steep is hard to reach


class Match:
    """One game: right = actions given to step(); left = a player from players.py, or None for the Atari CPU."""
    def __init__(self, seed, left=None, noops=30, mirrored=False):
        self.rng = np.random.default_rng(seed); self.ale = make_ale(seed); self.noops, self.mirrored = noops, mirrored
        self.reset(left)

    def reset(self, left=None):
        self.ale.reset_game(); self.left, self.pad = left, LeftPaddle(); self.score = [0, 0]; self.decisions = 0
        self.ball, self.shot = None, None        # last ball position and direction; steepness of the shot the AI has just played, once per shot
        if left is not None: left.reset(self.rng)
        for _ in range(self.rng.integers(0, self.noops + 1)): self._frame(0)
        s = self.ale.getScreenGrayscale().reshape(210, 160); f = small(s)
        self.stack = np.stack([f] * 4)
        if self.mirrored: self.mstack = np.stack([small(mirror(s))] * 4)
        return self.stack

    def _frame(self, action):
        ram = self.ale.getRAM()
        if self.left is not None:
            self.left.move(self.pad, ram)
            if ram[SERVE] != 1:
                self.ale.setRAM(LEFT_Y, self.pad.y); self.ale.setRAM(LEFT_POT, self.pad.y)
                self.ale.setRAM(FLAGS, int(ram[FLAGS]) & ~16)
        r = self.ale.act(ACTIONS[action])
        if r > 0: self.score[1] += 1
        elif r < 0: self.score[0] += 1
        return r

    def step(self, action, left_action=None):
        """One decision = 4 frames. Returns (reward for the right player, finished)."""
        if left_action is not None: self.left.action = left_action
        total = 0
        for k in range(4):
            total += self._frame(action)
            if k == 2: before = self.ale.getScreenGrayscale().reshape(210, 160).copy()
            if self.ale.game_over(): break
        s = self.ale.getScreenGrayscale().reshape(210, 160)
        if k == 3: s = np.maximum(s, before)
        self.stack = np.concatenate([self.stack[1:], small(s)[None]])
        if self.mirrored: self.mstack = np.concatenate([self.mstack[1:], small(mirror(s))[None]])
        self._watch_shot(bool(total)); self.decisions += 1
        return total, self.ale.game_over()

    def _watch_shot(self, scored):
        """self.shot = steepness just after the AI hits the ball (measured one decision later), otherwise None."""
        ram = self.ale.getRAM(); x, y = int(ram[BALL_X]), int(ram[BALL_Y]); self.shot = None
        if scored or not y: self.ball = None; return
        if self.ball is None: self.ball = (x, y, 0); return
        px, py, state = self.ball; dx = x - px                # state: 1 = coming to the AI, 2 = just hit
        if dx < 0 and state == 2: self.shot = abs(y - py) / -dx; state = 0
        elif dx < 0 and state == 1: state = 2
        elif dx > 0: state = 1
        self.ball = (x, y, state)
