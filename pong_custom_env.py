"""
Lightweight custom Pong environment (pure Python + NumPy, no Atari ROM needed).

This is the "custom env" the small MLP agents were trained on. The exact same
physics is re-implemented in JavaScript in web/pong.js so the trained agent
can play in the browser.

State (6 floats, all roughly in [-1, 1]):
    ball_x / W, ball_y / H, ball_vx / VMAX, ball_vy / VMAX,
    agent_paddle_center_y / H, opponent_paddle_center_y / H
Actions: 0 = stay, 1 = up, 2 = down
The agent controls the RIGHT paddle; the opponent (left) is scripted or human.
"""
import numpy as np

W, H = 640, 480
PADDLE_W, PADDLE_H = 10, 60
BALL = 10
PADDLE_SPEED = 8
BALL_SPEED = 7
SPEEDUP = 1.03
MAX_MULT = 3.0
VMAX = BALL_SPEED * MAX_MULT
OPP_SPEED_RATIO = 0.7
WIN_SCORE = 5


class CustomPongEnv:
    def __init__(self, seed=None, opponent_speed_ratio=OPP_SPEED_RATIO):
        self.rng = np.random.default_rng(seed)
        self.opp_ratio = opponent_speed_ratio
        self.reset()

    # ------------------------------------------------------------------
    def _serve(self, direction):
        self.bx, self.by = W / 2, H / 2
        angle = self.rng.uniform(-0.6, 0.6)
        self.speed = BALL_SPEED
        self.vx = direction * self.speed * np.cos(angle)
        self.vy = self.speed * np.sin(angle)

    def reset(self):
        self.ay = H / 2          # agent (right) paddle center
        self.oy = H / 2          # opponent (left) paddle center
        self.agent_score = 0
        self.opp_score = 0
        self.steps = 0
        self._serve(self.rng.choice([-1, 1]))
        return self.state()

    def state(self):
        return np.array([self.bx / W, self.by / H, self.vx / VMAX, self.vy / VMAX,
                         self.ay / H, self.oy / H], dtype=np.float32)

    # ------------------------------------------------------------------
    def _bounce(self, paddle_y, direction):
        offset = np.clip((self.by - paddle_y) / (PADDLE_H / 2), -1, 1)
        self.speed = min(self.speed * SPEEDUP, VMAX)
        angle = offset * 0.8
        self.vx = direction * self.speed * np.cos(angle)
        self.vy = self.speed * np.sin(angle)

    def step(self, action, opponent_action=None):
        """opponent_action: None = scripted opponent, else 0/1/2 (human)."""
        self.steps += 1
        reward = 0.0
        if action == 1:
            self.ay -= PADDLE_SPEED
        elif action == 2:
            self.ay += PADDLE_SPEED
        if opponent_action is None:
            diff = self.by - self.oy
            self.oy += np.clip(diff, -PADDLE_SPEED * self.opp_ratio, PADDLE_SPEED * self.opp_ratio)
        elif opponent_action == 1:
            self.oy -= PADDLE_SPEED
        elif opponent_action == 2:
            self.oy += PADDLE_SPEED
        half = PADDLE_H / 2
        self.ay = float(np.clip(self.ay, half, H - half))
        self.oy = float(np.clip(self.oy, half, H - half))

        self.bx += self.vx
        self.by += self.vy
        if self.by < BALL / 2 or self.by > H - BALL / 2:
            self.vy = -self.vy
            self.by = float(np.clip(self.by, BALL / 2, H - BALL / 2))

        # right paddle (agent) at x = W - 20
        if self.vx > 0 and W - 20 - PADDLE_W <= self.bx + BALL / 2 <= W - 20 + self.speed \
                and abs(self.by - self.ay) <= half + BALL / 2:
            self._bounce(self.ay, -1)
            self.bx = W - 20 - PADDLE_W - BALL / 2
            reward += 0.1
        # left paddle (opponent) at x = 20
        if self.vx < 0 and 20 - self.speed <= self.bx - BALL / 2 <= 20 + PADDLE_W \
                and abs(self.by - self.oy) <= half + BALL / 2:
            self._bounce(self.oy, 1)
            self.bx = 20 + PADDLE_W + BALL / 2

        if self.bx > W:
            self.opp_score += 1
            reward -= 1.0
            self._serve(-1)
        elif self.bx < 0:
            self.agent_score += 1
            reward += 1.0
            self._serve(1)

        done = self.agent_score >= WIN_SCORE or self.opp_score >= WIN_SCORE or self.steps >= 20000
        info = {"player_score": self.agent_score, "opponent_score": self.opp_score}
        return self.state(), reward, done, info
