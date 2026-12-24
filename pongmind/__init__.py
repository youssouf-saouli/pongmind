"""PongMind: a Deep Q-Network that plays the real Atari 2600 Pong."""
import os

STAGE1 = "models/pong_atari_dqn.pth"        # after 1 million decisions against the Atari CPU only
STAGE2 = "models/pong_selfplay.pth"         # after self-play and varied opponents


def shipped():
    """The model used by the website."""
    return STAGE2 if os.path.exists(STAGE2) else STAGE1
