"""Small MLP Q-network used with the custom Pong environment (6 -> 128 -> 128 -> 3)."""
import torch.nn as nn
import torch.nn.functional as F


class MLPDQN(nn.Module):
    def __init__(self, state_dim=6, action_dim=3, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, action_dim)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))
