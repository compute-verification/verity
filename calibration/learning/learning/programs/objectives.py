"""Alternative scalar objectives over the same decoder."""

import torch
from torch import nn


class Distill(nn.Module):
    def __init__(self, student, teacher):
        super().__init__()
        self.student = student
        self.teacher = teacher.requires_grad_(False)

    def forward(self, tokens):
        target = self.teacher.logits(tokens).softmax(-1)
        scores = self.student.logits(tokens).log_softmax(-1)
        return -(target * scores).sum(-1).mean()


class Rollout(nn.Module):
    """REINFORCE on sampled continuations, rewarded for matching target bytes."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, batch):
        prefix, target, gumbel = batch
        scores, rewards = [], []
        for noise, goal in zip(gumbel.unbind(1), target.unbind(1), strict=True):
            logits = self.policy.logits(prefix)[:, -1]
            action = (logits.detach() + noise).argmax(-1, keepdim=True)
            scores.append(logits.log_softmax(-1).gather(1, action))
            rewards.append((action[:, 0] == goal).float())
            prefix = torch.cat((prefix, action), dim=1)
        return -(sum(scores).flatten() * sum(rewards)).mean()
