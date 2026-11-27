"""Conditional action distributions and recurrent policy."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .arena import OBS_SIZE

DIRECTION = (1, 3, 4, 5, 7)
DISTANCE = (5, 7)
HEADS = (8, len(DIRECTION) * 16, len(DISTANCE) * 2)
LOGITS = sum(HEADS)
DIR_INDEX = tuple(DIRECTION.index(c) if c in DIRECTION else -1 for c in range(8))
DIST_INDEX = tuple(DISTANCE.index(c) if c in DISTANCE else -1 for c in range(8))


class Policy(nn.Module):
    def __init__(self, width=256, layers=1, auxiliary=True, aim_bias=1.1):
        super().__init__()
        self.width = width
        self.layers = layers
        self.encoder = nn.Sequential(nn.Linear(OBS_SIZE, width), nn.LayerNorm(width), nn.GELU(),
                                     nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.gru = nn.GRU(width, width, layers)
        self.norm = nn.LayerNorm(width)
        self.actor = nn.Linear(width, LOGITS)
        self.value = nn.Linear(width, 1)
        self.aux = nn.Linear(width, 2) if auxiliary else None
        nn.init.normal_(self.actor.weight, std=.01)
        nn.init.zeros_(self.actor.bias)
        with torch.no_grad():
            offsets = torch.arange(16) * (math.tau / 16)
            self.actor.bias[8:8 + HEADS[1]].copy_(offsets.cos().repeat(len(DIRECTION)) * aim_bias)

    def initial(self, batch, device):
        return torch.zeros((self.layers, batch, self.width), device=device)

    def rehydrate(self, obs, lengths):
        encoded = self.encoder(obs)
        packed = nn.utils.rnn.pack_padded_sequence(encoded, lengths, enforce_sorted=False)
        _, h = self.gru(packed)
        return h.float()

    def forward(self, obs, h):
        encoded = self.encoder(obs)
        features, h = self.gru(encoded, h.to(encoded.dtype))
        features = self.norm(encoded + features)
        value = self.value(features).squeeze(-1).float()
        aux = None if self.aux is None else self.aux(features).float().tanh()
        return self.actor(features).float(), value, aux, h


def split(logits):
    cmd, direction, distance = logits.split(HEADS, dim=-1)
    return (cmd, direction.unflatten(-1, (len(DIRECTION), 16)),
            distance.unflatten(-1, (len(DISTANCE), 2)))


def logs(logits, legal):
    cmd, direction, distance = split(logits.float())
    return (F.log_softmax(cmd.masked_fill(~legal, -1e9), dim=-1),
            F.log_softmax(direction, dim=-1), F.log_softmax(distance, dim=-1))


def _selected(conditional, lookup, cmd, choice):
    index = lookup[cmd]
    row = conditional.gather(-2, index.clamp_min(0)[..., None, None].expand(
        *cmd.shape, 1, conditional.shape[-1])).squeeze(-2)
    if choice is None:
        return row, index >= 0
    result = row.gather(-1, choice[..., None]).squeeze(-1)
    return result * (index >= 0)


class Factorized:
    def __init__(self, device):
        self.dir_index = torch.tensor(DIR_INDEX, device=device)
        self.dist_index = torch.tensor(DIST_INDEX, device=device)

    def logp(self, distributions, actions):
        cmd, direction, distance = actions.long().unbind(-1)
        first, second, third = distributions
        return (first.gather(-1, cmd[..., None]).squeeze(-1)
                + _selected(second, self.dir_index, cmd, direction)
                + _selected(third, self.dist_index, cmd, distance))

    def sample(self, logits, legal, generator=None, temperature=1.):
        distributions = logs(logits / temperature if temperature else logits, legal)

        def pick(values):
            if temperature == 0:
                return values.argmax(dim=-1)
            noise = torch.empty_like(values).exponential_(generator=generator)
            return (values - noise.log()).argmax(dim=-1)

        cmd = pick(distributions[0])
        dirs, use_dir = _selected(distributions[1], self.dir_index, cmd, None)
        dists, use_dist = _selected(distributions[2], self.dist_index, cmd, None)
        return torch.stack((cmd, pick(dirs) * use_dir, pick(dists) * use_dist), dim=-1)


def divergence(current, old, legal):
    """Exact chain-rule KL and entropy, with independent magnet components."""
    cmd, direction, distance = current
    p = cmd.exp()
    weight_dir = p[..., list(DIRECTION)]
    weight_dist = p[..., list(DISTANCE)]

    def kl(a, b):
        return (a.exp() * (a - b)).sum(-1)

    def entropy(a):
        return -(a.exp() * a).sum(-1)

    ent = (entropy(cmd), (weight_dir * entropy(direction)).sum(-1),
           (weight_dist * entropy(distance)).sum(-1))
    anchor = kl(cmd, old[0]) + (weight_dir * kl(direction, old[1])).sum(-1) \
        + (weight_dist * kl(distance, old[2])).sum(-1)
    magnet = (
        legal.sum(-1).float().log() - ent[0],
        weight_dir.sum(-1) * math.log(16) - ent[1],
        weight_dist.sum(-1) * math.log(2) - ent[2],
    )
    return anchor, magnet, ent


def reset_hidden(hidden, done):
    return hidden.masked_fill(done[None, :, None], 0.)
