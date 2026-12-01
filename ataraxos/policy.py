"""Entity attention, recurrent belief and conditional action distributions."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence
from torch.utils.checkpoint import checkpoint

from .arena import CHAMPIONS, Cmd, FIELDS, NUM_CMDS, NUM_DIRS, NUM_DISTS, NUM_ENTITY_KINDS, OBS_NAMES

FIGHTER_CARDINALITIES = (len(CHAMPIONS), 4, NUM_CMDS, 3, 2, 4, 5, 2)
ENTITY_CARDINALITIES = (4, NUM_ENTITY_KINDS, 2)


def tensor_obs(obs, device):
    return {key: torch.as_tensor(value, device=device) for key, value in obs.items()}


class FiLM(nn.Module):
    def __init__(self, condition_dim, width):
        super().__init__()
        self.affine = nn.Linear(condition_dim, 2 * width)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x, condition):
        scale, shift = self.affine(condition).chunk(2, dim=-1)
        return x * (1 + scale) + shift


class EntityBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = width // 4
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(approximate="tanh"), nn.Linear(2 * width, width))

    def forward(self, tokens, mask):
        batch, length, width = tokens.shape
        q, k, v = self.qkv(self.norm(tokens)).reshape(batch, length, 3, 4, self.head_dim).permute(2, 0, 3, 1, 4)
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        tokens = tokens + self.output(attention.transpose(1, 2).reshape(batch, length, width))
        return tokens + self.ff(tokens)


class ObservationEncoder(nn.Module):
    def __init__(self, width, entity_dim, privileged=False):
        super().__init__()
        if entity_dim < 4 or entity_dim % 4:
            raise ValueError("entity_dim must be a positive multiple of four")
        self.privileged = privileged
        self.condition_dim = 32
        self.fighter_embeddings = nn.ModuleList(
            nn.Embedding(n, 16 if i == 0 else 4) for i, n in enumerate(FIGHTER_CARDINALITIES))
        self.side = nn.Embedding(2, 4)
        self.last_cmd = nn.Embedding(NUM_CMDS, 8)
        self.entity_embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(ENTITY_CARDINALITIES, (4, 12, 4)))
        f_dim = 16 + 4 * len(FIGHTER_CARDINALITIES)
        g_dim = len(OBS_NAMES["global_feat"]) + (len(OBS_NAMES["privileged_feat"]) if privileged else 0)
        self.global_token = nn.Linear(g_dim + 8, entity_dim)
        self.fighter_token = nn.Linear(len(OBS_NAMES["fighter_feat"]) + f_dim, entity_dim)
        self.entity_token = nn.Linear(len(OBS_NAMES["entity_feat"]) + 20, entity_dim)
        self.blocks = nn.ModuleList(EntityBlock(entity_dim) for _ in range(2))
        self.pool = nn.Sequential(nn.Linear(4 * entity_dim, width), nn.LayerNorm(width), nn.GELU(approximate="tanh"))
        self.film = FiLM(self.condition_dim, width)

    def forward(self, obs):
        leading = obs["global_feat"].shape[:-1]
        g = obs["global_feat"]
        if self.privileged:
            g = torch.cat((g, obs["privileged_feat"]), dim=-1)
        # Index embedding tables with integer IDs, including under autocast.
        last = self.last_cmd(obs["global_cats"][..., FIELDS["global_cats"]["last_cmd"]].long())
        g = self.global_token(torch.cat((g, last), dim=-1)).flatten(0, len(leading)-1)

        fighter = obs["fighter_cats"].long()
        f_emb = [embedding(fighter[..., i]) for i, embedding in enumerate(self.fighter_embeddings)]
        condition = f_emb[0].flatten(-2)
        side = self.side.weight.expand(*leading, -1, -1)
        f = self.fighter_token(torch.cat((obs["fighter_feat"], *f_emb, side), dim=-1)).flatten(0, len(leading)-1)

        entity = obs["entity_cats"].long()
        e_emb = [embedding(entity[..., i]) for i, embedding in enumerate(self.entity_embeddings)]
        e = self.entity_token(torch.cat((obs["entity_feat"], *e_emb), dim=-1)).flatten(0, len(leading)-1)
        entity_mask = obs["entity_mask"].flatten(0, len(leading)-1)
        tokens = torch.cat((g[:, None], f, e), dim=1)
        mask = torch.cat((entity_mask.new_ones((len(g), 3)), entity_mask), dim=-1)
        for block in self.blocks:
            if torch.is_grad_enabled() and tokens.shape[0] * tokens.shape[1] > 131072:
                tokens = checkpoint(block, tokens, mask, use_reentrant=False, preserve_rng_state=False)
            else:
                tokens = block(tokens, mask)
        entities = tokens[:, 3:].masked_fill(~entity_mask[..., None], 0)
        pooled = entities.sum(1) / entity_mask.sum(1, keepdim=True).clamp_min(1).to(tokens.dtype)
        joined = torch.cat((tokens[:, :3].flatten(1), pooled), dim=-1).unflatten(0, leading)
        return self.film(self.pool(joined), condition), condition


class ResidualLSTM(nn.Module):
    def __init__(self, width, layers, condition_dim):
        super().__init__()
        if layers not in (1, 2, 3):
            raise ValueError("LSTM requires one to three layers")
        self.width = width
        self.layers = nn.ModuleList(nn.LSTM(width, width) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.film = FiLM(condition_dim, width)
        for layer in self.layers:
            with torch.no_grad():
                layer.bias_ih_l0[width:2*width].fill_(1.)
                layer.bias_hh_l0[width:2*width].zero_()

    def initial(self, batch, device):
        return torch.zeros((2, len(self.layers), batch, self.width), device=device)

    def forward(self, x, condition, hidden):
        states = []
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            y, state = layer(x, (hidden[0, i:i+1].to(x.dtype).contiguous(),
                                 hidden[1, i:i+1].to(x.dtype).contiguous()))
            x = norm(x + y)
            states.append(torch.cat(state, dim=0))
        return self.film(x, condition), torch.stack(states, dim=1).float()

    def rehydrate(self, packed):
        states = []
        for layer, norm in zip(self.layers, self.norms):
            y, state = layer(packed)
            states.append(torch.cat(state, dim=0))
            packed = PackedSequence(norm(packed.data + y.data), *packed[1:])
        return torch.stack(states, dim=1).float()


def _rehydrate(encoder, recurrent, obs, lengths):
    # Build the row-major packed order from CPU lengths. Padding may contain
    # stale category IDs, so only live episode rows reach the embedding tables.
    lengths, order = lengths.sort(descending=True)
    live = torch.arange(int(lengths[0]))[:, None] < lengths[None, :]
    times, seats = live.nonzero(as_tuple=True)
    device = obs["global_feat"].device
    times, seats = times.to(device), order[seats].to(device)
    encoded = torch.cat([encoder({k: v[t, s] for k, v in obs.items()})[0]
                         for t, s in zip(times.split(4096), seats.split(4096))])
    packed = PackedSequence(encoded, live.sum(1), order.to(device), order.argsort().to(device))
    return recurrent.rehydrate(packed)


class ActionLogits(NamedTuple):
    cmd: torch.Tensor
    direction: torch.Tensor
    distance: torch.Tensor

    def at(self, index):
        return ActionLogits(*(v[index] for v in self))


class Auxiliary(NamedTuple):
    hp: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor
    cast: torch.Tensor


class ActionHead(nn.Module):
    def __init__(self, width, aim_bias):
        super().__init__()
        dim = max(32, width // 2)
        self.command = nn.Linear(width, NUM_CMDS)
        self.direction = nn.Linear(width, NUM_CMDS * NUM_DIRS)
        self.dist_base = nn.Linear(width, dim)
        self.cmd_emb = nn.Embedding(NUM_CMDS, dim)
        self.dir_emb = nn.Embedding(NUM_DIRS, dim)
        self.dir_geometry = nn.Linear(2, dim, bias=False)
        self.dist_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, NUM_DISTS))
        offsets = torch.arange(NUM_DIRS) * (math.tau / NUM_DIRS)
        self.register_buffer("geometry", torch.stack((offsets.cos(), offsets.sin()), dim=-1))
        for layer in (self.command, self.direction, self.dist_mlp[-1]):
            nn.init.normal_(layer.weight, std=.01)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            bias = self.direction.bias.unflatten(0, (NUM_CMDS, NUM_DIRS))
            bias[Cmd.Q:].copy_(self.geometry[:, 0] * aim_bias)

    def first_two(self, trunk):
        direction = self.direction(trunk).unflatten(-1, (NUM_CMDS, NUM_DIRS))
        return self.command(trunk).float(), direction.float(), self.dist_base(trunk)

    def distance(self, base, cmd, direction):
        conditioned = (base + self.cmd_emb(cmd).to(base.dtype) + self.dir_emb(direction).to(base.dtype)
                       + self.dir_geometry(self.geometry[direction]).to(base.dtype))
        return self.dist_mlp(conditioned).float()


class Policy(nn.Module):
    def __init__(self, width=256, layers=2, auxiliary=True, aim_bias=1.1, entity_dim=128):
        super().__init__()
        self.encoder = ObservationEncoder(width, entity_dim)
        self.recurrent = ResidualLSTM(width, layers, self.encoder.condition_dim)
        self.action_film = FiLM(self.encoder.condition_dim, width)
        self.actor = ActionHead(width, aim_bias)
        self.value = nn.Linear(width, 1)
        self.aux = nn.Linear(width, 4 + NUM_CMDS + 2) if auxiliary else None

    def initial(self, batch, device):
        return self.recurrent.initial(batch, device)

    def rehydrate(self, obs, lengths):
        return _rehydrate(self.encoder, self.recurrent, obs, lengths)

    def forward(self, obs, h, *, auxiliary=True):
        encoded, condition = self.encoder(obs)
        features, h = self.recurrent(encoded, condition, h)
        value = self.value(features).squeeze(-1).float()
        aux = None
        if auxiliary and self.aux is not None:
            hp, pos, vel, cast = self.aux(features).float().split((2, 2, 2, NUM_CMDS), dim=-1)
            aux = Auxiliary(hp.tanh(), pos, vel, cast)
        return self.action_film(features, condition), value, aux, h

    def action_logits(self, trunk, action):
        cmd, direction, base = self.actor.first_two(trunk)
        return ActionLogits(cmd, direction, self.actor.distance(base, action[..., 0].long(), action[..., 1].long()))

    def sample(self, trunk, obs, generator=None, temperature=1.):
        cmd, direction, base = self.actor.first_two(trunk)

        def pick(logits):
            if temperature == 0:
                return logits.argmax(dim=-1)
            noise = torch.empty_like(logits).exponential_(generator=generator)
            return (logits / temperature - noise.log()).argmax(dim=-1)

        c = pick(cmd.masked_fill(~obs["legal_cmd"], -torch.inf))
        d = pick(command_row(direction, c)) * chosen(obs["uses_dir"], c)
        distance = self.actor.distance(base, c, d)
        s = pick(distance) * chosen(obs["uses_dist"], c)
        return torch.stack((c, d, s), dim=-1), ActionLogits(cmd, direction, distance)

    def act(self, obs, hidden, generator=None, temperature=1.):
        trunk, value, _, hidden = self(obs, hidden, auxiliary=False)
        action, logits = self.sample(trunk, obs, generator, temperature)
        return action, logits, value, hidden


class PrivilegedCritic(nn.Module):
    def __init__(self, width=256, layers=2, entity_dim=128):
        super().__init__()
        self.encoder = ObservationEncoder(width, entity_dim, privileged=True)
        self.recurrent = ResidualLSTM(width, layers, self.encoder.condition_dim)
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU(approximate="tanh"), nn.Linear(width, 1))

    def initial(self, batch, device):
        return self.recurrent.initial(batch, device)

    def rehydrate(self, privileged, lengths):
        return _rehydrate(self.encoder, self.recurrent, privileged, lengths)

    def forward(self, privileged, hidden):
        encoded, condition = self.encoder(privileged)
        features, hidden = self.recurrent(encoded, condition, hidden)
        return self.value(features).squeeze(-1).float(), hidden


def chosen(values, index):
    return values.gather(-1, index[..., None]).squeeze(-1)


def command_row(values, cmd):
    indices = cmd[..., None, None].expand(*cmd.shape, 1, values.shape[-1])
    return values.gather(-2, indices).squeeze(-2)


def logs(logits, legal):
    return ActionLogits(F.log_softmax(logits.cmd.float().masked_fill(~legal, -1e9), dim=-1),
                        F.log_softmax(logits.direction.float(), dim=-1),
                        F.log_softmax(logits.distance.float(), dim=-1))


def mix_magnets(references, legal, *, reverse):
    """Mix normalized references with distance evaluated at the sampled pair."""
    if len(references) == 1:
        return references[0]
    cmd, direction, distance = (torch.stack(heads) for heads in zip(*references))
    if reverse:
        return logs(ActionLogits(cmd.mean(0), direction.mean(0), distance.mean(0)), legal)

    log_count = math.log(len(references))
    cmd_total = torch.logsumexp(cmd, dim=0)
    # Condition the command/direction joint mixture on its command marginal.
    has_mass = legal & cmd_total.isfinite()
    posterior = cmd - cmd_total.masked_fill(~has_mass, 0.)
    posterior = posterior.masked_fill(~has_mass, -log_count)
    return logs(ActionLogits(cmd_total - log_count,
                             torch.logsumexp(posterior[..., None] + direction, dim=0),
                             torch.logsumexp(distance, dim=0) - log_count), legal)


def entropy(log_probs):
    return -(log_probs.exp() * log_probs).sum(-1)


def logp_heads(distributions, action, obs):
    cmd, direction, distance = action.long().unbind(-1)
    active = torch.stack((torch.ones_like(cmd, dtype=torch.bool),
                          chosen(obs["uses_dir"], cmd), chosen(obs["uses_dist"], cmd)), dim=-1)
    terms = torch.stack((chosen(distributions.cmd, cmd),
                         chosen(command_row(distributions.direction, cmd), direction),
                         chosen(distributions.distance, distance)), dim=-1)
    return terms * active, active


def logp(distributions, action, obs):
    return logp_heads(distributions, action, obs)[0].sum(-1)


def chain_kl(source, target, uses_dir, sampled_distance):
    def kl(a, b):
        log_ratio = (a - b).masked_fill(a.isneginf(), 0.)
        # Roundoff can make the categorical KL slightly negative near equality.
        return (a.exp() * log_ratio).sum(-1).clamp_min(0.)

    return (kl(source.cmd, target.cmd),
            (source.cmd.exp() * uses_dir * kl(source.direction, target.direction)).sum(-1),
            sampled_distance * kl(source.distance, target.distance))


def uniform_divergence(cmd, obs, entropy, sampled_distance):
    return (obs["legal_cmd"].sum(-1).float().log() - entropy[0],
            (cmd.exp() * obs["uses_dir"]).sum(-1) * math.log(NUM_DIRS) - entropy[1],
            sampled_distance * math.log(NUM_DISTS) - entropy[2])


def divergence(current, old, obs, action, magnet=None, magnet_mode="uniform"):
    """Integrate command and direction exactly, then distance at the rollout's sampled pair."""
    uses_dir = obs["uses_dir"]
    sampled_distance = chosen(obs["uses_dist"], action[..., 0].long())

    ent = (entropy(current.cmd), (current.cmd.exp() * uses_dir * entropy(current.direction)).sum(-1),
           sampled_distance * entropy(current.distance))
    anchor = sum(chain_kl(current, old, uses_dir, sampled_distance))
    if magnet_mode == "uniform":
        regularizer = uniform_divergence(current.cmd, obs, ent, sampled_distance)
    elif magnet is None:
        regularizer = tuple(torch.zeros_like(e) for e in ent)
    elif magnet_mode in ("emagnet_fwd", "window_fwd"):
        regularizer = chain_kl(magnet, current, uses_dir, sampled_distance)
    elif magnet_mode in ("emagnet_rev", "window_rev", "mix_rev"):
        regularizer = chain_kl(current, magnet, uses_dir, sampled_distance)
    else:
        raise ValueError(f"Unknown magnet mode {magnet_mode!r}")
    return anchor, regularizer, ent


def reset_hidden(hidden, done):
    return hidden.masked_fill(done[None, None, :, None], 0.)
