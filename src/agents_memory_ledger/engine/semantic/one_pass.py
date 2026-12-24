"""The pairs of one request, read by Instinct 2B in one pass.

Every pair starts with the same tokens: the instruction, and the message where all pairs share it, two thirds of the
text. Transformers reads them again for each pair, pads every pair to the longest, and takes a few pairs at a time,
unpacking the INT8 weights anew for each batch. Here the tokens of all pairs lie in one line: the shared opening once,
then each pair's own tokens, with no padding wherever the work is token by token. Only the two mixers look at rows, and
there every row starts from what the opening left behind.

It is the arithmetic of Transformers' Qwen3_5TextModel on its own modules, for the pinned checkpoint alone
(instinct.py); managed_server.py compares the two at load and keeps the old way when they differ. Measured in
training/runs/speed-20261223.
"""
import torch
from torch.nn import functional as F

TOKENS = 2048  # a pass; more pairs than that are read in several, each with the opening again. 4096: no faster on a 4060
WIDTH = 64  # tokens of a row that are solved together; rows that have ended leave the next step
_REACH = 3  # tokens before its own that the convolution of the linear mixer sees


class _Line:
    """Where each token lies. Slot 0 is no token; the opening's slots follow, then those of each row, longest first."""

    def __init__(self, opening, rows, device):
        start, slot, grid = len(opening), len(opening) + 1, []
        for row in rows:
            grid.append(list(range(slot, slot + len(row))))
            slot += len(row)
        width = len(rows[0])
        place = [0, *range(start), *(start + i for row in rows for i in range(len(row)))]
        self.ids = torch.tensor([0, *opening, *(t for row in rows for t in row)], device=device)
        self.place = torch.tensor(place, device=device)
        self.last = torch.tensor([row[-1] for row in grid], device=device)
        self.opening = torch.arange(1, start + 1, device=device)[None]
        self.rows = torch.tensor([row + [0] * (width - len(row)) for row in grid], device=device)
        self.steps = [self.rows[:sum(len(row) > at for row in rows), at:at + WIDTH] for at in range(0, width, WIDTH)]
        self.mask = torch.ones(width, start + width, dtype=torch.bool, device=device).tril(start)
        # the tokens before each one, farthest first: before a row's first token come the opening's last
        self.before = torch.zeros(_REACH, slot, dtype=torch.long, device=device)
        lead = F.pad(self.opening, (_REACH, 0))
        for cells, ahead in ((self.opening, lead), (self.rows, torch.cat([lead[:, -_REACH:].expand(len(rows), -1),
                                                                         self.rows], 1))):
            for n in range(_REACH):
                self.before[n][cells] = ahead[:, n:n + cells.shape[1]]
        self.before[:, 0] = 0


def _unit(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _delta(q, k, v, decay, beta, steps, state, out):
    """The gated delta rule along the rows of *steps*, in float32 from *state*: writes *out*, returns the last state."""
    for cells in steps:
        qi, ki, vi = (t[cells].transpose(1, 2).float() for t in (q, k, v))  # [rows, heads, width, size]
        qi, ki, state = _unit(qi) * qi.shape[-1] ** -0.5, _unit(ki), state[:len(cells)]
        total, bi = decay[cells].mT.cumsum(-1), beta[cells].mT[..., None]
        fade = total.exp()[..., None]
        within = (total[..., :, None] - total[..., None, :]).tril().exp().tril()
        # what each token writes, once what the earlier ones wrote is taken out of it
        new = torch.linalg.solve_triangular((ki * bi) @ ki.mT * within, vi * bi - (ki * bi * fade) @ state,
                                            upper=False, unitriangular=True)
        out[cells] = ((qi * fade) @ state + (qi @ ki.mT * within) @ new).transpose(1, 2).to(out.dtype)
        state = state * fade[:, :, -1:] + (ki * (total[..., -1:] - total).exp()[..., None]).mT @ new
    return state


def _linear(m, x, line):
    heads, size = m.num_k_heads, m.head_k_dim
    seen = m.in_proj_qkv(x)
    seen[0] = 0
    kernel = m.conv1d.weight[:, 0]
    mixed = seen * kernel[:, _REACH]
    for n in range(_REACH):
        mixed.addcmul_(seen[line.before[n]], kernel[:, n])
    del seen
    q, k, v = F.silu(mixed, inplace=True).view(len(x), 3, heads, size).unbind(1)
    beta = m.in_proj_b(x).sigmoid().float()
    decay = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias)
    out = torch.zeros_like(q)
    state = _delta(q, k, v, decay, beta, [line.opening], q.new_zeros(1, heads, size, size, dtype=torch.float32), out)
    _delta(q, k, v, decay, beta, line.steps, state.expand(len(line.rows), -1, -1, -1), out)
    out = m.norm(out.reshape(-1, size), m.in_proj_z(x).reshape(-1, size))
    return m.out_proj(out.reshape(len(x), -1))


def _turned(x, cos, sin):
    part, rest = x[..., :cos.shape[-1]], x[..., cos.shape[-1]:]
    left, right = part.chunk(2, -1)
    return torch.cat([part * cos + torch.cat([-right, left], -1) * sin, rest], -1)


def _attend(m, x, line, cos, sin):
    size, shares = m.head_dim, m.num_key_value_groups
    q, gate = m.q_proj(x).view(len(x), -1, 2 * size).chunk(2, -1)
    q = _turned(m.q_norm(q), cos, sin)
    k = _turned(m.k_norm(m.k_proj(x).view(len(x), -1, size)), cos, sin)
    v = m.v_proj(x).view(len(x), -1, size)
    out = torch.zeros_like(q)

    def rows(t, cells, times=1):
        return t[cells].transpose(1, 2).repeat_interleave(times, 1)

    first = [rows(t, line.opening, shares) for t in (k, v)]
    out[line.opening] = F.scaled_dot_product_attention(rows(q, line.opening), *first, is_causal=True).transpose(1, 2)
    both = [torch.cat([a.expand(len(line.rows), -1, -1, -1), rows(t, line.rows, shares)], 2)
            for a, t in zip(first, (k, v))]
    out[line.rows] = F.scaled_dot_product_attention(rows(q, line.rows), *both, attn_mask=line.mask).transpose(1, 2)
    return m.o_proj(out.flatten(1) * gate.reshape(len(x), -1).sigmoid())


def _read(model, opening, rows):
    """The logits after the last token of opening + row, for each of *rows*, the longest first."""
    body = model.model
    line = _Line(opening, rows, model.lm_head.weight.device)
    x = body.embed_tokens(line.ids[None])[0]
    cos, sin = (t[0, :, None].to(x.dtype) for t in body.rotary_emb(x[None], line.place.expand(3, 1, -1)))
    for layer in body.layers:
        h = layer.input_layernorm(x)
        x = x + (_linear(layer.linear_attn, h, line) if hasattr(layer, "linear_attn")
                 else _attend(layer.self_attn, h, line, cos, sin))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(body.norm(x[line.last])).float()


def logits(model, texts):
    """[pairs, vocabulary] for *texts*, lists of token ids that begin alike."""
    low, high, most = min(texts), max(texts), min(map(len, texts)) - 1  # each keeps a token of its own
    start = next((i for i in range(most) if low[i] != high[i]), most)
    order, passes, room = sorted(range(len(texts)), key=lambda i: -len(texts[i])), [], 0
    for i in order:
        own = len(texts[i]) - start
        if own > room:
            passes.append([])
            room = TOKENS - start
        passes[-1].append(i)
        room -= own
    with torch.inference_mode():
        read = torch.cat([_read(model, texts[0][:start], [texts[i][start:] for i in part]) for part in passes])
        out = torch.empty_like(read)
        out[torch.tensor(order, device=out.device)] = read
        return out
