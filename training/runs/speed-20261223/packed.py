"""Prototype: the pairs of one request read in one pass. Every pair starts with the same tokens (the instruction, and the message where
it is one message); they are read once and lent to all rows. No row is padded where the work is per token (projections, MLP): the
tokens of all rows lie in one line. Only the two mixers see a grid. The same arithmetic as Transformers' Qwen3_5TextModel."""
import torch
from torch.nn import functional as F

CHUNK = 64


def unit(x):
    x = x.float()
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def delta(q, k, v, g, beta, state, keep):
    """The gated delta rule over rows [B, H, T, D] in float32, from *state* [B, H, D, D]; the state after them when *keep*."""
    q, out, total = q * q.shape[-1] ** -0.5, [], q.shape[2]
    for at in range(0, total, CHUNK):
        qi, ki, vi, gi, bi = (x[:, :, at:at + CHUNK] for x in (q, k, v, g, beta))
        sums = gi.cumsum(-1)
        decay = (sums[..., :, None] - sums[..., None, :]).tril().exp().tril()
        kb, faded = ki * bi[..., None], sums.exp()[..., None]
        right = vi * bi[..., None] - (kb * faded) @ state
        new = torch.linalg.solve_triangular((kb @ ki.mT) * decay, right, upper=False, unitriangular=True)
        out.append((qi * faded) @ state + ((qi @ ki.mT) * decay) @ new)
        if keep or at + CHUNK < total:
            state = state * faded[:, :, -1:] + (ki * (sums[..., -1:] - sums).exp()[..., None]).mT @ new
    return torch.cat(out, 2), state


class Grid:
    """Where the tokens of the line lie: the opening in one row, each pair's own tokens in rows of their own."""

    def __init__(self, opening, rows, dev):
        self.open, self.count, self.width = len(opening), len(rows), max(map(len, rows))
        ids, at, col, row, last, start = list(opening), list(range(self.open)), [], [], [], []
        for n, r in enumerate(rows):
            start.append(len(ids)); ids += r; at += range(self.open, self.open + len(r)); col += range(len(r)); row += [n] * len(r); last.append(len(ids) - 1)
        self.ids, self.at, self.last = (torch.tensor(x, device=dev) for x in (ids, at, last))
        self.cell = torch.tensor(row, device=dev) * self.width + torch.tensor(col, device=dev)
        # the three tokens before each, for the convolution: a row's first ones come after the opening's last. 0 is no token.
        own = torch.arange(1, len(ids) + 1, device=dev)
        self.back = []
        first = torch.tensor([0] * self.open + [s for s, r in zip(start, rows) for _ in r], device=dev)
        for j in (3, 2, 1):
            i = own - j
            self.back.append(torch.where((self.at >= self.open) & (i <= first), self.open + i - first, i).clamp_min(0))
        self.mask = torch.ones(self.width, self.open + self.width, dtype=torch.bool, device=dev).tril(self.open)

    def lay(self, x):
        """[N, H, D] -> the opening [1, H, open, D] and the rows [count, H, width, D]."""
        rows = x.new_zeros(self.count * self.width, *x.shape[1:])
        rows[self.cell] = x[self.open:]
        return x[None, :self.open].transpose(1, 2), rows.view(self.count, self.width, *x.shape[1:]).transpose(1, 2)

    def line(self, opening, rows):
        rows = rows.transpose(1, 2).flatten(0, 1)
        return torch.cat([opening.transpose(1, 2)[0], rows[self.cell]])


def linear(m, x, grid):
    heads, size = m.num_k_heads, m.head_k_dim
    mixed = m.in_proj_qkv(x)
    seen, w = torch.cat([mixed.new_zeros(1, mixed.shape[1]), mixed]), m.conv1d.weight[:, 0]
    mixed = F.silu(sum((seen[i] * w[:, j] for j, i in enumerate(grid.back)), mixed * w[:, 3]))
    q, k, v = (t.view(-1, heads, size) for t in mixed.chunk(3, -1))
    beta = m.in_proj_b(x).sigmoid().float()
    g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias)
    parts = [grid.lay(t) for t in (unit(q), unit(k), v.float(), g[..., None], beta[..., None])]
    (q0, k0, v0, g0, b0), (q1, k1, v1, g1, b1) = zip(*parts)
    first, state = delta(q0, k0, v0, g0[..., 0], b0[..., 0], q0.new_zeros(1, heads, size, size), True)
    rows, _ = delta(q1, k1, v1, g1[..., 0], b1[..., 0], state.expand(grid.count, -1, -1, -1), False)
    out = grid.line(first, rows).to(x.dtype)
    return m.out_proj(m.norm(out.reshape(-1, size), m.in_proj_z(x).reshape(-1, size)).reshape(len(x), -1))


def turned(x, cos, sin):
    size = cos.shape[-1]
    a, rest = x[..., :size], x[..., size:]
    left, right = a.chunk(2, -1)
    return torch.cat([a * cos + torch.cat([-right, left], -1) * sin, rest], -1)


def attention(m, x, grid, cos, sin):
    size, groups = m.head_dim, m.num_key_value_groups
    q, gate = m.q_proj(x).view(len(x), -1, size * 2).chunk(2, -1)
    q, k = m.q_norm(q), m.k_norm(m.k_proj(x).view(len(x), -1, size))
    v = m.v_proj(x).view(len(x), -1, size)
    (q0, q1), (k0, k1), (v0, v1) = map(grid.lay, (turned(q, cos, sin), turned(k, cos, sin), v))
    k0, v0, k1, v1 = (t.repeat_interleave(groups, 1) for t in (k0, v0, k1, v1))
    first = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)
    k1, v1 = (torch.cat([a.expand(grid.count, -1, -1, -1), b], 2) for a, b in ((k0, k1), (v0, v1)))
    rows = F.scaled_dot_product_attention(q1, k1, v1, attn_mask=grid.mask)
    return m.o_proj(grid.line(first, rows).reshape(len(x), -1) * torch.sigmoid(gate.reshape(len(x), -1)))


def read(model, opening, rows):
    """The last logits of every opening + row, a list of token lists."""
    dev, body = next(model.lm_head.parameters()).device, model.model
    grid = Grid(opening, rows, dev)
    x = body.embed_tokens(grid.ids[None])[0]
    cos, sin = (t[0, :, None].to(x.dtype) for t in body.rotary_emb(x[None], grid.at.view(1, 1, -1).expand(3, 1, -1)))
    for layer in body.layers:
        h = layer.input_layernorm(x)
        x = x + (linear(layer.linear_attn, h, grid) if hasattr(layer, "linear_attn") else attention(layer.self_attn, h, grid, cos, sin))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(body.norm(x[grid.last])).float()


def shared(rows):
    """How many tokens every row starts with, leaving each at least one of its own."""
    a, b, short = min(rows), max(rows), min(map(len, rows))
    return next((i for i in range(short - 1) if a[i] != b[i]), short - 1)


def scores(model, tok, texts, yes, no, budget=4096):
    rows = tok(texts, add_special_tokens=False)["input_ids"]
    n = shared(rows)
    order, out, part = sorted(range(len(rows)), key=lambda i: len(rows[i])), [0.0] * len(rows), []
    with torch.inference_mode():
        for i in [*order, None]:
            if part and (i is None or n + (len(part) + 1) * (len(rows[i]) - n) > budget):
                z = read(model, rows[0][:n], [rows[j][n:] for j in part])
                for j, s in zip(part, (z[:, yes] - z[:, no]).tolist()):
                    out[j] = s
                part = []
            part += [] if i is None else [i]
    return out
