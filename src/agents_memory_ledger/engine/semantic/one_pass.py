"""The pairs of one request, read by Instinct in one pass.

The pairs of one message start with the same tokens: the instruction and the message, two thirds of the text.
Transformers reads them again for each pair, pads every pair to the longest, and takes a few pairs at a time, unpacking
the INT8 weights anew for each batch. Here the tokens of all pairs lie in one line: each shared opening once, then each
pair's own tokens, with no padding wherever the work is token by token. Only the two mixers look at rows, and there
every row starts from what its opening left behind. A request may hold several groups, each with an opening of its own
(a message and its sentences): beside each other they cost little more than the longest alone, for a pass has a price
whatever it reads (unpacking the weights, starting the kernels). And what every opening starts with, the instruction,
is read once for all requests: each layer keeps what it left behind (keep). In the same way a question is read once for all
passes of a request and for the next one that asks the same, where the two are read together (the 4B's short look and what
it reads whole: chosen.py).

It is the arithmetic of Transformers' Qwen3_5TextModel on its own modules, for the pinned checkpoint alone
(instinct.py); managed_server.py compares the two at load and keeps the old way when they differ. Measured in
training/runs/speed-20261223 and push-latency-20261224.
"""
import contextlib

import torch
from torch.nn import functional as F

# a pass; more pairs than that are read in several, each with the opening again. Nearly every message beside its sentences
# fits (94 of 100 past 500 characters); 3072 and 4096 read a search's 60 pairs no faster and take 240 MB more of the card
TOKENS = 2048
QUESTION = 128  # tokens: a longer one is read once where its pairs are read together
_COPIED = 8192  # tokens of what lies before the rows, which each has a copy of: as many at a time behind a long question
WIDTH = 64  # tokens of a row that are solved together; rows that have ended leave the next step
_REACH = 3  # tokens before its own that the convolution of the linear mixer sees


class _Line:
    """Where each token lies. Slot 0 is no token; the openings' slots follow, then those of each row, both longest first.
    A row is (its tokens, the opening it goes on from); every opening goes on from the *kept* tokens read before."""

    def __init__(self, openings, rows, device, kept=0):
        rows, of = zip(*rows)
        slot, grids = 1, []
        for some in (openings, rows):
            grids.append([])
            for tokens in some:
                grids[-1].append(list(range(slot, slot + len(tokens))))
                slot += len(tokens)
        self.ids = torch.tensor([0, *(t for tokens in [*openings, *rows] for t in tokens)], device=device)
        self.place = torch.tensor([0, *(kept + i for tokens in openings for i in range(len(tokens))),
                                   *(kept + len(openings[g]) + i for row, g in zip(rows, of) for i in range(len(row)))],
                                  device=device)
        self.last = torch.tensor([row[-1] for row in grids[1]], device=device)
        self.of = torch.tensor(of, device=device)
        (self.openings, self.first), (self.rows, self.steps) = (self._grid(some, device) for some in grids)
        # a token of a row sees the whole of its opening and what comes before it in the row; all see what was kept
        start, width = self.openings.shape[1], self.rows.shape[1]
        earlier = torch.ones(max(start, width), max(start, width), dtype=torch.bool, device=device).tril()
        self.first_mask = F.pad(earlier[:start, :start], (kept, 0), value=True) if kept else None
        self.mask = F.pad(torch.cat([(self.openings[self.of] > 0)[:, None].expand(-1, width, -1),
                                     earlier[:width, :width].expand(len(rows), -1, -1)], 2), (kept, 0), value=True)[:, None]
        # the tokens before each one, farthest first: before a row's first token come its opening's last, and before an
        # opening's the last of the kept, which lie behind all slots
        self.before = torch.zeros(_REACH, slot, dtype=torch.long, device=device)
        last = [slot + n if kept else 0 for n in range(_REACH)]
        for cells, ends in ((self.openings, [last] * len(openings)), (self.rows, [(last + grids[0][g])[-_REACH:] for g in of])):
            ahead = torch.cat([torch.tensor(ends, device=device), cells], 1)
            for n in range(_REACH):
                self.before[n][cells] = ahead[:, n:n + cells.shape[1]]
        self.before[:, 0] = 0

    @staticmethod
    def _grid(slots, device):
        """The slots of some rows padded with 0, and the same cut into steps that hold the rows still going on."""
        width = len(slots[0])
        grid = torch.tensor([row + [0] * (width - len(row)) for row in slots], device=device)
        return grid, [grid[:sum(len(row) > at for row in slots), at:at + WIDTH] for at in range(0, width, WIDTH)]


def _delta(mixed, gates, steps, state, out, ends=True):
    """The gated delta rule along the rows of *steps*, in float32 from *state*: writes *out*, returns the state each row
    ends with, or with *ends* off does not work it out. *mixed*: every token's query, key and value; *gates*: the logarithm
    of its decay and its beta. Slot 0 writes nothing and fades nothing, so a row's state stays as it is after its last token.
    A step is a fixed number of kernels, each shorter than its launch: what can be done for all tokens at once is done before."""
    (_, _, heads, size), ended = mixed.shape, []
    state = state.reshape(-1, size, size)  # [rows x heads, size, size]
    for at, cells in enumerate(steps):
        rows, width = cells.shape
        ended.append(state[rows * heads:])
        state = state[:rows * heads]
        q, k, v = mixed[cells].permute(2, 0, 3, 1, 4).reshape(3, rows * heads, width, size)
        decay, beta = gates[cells].permute(2, 0, 3, 1).reshape(2, rows * heads, width, 1)
        total = decay.cumsum(1)
        fade, within, wrote = total.exp(), (total - total.mT).exp().tril_(), k * beta
        # what each token writes, once what the earlier ones wrote is taken out of it
        new = torch.linalg.solve_triangular(torch.bmm(wrote, k.mT).mul_(within),
                                            torch.baddbmm(v * beta, wrote * fade, state, alpha=-1),
                                            upper=False, unitriangular=True)
        read = torch.baddbmm(torch.bmm(q * fade, state), torch.bmm(q, k.mT).mul_(within), new)
        out[cells] = read.view(rows, heads, width, size).transpose(1, 2).to(out.dtype)
        on = heads * (rows if ends else len(steps[at + 1]) if at + 1 < len(steps) else 0)  # the rows whose state is used
        state = torch.baddbmm(state[:on] * fade[:on, -1:], (k[:on] * within[:on, -1:].mT).mT, new[:on])
    return torch.cat([state, *reversed(ended)]).view(-1, heads, size, size) if ends else None


def _linear(m, x, line, kept, left):
    heads, shared, size = m.num_v_heads, m.num_k_heads, m.head_k_dim
    seen = m.in_proj_qkv(x)
    seen[0] = 0
    kernel = m.conv1d.weight[:, 0]
    mixed = seen * kernel[:, _REACH]
    if kept:
        seen = torch.cat([seen, kept[1]])
    for n in range(_REACH):
        mixed.addcmul_(seen[line.before[n]], kernel[:, n])
    tail = None if left is None else seen[F.pad(line.openings[0], (_REACH, 0))[-_REACH:]]
    del seen
    mixed = F.silu(mixed, inplace=True).float()
    if shared == heads:
        mixed = mixed.view(len(x), 3, heads, size)
    else:  # the 4B: each query and key head serves several value heads in turn
        turned, value = mixed.split([2 * shared * size, heads * size], -1)
        mixed = torch.cat([turned.view(len(x), 2, shared, size).repeat_interleave(heads // shared, 2),
                           value.view(len(x), 1, heads, size)], 1)
    unit = mixed[:, :2]  # queries and keys
    unit.mul_(torch.rsqrt((unit * unit).sum(-1, keepdim=True) + 1e-6))
    mixed[:, 0].mul_(size ** -0.5)
    decay = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias)
    decay[0] = 0
    gates = torch.stack([decay, m.in_proj_b(x).sigmoid().float()], 1)
    out = x.new_zeros(len(x), heads, size)
    state = kept[0] if kept else mixed.new_zeros(1, heads, size, size)
    state = _delta(mixed, gates, line.first, state.expand(len(line.openings), -1, -1, -1), out)
    if left is not None:
        left.append((state, tail))
    _delta(mixed, gates, line.steps, state[line.of], out, ends=False)
    out = m.norm(out.reshape(-1, size), m.in_proj_z(x).reshape(-1, size))
    return m.out_proj(out.reshape(len(x), -1))


def _turned(x, cos, sin):
    part, rest = x[..., :cos.shape[-1]], x[..., cos.shape[-1]:]
    left, right = part.chunk(2, -1)
    return torch.cat([part * cos + torch.cat([-right, left], -1) * sin, rest], -1)


def _attend(m, x, line, cos, sin, kept, left):
    size, shares = m.head_dim, m.num_key_value_groups
    q, gate = m.q_proj(x).view(len(x), -1, 2 * size).chunk(2, -1)
    q = _turned(m.q_norm(q), cos, sin)
    k = _turned(m.k_norm(m.k_proj(x).view(len(x), -1, size)), cos, sin)
    v = m.v_proj(x).view(len(x), -1, size)
    out = torch.zeros_like(q)

    def rows(t, cells, times=1):
        return t[cells].transpose(1, 2).repeat_interleave(times, 1)

    first = [rows(t, line.openings, shares) for t in (k, v)]
    if kept:
        first = [torch.cat([a.expand(len(t), -1, -1, -1), t], 2) for a, t in zip(kept, first)]
    if left is not None:
        left.append(first)
    out[line.openings] = F.scaled_dot_product_attention(rows(q, line.openings), *first, attn_mask=line.first_mask,
                                                        is_causal=not kept).transpose(1, 2)
    # each row gets a copy of all before it: behind a long question (kept: _question) that is most of what a pass holds, so
    # a few rows at a time
    most = max(1, _COPIED // first[0].shape[2]) if kept and kept[0].shape[2] > 2 * QUESTION else len(line.rows)
    for i in range(0, len(line.rows), most):
        cells, of = line.rows[i:i + most], line.of[i:i + most]
        both = [torch.cat([a[of], rows(t, cells, shares)], 2) for a, t in zip(first, (k, v))]
        out[cells] = F.scaled_dot_product_attention(rows(q, cells), *both, attn_mask=line.mask[i:i + most]).transpose(1, 2)
    return m.o_proj(out.flatten(1) * gate.reshape(len(x), -1).sigmoid())


def _read(model, openings, rows, kept=None, left=None):
    """The logits after the last token of each of *rows*, (tokens, the opening they go on from); both the longest first.
    *kept*: (how many tokens every opening goes on from, what they left behind in each layer); *left*: a list that takes
    what the first opening leaves."""
    body = model.model
    count, behind = kept or (0, [None] * len(body.layers))
    line = _Line(openings, rows, model.lm_head.weight.device, count)
    x = body.embed_tokens(line.ids[None])[0]
    cos, sin = (t[0, :, None].to(x.dtype) for t in body.rotary_emb(x[None], line.place.expand(3, 1, -1)))
    for layer, past in zip(body.layers, behind):
        h = layer.input_layernorm(x)
        x = x + (_linear(layer.linear_attn, h, line, past, left) if hasattr(layer, "linear_attn")
                 else _attend(layer.self_attn, h, line, cos, sin, past, left))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        x[0] = 0  # what the padded places left there is no token's
    return model.lm_head(body.norm(x[line.last])).float()


def keep(model, tokens):
    """Read *tokens* once for all requests to come: what every pair starts with, whatever its message (the instruction).
    Texts that start otherwise are read whole."""
    model.recall_opening, model.recall_left = list(tokens), {}


def _kept(model):
    """(how many tokens are kept, what they left behind in each layer), as the adapter is now: on, or off for a search. That of
    the 4B is never off (instinct.py)."""
    tokens, off = model.recall_opening, any(not p.enabled for p in getattr(model, "recall_projections", ()))
    if off not in model.recall_left:
        left = []
        _read(model, [tokens], [(tokens[-1:], 0)], None, left)
        model.recall_left[off] = left
    return len(tokens), model.recall_left[off]


@contextlib.contextmanager
def together(model):
    """Within it the requests have one question: one of more than QUESTION tokens is read once for all their passes, and what it
    left behind is held until the end."""
    model.recall_question = []
    try:
        yield
    finally:
        del model.recall_question


def _question(model, texts, start, known):
    """_kept for the pairs *texts*, which begin alike for *start* tokens, *known* of them kept already: with all of the question
    but the last token, which every pass starts with. None where it is not to be read apart."""
    held = getattr(model, "recall_question", None)
    if held and start > held[0] and texts[0][:held[0]] == held[2]:
        return held[:2]
    if held is None or start - known <= QUESTION or start - known + sum(len(text) - start for text in texts) <= TOKENS:
        return None
    left, before = [], [_kept(model)] if known else [None]
    _read(model, [texts[0][known:start - 1]], [(texts[0][start - 1:start], 0)], *before, left)
    held[:] = start - 1, left, texts[0][:start - 1]
    return held[:2]


def logits(model, groups):
    """[pairs, vocabulary], the pairs in the order given. *groups*: lists of texts, each a list of token ids, that begin
    alike; or one such list."""
    if type(groups[0][0]) is int:
        groups = [groups]
    passes, room, at, starts = [], 0, 0, []
    for texts in groups:
        low, high, most = min(texts), max(texts), min(map(len, texts)) - 1  # each keeps a token of its own
        starts.append(next((i for i in range(most) if low[i] != high[i]), most))
    head = getattr(model, "recall_opening", [])
    known = len(head) if all(start > len(head) and texts[0][:len(head)] == head for texts, start in zip(groups, starts)) else 0
    with torch.inference_mode():
        question = _question(model, groups[0], starts[0], known) if len(groups) == 1 else None
    known = question[0] if question else known
    for texts, start in zip(groups, starts):
        opening = None  # its place among the pass's
        for i in sorted(range(len(texts)), key=lambda i: -len(texts[i])):
            own = len(texts[i]) - start
            if not passes or own + (0 if opening is not None else start - known) > room:
                passes.append(([], []))
                room, opening = TOKENS // (2 if question else 1), None
            if opening is None:
                opening = len(passes[-1][0])
                passes[-1][0].append(texts[i][known:start])
                room -= start - known
            passes[-1][1].append((texts[i][start:], opening, at + i))
            room -= own
        at += len(texts)
    with torch.inference_mode():
        read, order, kept = [], [], [question] if question else [_kept(model)] if known else []
        for openings, rows in passes:
            turn = sorted(range(len(openings)), key=lambda g: -len(openings[g]))
            rows.sort(key=lambda row: -len(row[0]))
            read.append(_read(model, [openings[g] for g in turn], [(row, turn.index(g)) for row, g, _ in rows], *kept))
            order += [i for _, _, i in rows]
        read = torch.cat(read)
        out = torch.empty_like(read)
        out[torch.tensor(order, device=out.device)] = read
        return out
