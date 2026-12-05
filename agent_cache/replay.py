"""Replay returning agent turns against exclusive GPU and pinned-host LRU tiers."""
import argparse
from collections import OrderedDict
import hashlib
import json
import random
import struct
import time
from pathlib import Path

BLOCK = 256
WIDTH = 128
LAYERS = 2
# K and V, two layers, FP16, 256 tokens.
BLOCK_BYTES = BLOCK * WIDTH * LAYERS * 2 * 2
CAPS = [(0, 0), (8, 0), (8, 16), (8, 64), (32, 16), (128, 128)]


def trace(sessions):
    rng = random.Random(73)
    events = []
    for sid in range(sessions):
        blocks = []
        keys = []
        digest = bytes(32)
        tick = sid * 5
        for turn in range(5):
            prior = len(keys)
            for _ in range((2, 4, 8)[sid % 3] if turn == 0 else 1):
                ids = rng.choices(range(512), k=BLOCK)
                digest = hashlib.sha256(digest + struct.pack("<256H", *ids)).digest()
                blocks.append(ids)
                keys.append(digest.hex())
            events.append((tick, sid, turn, blocks.copy(), keys.copy(), prior))
            tick += rng.choice((10, 40, 160, 640))
    return sorted(events, key=lambda event: event[:3])


def replay(events, caps, device, infer, reference):
    import torch
    fast, slow = OrderedDict(), OrderedDict()
    rows = []
    for tick, sid, turn, blocks, keys, prior in events:
        begin = time.perf_counter_ns()
        prefix = []
        gpu_hits = host_hits = 0
        for key in keys[:prior]:
            if key in fast:
                prefix.append(fast[key])
                gpu_hits += 1
            elif key in slow:
                prefix.append(slow[key].to(device, non_blocking=True))
                host_hits += 1
            else:
                break
        reused = len(prefix)
        for ids in blocks[reused:]:
            kv, logits = infer(ids, prefix)
            prefix.append(kv)
        token = int(logits.argmax().item())
        elapsed = time.perf_counter_ns() - begin
        event_key = (sid, turn)
        if event_key in reference and token != reference[event_key]:
            raise ValueError(f"Token mismatch at {event_key}")
        reference[event_key] = token
        if turn:
            rows.append(dict(session=sid, turn=turn, tick_ms=tick, prior_blocks=prior,
                             gpu_blocks=gpu_hits, host_blocks=host_hits,
                             recomputed_blocks=prior-reused, ttft_ns=elapsed, token=token))
        # Commit after token delivery. Insert suffix first to favor reusable leading blocks.
        for key, value in reversed(list(zip(keys, prefix))):
            fast.pop(key, None)
            slow.pop(key, None)
            fast[key] = value
        while len(fast) > caps[0]:
            key, value = fast.popitem(last=False)
            if caps[1]:
                buf = torch.empty_like(value, device="cpu", pin_memory=device == "cuda")
                buf.copy_(value)
                slow[key] = buf
        while len(slow) > caps[1]:
            slow.popitem(last=False)
        del prefix, kv, value
    return rows


def main(path, device):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.manual_seed(37)
    def weight(*shape):
        return torch.randn(*shape, device=device) / WIDTH**0.5
    embedding = weight(512, WIDTH)
    layers = [(weight(WIDTH, 3*WIDTH), weight(WIDTH, WIDTH)) for _ in range(LAYERS)]
    vocab = weight(WIDTH, 512)
    def infer(ids, prefix):
        x = embedding[torch.tensor(ids, device=device)]
        layer_kv = []
        for layer, (proj, out) in enumerate(layers):
            q, k, v = (F.layer_norm(x, (WIDTH,)) @ proj).half().chunk(3, dim=-1)
            new = torch.stack((k, v))
            layer_kv.append(new)
            k, v = torch.cat([block[layer] for block in prefix] + [new], dim=1)
            pos = torch.arange(BLOCK, device=device) + len(prefix)*BLOCK
            mask = pos[:, None] >= torch.arange(len(k), device=device)[None, :]
            attn = F.scaled_dot_product_attention(q[None,None], k[None,None], v[None,None], attn_mask=mask)
            x = x + attn.reshape(BLOCK, WIDTH).float() @ out
        return torch.stack(layer_kv), x[-1] @ vocab
    result = dict(device=device, hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                  torch=str(torch.__version__), block_bytes=BLOCK_BYTES, runs=[])
    for sessions in (4, 12):
        events = trace(sessions)
        reference = {}
        # Warm all shapes and establish the full-recomputation greedy reference.
        replay(events, (0, 0), device, infer, reference)
        for cap in CAPS:
            rows = replay(events, cap, device, infer, reference)
            result["runs"].append(dict(sessions=sessions, gpu_capacity_blocks=cap[0],
                                       host_capacity_blocks=cap[1], rows=rows))
    path.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()
    main(args.path, args.device)
