"""Paired shared/private prefix traces using the original agent-cache replay engine."""
import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

from replay import BLOCK, WIDTH, LAYERS, replay

LENGTHS = (512, 1024, 2048, 4096)
CAP = (8, 16)
SESSIONS = 12


def events_for(length, shared):
    events = []
    for sid in range(SESSIONS):
        prefix = random.Random(7000 if shared else 7000 + sid)
        suffix = random.Random(8000 + sid)
        clock = random.Random(9000 + sid)
        blocks = [prefix.choices(range(512), k=BLOCK) for _ in range(length // BLOCK)]
        keys = []
        digest = bytes(32)
        tick = sid * 5
        for turn in range(1, 6):
            prior = len(blocks)
            blocks.append(suffix.choices(range(512), k=BLOCK))
            for ids in blocks[len(keys):]:
                digest = hashlib.sha256(digest + struct.pack("<256H", *ids)).digest()
                keys.append(digest.hex())
            events.append((tick, sid, turn, blocks.copy(), keys.copy(), prior))
            tick += clock.choice((10, 40, 160, 640))
    return sorted(events, key=lambda e: e[:3])


def make_decoder(device):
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
    return infer


def run(path, device):
    import torch
    infer = make_decoder(device)
    runs = []
    for index, length in enumerate(LENGTHS):
        for shared in ((False, True) if index % 2 == 0 else (True, False)):
            events = events_for(length, shared)
            reference = {}
            replay(events, (0, 0), device, infer, reference)
            rows = replay(events, CAP, device, infer, reference)
            for row in rows:
                row["reference_token"] = reference[row["session"], row["turn"]]
            runs.append(dict(length=length, shared=shared, rows=rows))
    path.write_text(json.dumps(dict(device=torch.cuda.get_device_name() if device=="cuda" else device,
                                    torch=str(torch.__version__), capacity=CAP, runs=runs))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    args = parser.parse_args()
    run(args.output, args.device)
