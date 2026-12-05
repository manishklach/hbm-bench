"""32K FP16 KV swap and resumed-token benchmark. Requires PyTorch 2.8+ with CUDA."""
import json
import random
import statistics
import sys
import time
from pathlib import Path

MODES = ("resident", "on_demand", "prefetch")
SHAPE = (32, 2, 1, 8, 32768, 128)
WAIT = 0.250


def schedule():
    orders = []
    from itertools import permutations
    for order in permutations(MODES):
        orders.append(order)
    random.Random(17).shuffle(orders)
    return orders


def verify(data):
    import math
    rows = data["rows"]
    assert data["shape"] == list(SHAPE) and data["dtype"] == "float16"
    assert len(rows) == 18 and data["bytes"] == math.prod(SHAPE) * 2
    assert data["wait_seconds"] == WAIT
    for index, row in enumerate(rows):
        assert row["mode"] == schedule()[index // 3][index % 3]
        assert row["token"] == data["expected_token"] and row["exact_cache_match"]
        assert row["ready_ns"] >= row["wait_start_ns"] + int(WAIT * 1e9)
        assert row["token_ns"] > row["ready_ns"]
        if row["mode"] == "resident":
            assert row["restore_ms"] is None and row["restore_start_ns"] is None
        else:
            assert math.isfinite(row["restore_ms"]) and row["restore_ms"] > 0
            if row["mode"] == "prefetch":
                assert row["wait_start_ns"] <= row["restore_start_ns"] < row["ready_ns"]
            else:
                assert row["ready_ns"] <= row["restore_start_ns"] < row["token_ns"]
    for mode in MODES:
        samples = [r for r in rows if r["mode"] == mode]
        ttft = [ (r["token_ns"] - r["ready_ns"]) / 1e6 for r in samples]
        rates = [data["bytes"] / (r["restore_ms"] * 1e6) for r in samples if r["restore_ms"]]
        print(mode, "median TTFT ms", round(statistics.median(ttft), 3),
              "median restore GB/s", round(statistics.median(rates), 3) if rates else None)


def run(path):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.manual_seed(17)
    device = "cuda"
    dtype = torch.float16
    width = 1024
    def weight(out, inp):
        return torch.randn(out, inp, device=device, dtype=dtype) / inp**0.5

    embed = weight(4096, width)
    layers = [(weight(3 * width, width), weight(width, width),
               weight(2 * width, width), weight(width, 2 * width)) for _ in range(32)]
    cache = torch.empty(SHAPE, device=device, dtype=dtype)
    host = torch.empty(SHAPE, pin_memory=True, dtype=dtype)
    # The fixed final prompt token predicts the first response using the stored prefix.
    def forward(ids, prefill):
        x = embed[ids]
        for layer, (qkv, proj, up, down) in enumerate(layers):
            q, k, v = [t.reshape(1, -1, 8, 128).transpose(1, 2).contiguous()
                       for t in F.linear(F.layer_norm(x, (width,)), qkv).chunk(3, -1)]
            if prefill:
                cache[layer, 0].copy_(k)
                cache[layer, 1].copy_(v)
            else:
                k = torch.cat((cache[layer, 0], k), dim=2)
                v = torch.cat((cache[layer, 1], v), dim=2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=prefill)
            x = x + F.linear(a.transpose(1, 2).reshape(-1, width), proj)
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, (width,)), up)), down)
        return int(F.linear(x[-1], embed).argmax().item())

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        forward(torch.randint(4096, (32768,), device=device), True)
        turn = torch.tensor([123], device=device)
        expected = forward(turn, False)
        host.copy_(cache)
        reference = cache.clone()
        stream = torch.cuda.Stream()
        rows = []
        for order in schedule():
            for mode in order:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                if mode != "resident":
                    cache.zero_()
                torch.cuda.synchronize()
                def restore():
                    with torch.cuda.stream(stream):
                        start.record()
                        cache.copy_(host, non_blocking=True)
                        end.record()
                wait_start = time.perf_counter_ns()
                submitted = None
                if mode == "prefetch":
                    submitted = time.perf_counter_ns()
                    restore()
                deadline = wait_start + int(WAIT * 1e9)
                while time.perf_counter_ns() < deadline:
                    time.sleep(max(0, (deadline - time.perf_counter_ns()) / 1e9))
                ready = time.perf_counter_ns()
                if mode == "on_demand":
                    submitted = time.perf_counter_ns()
                    restore()
                if mode != "resident":
                    torch.cuda.current_stream().wait_event(end)
                token = forward(turn, False)
                finished = time.perf_counter_ns()
                rows.append(dict(mode=mode, wait_start_ns=wait_start, ready_ns=ready,
                                 token_ns=finished, restore_start_ns=submitted, token=token,
                                 exact_cache_match=torch.equal(cache.view(torch.int16), reference.view(torch.int16)),
                                 restore_ms=start.elapsed_time(end) if submitted else None))
        data = dict(shape=list(SHAPE), dtype="float16", bytes=cache.numel()*2,
                    wait_seconds=WAIT, expected_token=expected, rows=rows,
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
        path.write_text(json.dumps(data, indent=2) + "\n")
        verify(data)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "verify"])
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.report)
    else:
        verify(json.loads(args.report.read_text()))
