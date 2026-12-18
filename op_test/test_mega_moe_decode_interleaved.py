"""Graph replay regression for V4.1 decode with fixed expert placement.

Run one shape, capacity and route per process group, for example

    MEGAMOE_W8A8_DECODE_OPT_ENABLE=1 MEGAMOE_W8A8_DECODE_INTERLEAVE=1 \
    MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1 DG_MAX_TOKENS=4096 \
    DG_TOKEN_COUNTS=0,1,16,31,32,33,96,256 DG_HOT_MULT=2 \
    python3 test_mega_moe_decode_interleaved.py 6 --experts-per-rank 67

Unset COMPACT_CARRIER to test full-byte packing. The ordinary pair32 result
is the bitwise oracle. Use test_mega_moe_fp8.py for the framework reference
and timing.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _packed_weights(experts, rank, compact):
    from deepgemm.group_gemm_weight_pack import pack_fp8_weight_pair32
    from deepgemm.mega import compact_fp8_decode_weights, transform_weights_for_mega_moe
    from deepgemm.mega.mega_moe import _decode_payload

    device = torch.cuda.current_device()
    # Use all 64 representable byte patterns, including negative zero.
    codes = [i for i in range(256) if i & 0x47 in (0, 0x41, 0x42, 0x46)]
    lut = torch.tensor(codes, device=device, dtype=torch.uint8)
    tensors, scales = [], []
    for n, k in ((4608, 5120), (5120, 2304)):
        w = torch.empty((experts, n, k), device=device, dtype=torch.uint8)
        for expert in w:
            expert.copy_(lut[torch.randint(len(codes), (n, k), device=device)])
        tensors.append(w.view(torch.float8_e4m3fn))
        # Deliberately exercise a contiguous, non-vector-aligned scale view.
        sf = torch.rand(experts * n + 1, device=device)[1:].view(experts, n)
        scales.append((sf.mul_(0.0002)).add_(0.0001))

    plain = tuple(pack_fp8_weight_pair32(w.clone()) for w in tensors)
    carrier = transform_weights_for_mega_moe(*tensors)
    payload = tuple(_decode_payload(w) for w in carrier)
    assert all(w.shape[-4:] == (4, 2, 16, 12 if compact else 16) for w in payload)
    # The model loader retains an alias of the storage via Parameter.data.
    aliases = []
    for w, src, expected, original in zip(carrier, tensors, payload, plain):
        p = torch.nn.Parameter(torch.empty(0, device=device, dtype=w.dtype), requires_grad=False)
        p.data = w.view(src.shape)
        # The framework rebuilds the original pair32 shape from a Parameter.
        alias = p.data.view_as(original)
        resolved = _decode_payload(alias)
        assert resolved.shape == expected.shape and resolved.data_ptr() == expected.data_ptr()
        try:
            _decode_payload(alias[1:])
        except ValueError:
            pass
        else:
            raise AssertionError("a partial packed storage alias was accepted")
        aliases.append(alias)

    direct = compact_fp8_decode_weights(*plain)
    assert all(w.shape[-4:] == (4, 2, 16, 12) for w in direct)
    recoded = compact_fp8_decode_weights(*aliases)
    for a, b in zip(direct, recoded):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    # Failure in either layer must preserve both complete inputs.
    for w in plain:
        byte = w.view(torch.uint8).view(-1)[-1:]
        saved = byte.clone()
        byte.fill_(1)
        fallback = compact_fp8_decode_weights(*plain)
        assert all(a is b for a, b in zip(fallback, plain))
        byte.copy_(saved)

    # Mix ordinary, full-byte and compact buffers within a process group.
    mixed = (plain, aliases, direct)[rank % 3]
    layouts = [plain, aliases, direct, mixed]
    if compact:
        # Let the real load-time encoder reject a single byte in L1 or L2
        # on odd ranks. Both matrices must then retain all eight bits there.
        if rank % 2:
            bad = (rank // 2) % 2
            tensors[bad].view(torch.uint8)[0, 0, 0] = 0x3D
            reference = list(plain)
            reference[bad] = pack_fp8_weight_pair32(tensors[bad].clone())
            raw = transform_weights_for_mega_moe(*tensors)
            fallback = tuple(w.view_as(v) for w, v in zip(raw, plain))
            assert all(_decode_payload(w).shape[-4:] == (4, 2, 16, 16) for w in fallback)
            assert all(a is b for a, b in zip(compact_fp8_decode_weights(*fallback), fallback))
        else:
            reference, fallback = plain, aliases
        layouts.extend((reference, fallback))
    return [tuple(zip(weights, scales)) for weights in layouts]


def _routes(rank, counts, topk, experts):
    world = len(counts)
    device = torch.cuda.current_device()
    hot = int(os.getenv("DG_HOT_MULT", "0"))
    assert hot in (0, 2)
    offset = sum(counts[:rank]) * topk
    slot = torch.arange(offset, offset + counts[rank] * topk, device=device)
    if hot:
        dest = torch.where(slot % (world // 2) == 0, 0, 1 + slot % (world - 1))
        rows = torch.bincount(dest, minlength=world)
        dist.all_reduce(rows)
        if rank == 0 and sum(counts):
            print(f"[HOT_RECV_VERIFY] rows_per_rank={rows.tolist()} "
                  f"MULT={rows[0].item() * world / rows.sum().item():.4f}x", flush=True)
    else:
        dest = slot % world
    # Use the final experts to exercise a partial slab and the last fold
    # slot, including replay when a hot expert exceeds its row reservation.
    ids = (dest * experts + (experts - topk) + slot % topk).view(-1, topk)
    weights = torch.randn(ids.shape, device=device).softmax(dim=-1)
    return ids, weights


def _worker(rank, topk, counts, capacity, experts):
    import deepgemm.mega as mega

    torch.cuda.set_device(rank)
    torch.manual_seed(int(os.getenv("DG_SEED", "20261208")) + rank)
    dist.init_process_group("nccl", rank=rank, world_size=len(counts))
    buf = mega.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, experts * len(counts), capacity, topk, 5120, 2304)
    assert buf.decode
    layouts = _packed_weights(experts, rank, os.getenv("MEGAMOE_W8A8_DECODE_COMPACT_CARRIER") == "1")
    x = torch.randn((counts[rank], 5120), device=rank, dtype=torch.bfloat16)
    ids, weights = _routes(rank, counts, topk, experts)
    outputs = [torch.empty_like(x) for _ in layouts]

    def run():
        for (l1, l2), y in zip(layouts, outputs):
            mega.mega_moe_preprocess(x, ids, weights, buf, x.size(0))
            mega.fp8_mega_moe(y, l1, l2, buf, activation_clamp=10.0, fast_math=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()

    initial = ids.clone()
    for step in range(12):
        ids.copy_(initial)
        if step % 3 == 1:
            ids[:, 1:] = -1  # Keep the nonzero scores and stale combine data.
        elif step % 3 == 2:
            ids.fill_(-1)
        for y in outputs:
            y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(outputs[0]).all()
        if step % 3 == 2:
            assert not outputs[0].count_nonzero()
        for label, out in zip(("alias", "compact", "mixed"), outputs[1:4]):
            assert torch.equal(out.view(torch.uint8), outputs[0].view(torch.uint8)), (rank, label, step)
        if len(outputs) == 6:
            assert torch.isfinite(outputs[4]).all()
            assert torch.equal(outputs[4].view(torch.uint8), outputs[5].view(torch.uint8)), (
                rank, "rank-local fallback", step)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    print(f"[interleaved] rank={rank} tokens={counts[rank]} PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topk", type=int, choices=(3, 6))
    parser.add_argument("--experts-per-rank", type=int, help="defaults to the EPLB topology")
    args = parser.parse_args()
    experts = args.experts_per_rank
    if experts is None:
        experts = 52 if args.topk == 6 else 20
    if not args.topk <= experts <= 256:
        parser.error("this routing fixture needs topk to 256 experts per rank")
    counts = tuple(map(int, os.getenv("DG_TOKEN_COUNTS", "0,1,8,16,24,30,31,32").split(",")))
    capacity = int(os.getenv("DG_MAX_TOKENS", str(max(1, max(counts)))))
    assert len(counts) in (4, 8) and min(counts) >= 0 and capacity >= max(1, max(counts))
    assert os.getenv("MEGAMOE_W8A8_DECODE_INTERLEAVE") == "1"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    mp.spawn(_worker, args=(args.topk, counts, capacity, experts), nprocs=len(counts), join=True)
