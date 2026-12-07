"""bench_scale.py OUT.json: how cost scales on DINOv2-G (bf16, one GPU, batch 4 for training, batch 1 for inference).
Sweep 1: input resolution, for three ways of training - frozen backbone + linear head, the transport adapter (r=16), full fine-tuning.
Sweep 2: adapter rank at 224 px.  Each number is measured after warm-up; peak memory is torch.cuda.max_memory_allocated."""
import json, sys, time, torch, timm, torch.nn.functional as F
from urt.model import AdaptedModel
B = "vit_giant_patch14_dinov2.lvd142m"; out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "res": [], "rank": []}

def build(mode, size, rank=16):
    if mode == "ours":
        m = AdaptedModel(B, 1000, rank, None, size).cuda(); reg = m.regularizers
    else:
        m = timm.create_model(B, pretrained=False, num_classes=1000, img_size=size).cuda(); reg = None
        if mode == "frozen":
            for n, p in m.named_parameters(): p.requires_grad_(n.startswith("head."))
    return m, reg

def measure(mode, size, rank=16, bs=4):
    torch.cuda.empty_cache(); m, reg = build(mode, size, rank)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-5)
    x = torch.randn(bs, 3, size, size, device="cuda"); y = torch.randint(0, 1000, (bs,), device="cuda")
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16): logits = m(x)
        loss = F.cross_entropy(logits.float(), y)
        if reg is not None: o, d = reg(); loss = loss + 1e-2 * o + 1e-3 * d
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    m.train()
    for _ in range(3): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); n = 12; t = time.time()
    for _ in range(n): step()
    torch.cuda.synchronize(); dt = time.time() - t
    r = {"mode": mode, "size": size, "tokens": (size // 14) ** 2, "rank": rank, "train_img_s": n * bs / dt, "train_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
         "trainable_m": sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6}
    m.eval(); opt.zero_grad(set_to_none=True); del opt; x1 = x[:1]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5): m(x1)
        torch.cuda.synchronize(); ts = []
        for _ in range(40):
            t = time.time(); m(x1); torch.cuda.synchronize(); ts.append(time.time() - t)
    ts.sort(); r["infer_ms"] = 1000 * ts[len(ts) // 2]; del m, x, y; return r

for size in (224, 448, 672, 896, 1022):
    for mode in ("frozen", "ours", "full"):
        try: r = measure(mode, size)
        except torch.OutOfMemoryError: r = {"mode": mode, "size": size, "oom": True}; torch.cuda.empty_cache()
        out["res"].append(r); print(r, flush=True); json.dump(out, open(sys.argv[1], "w"), indent=1)
out["rank"].append(dict(measure("frozen", 224, bs=32), rank=0)); print(out["rank"][-1], flush=True)
for rank in (4, 8, 16, 32, 64, 128, 256):
    out["rank"].append(measure("ours", 224, rank, bs=32)); print(out["rank"][-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1); print("BENCH_DONE")
