"""Efficiency of the transport adapter on DINOv2-G: peak GPU memory and throughput of a training step, latency of inference (bf16)."""
import json, sys, time, torch, torch.nn.functional as F
from urt.model import AdaptedModel
out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
for size, bs in ((224, 64), (1024, 4)):
    torch.cuda.empty_cache()
    m = AdaptedModel("vit_giant_patch14_dinov2.lvd142m", 1000, 16, None, size).cuda()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    x = torch.randn(bs, 3, size, size, device="cuda"); y = torch.randint(0, 1000, (bs,), device="cuda")
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(x)
        o, d = m.regularizers(); loss = F.cross_entropy(logits.float(), y) + 1e-2 * o + 1e-3 * d
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    m.train()
    for _ in range(3): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); n = 20 if size == 224 else 10; t = time.time()
    for _ in range(n): step()
    torch.cuda.synchronize(); dt = time.time() - t
    r = {"train_bs": bs, "train_img_s": n * bs / dt, "train_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
         "params_m": m.adapter_params() / 1e6, "params_pct": 100.0 * m.adapter_params() / m.backbone_params, "tokens": (size // 14) ** 2}
    m.eval(); opt.zero_grad(set_to_none=True); x1 = x[:1]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5): m(x1)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = []
        for _ in range(30):
            t = time.time(); m(x1); torch.cuda.synchronize(); ts.append(time.time() - t)
    ts.sort(); r["infer_ms_bs1_median"] = 1000 * ts[len(ts) // 2]; r["infer_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    out[str(size)] = r; print(size, r, flush=True); del m, opt, x, y
json.dump(out, open(sys.argv[1], "w"), indent=1)
