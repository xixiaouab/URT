"""bench_base.py OUT.json: same profiling protocol as bench_eff.py (DINOv2-G, bf16, one GPU) for full fine-tuning, VPT-Deep (p=50), LoRA (r=16 on qkv)
and AdaptFormer (bottleneck 64, parallel to the MLP). All use PyTorch scaled_dot_product_attention through timm."""
import json, sys, time, math, torch, torch.nn as nn, torch.nn.functional as F, timm
B = "vit_giant_patch14_dinov2.lvd142m"
class LoRA(nn.Module):
    def __init__(s, lin, r=16):
        super().__init__(); s.lin = lin; s.a = nn.Linear(lin.in_features, r, bias=False); s.b = nn.Linear(r, lin.out_features, bias=False); nn.init.zeros_(s.b.weight)
    def forward(s, x): return s.lin(x) + s.b(s.a(x))
class AF(nn.Module):
    def __init__(s, mlp, d, k=64):
        super().__init__(); s.mlp = mlp; s.down = nn.Linear(d, k, bias=False); s.up = nn.Linear(k, d, bias=False); nn.init.zeros_(s.up.weight)
    def forward(s, x): return s.mlp(x) + s.up(F.relu(s.down(x)))
class VPT(nn.Module):
    def __init__(s, blk, d, p=50, first=False):
        super().__init__(); s.blk = blk; s.first = first; s.p = p; s.prompt = nn.Parameter(torch.zeros(1, p, d)); nn.init.uniform_(s.prompt, -0.05, 0.05)
    def forward(s, x, *a, **k):
        pr = s.prompt.expand(len(x), -1, -1).to(x.dtype)
        x = torch.cat([x[:, :1], pr, x[:, 1:] if s.first else x[:, 1 + s.p:]], 1)
        return s.blk(x, *a, **k)
def build(method, size):
    net = timm.create_model(B, pretrained=True, num_classes=0, img_size=size); d = net.embed_dim
    if method != "full":
        for p in net.parameters(): p.requires_grad_(False)
    if method == "lora":
        for b in net.blocks: b.attn.qkv = LoRA(b.attn.qkv)
    elif method == "adaptformer":
        for b in net.blocks: b.mlp = AF(b.mlp, d)
    elif method == "vpt":
        net.blocks = nn.Sequential(*[VPT(b, d, 50, i == 0) for i, b in enumerate(net.blocks)])
    head = nn.Linear(d, 1000)
    return nn.Sequential(net, head).cuda(), sum(p.numel() for p in net.parameters() if p.requires_grad), sum(p.numel() for p in timm.create_model(B, pretrained=False, num_classes=0).parameters())
out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "attention": "timm fused_attn=%s (F.scaled_dot_product_attention)" % timm.layers.use_fused_attn()}
for method in ("full", "vpt", "lora", "adaptformer"):
    for size, bs in ((224, 64), (1024, 4)):
        try:
            torch.cuda.empty_cache(); m, ntrain, nback = build(method, size)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
            x = torch.randn(bs, 3, size, size, device="cuda"); y = torch.randint(0, 1000, (bs,), device="cuda")
            def step():
                with torch.autocast("cuda", dtype=torch.bfloat16): logits = m(x)
                loss = F.cross_entropy(logits.float(), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            m.train(); 
            if method != "full": m[0].eval()
            for _ in range(3): step()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); n = 20 if size == 224 else 10; t = time.time()
            for _ in range(n): step()
            torch.cuda.synchronize(); dt = time.time() - t
            r = {"train_bs": bs, "train_img_s": n * bs / dt, "train_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "params_m": ntrain / 1e6, "params_pct": 100.0 * ntrain / nback}
            m.eval(); opt.zero_grad(set_to_none=True); x1 = x[:1]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5): m(x1)
                torch.cuda.synchronize(); ts = []
                for _ in range(30):
                    t = time.time(); m(x1); torch.cuda.synchronize(); ts.append(time.time() - t)
            ts.sort(); r["infer_ms_bs1_median"] = 1000 * ts[len(ts) // 2]
            del m, opt, x, y
        except Exception as e:
            r = {"error": repr(e)[:300]}
        out.setdefault(method, {})[str(size)] = r; print(method, size, r, flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
