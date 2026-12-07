"""Multispectral classification (EuroSAT, 13 Sentinel-2 bands) with a frozen RGB backbone: a trainable 1x1 band projection
(13 -> 3, initialised to select the red/green/blue bands) feeds the adapted backbone. The projection is counted as trainable."""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .model import AdaptedModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True); p.add_argument("--task", default="eurosatms"); p.add_argument("--out", required=True)
    p.add_argument("--backbone", default="vit_base_patch16_224.orig_in21k")
    p.add_argument("--train-split", default="train"); p.add_argument("--eval-splits", nargs="*", default=["val"])
    p.add_argument("--rank", type=int, default=16); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--batch-size", type=int, default=64); p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", action="store_true"); p.add_argument("--load", default=None)   # write / evaluate OUT/last.pt
    a = p.parse_args()
    if os.path.exists(os.path.join(a.out, "result.json")): return
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
    load = lambda s: (torch.from_numpy(np.concatenate([np.load(f"{a.cache}/{a.task}_{q}_x.npy") for q in s.split("+")]).astype(np.float32)).cuda(),
                      torch.from_numpy(np.concatenate([np.load(f"{a.cache}/{a.task}_{q}_y.npy") for q in s.split("+")])).cuda())
    xtr, ytr = load(a.train_split)
    mean, std = xtr.mean((0, 2, 3), keepdim=True), xtr.std((0, 2, 3), keepdim=True) + 1e-6
    bands, classes = xtr.shape[1], int(ytr.max()) + 1
    model = AdaptedModel(a.backbone, classes, a.rank).cuda()
    proj = nn.Conv2d(bands, 3, 1).cuda()
    with torch.no_grad():
        proj.weight.zero_(); proj.bias.zero_()
        for o, b in enumerate((3, 2, 1)): proj.weight[o, b, 0, 0] = 1.0        # Sentinel-2 B04 / B03 / B02 = red / green / blue
    up = lambda x: F.interpolate(x, size=224, mode="bilinear", align_corners=False)

    def augment(x):                                   # random resized crop (area 0.5-1), flips, on GPU
        n = len(x); s = torch.empty(n, device=x.device).uniform_(0.5, 1.0).sqrt()
        tx, ty = (torch.rand(n, device=x.device) * 2 - 1) * (1 - s), (torch.rand(n, device=x.device) * 2 - 1) * (1 - s)
        fx, fy = torch.randint(0, 2, (n,), device=x.device) * 2.0 - 1, torch.randint(0, 2, (n,), device=x.device) * 2.0 - 1
        th = torch.zeros(n, 2, 3, device=x.device); th[:, 0, 0], th[:, 1, 1], th[:, 0, 2], th[:, 1, 2] = s * fx, s * fy, tx, ty
        return F.grid_sample(x, F.affine_grid(th, (n, x.shape[1], 224, 224), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)

    def forward(x, train):
        x = (x - mean) / std
        x = augment(x) if train else up(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(proj(x)).float()

    tr = [(n, q) for n, q in list(model.named_parameters()) + list(proj.named_parameters()) if q.requires_grad]
    decay = [q for n, q in tr if q.ndim >= 2 and "basis" not in n]; plain = [q for n, q in tr if not (q.ndim >= 2 and "basis" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
    per = len(xtr) // a.batch_size; total, warm = a.epochs * per, a.warmup * per
    sched = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    if a.load:
        c = torch.load(a.load, map_location="cuda"); model.load_state_dict(c["model"], strict=False); proj.load_state_dict(c["proj"]); a.epochs = 0
    step, log, t0, ok = 0, [], time.time(), True
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(xtr), device="cuda"); run = 0.0
        for i in range(per):
            idx = perm[i * a.batch_size:(i + 1) * a.batch_size]
            for g in opt.param_groups: g["lr"] = a.lr * sched(step)
            task = F.cross_entropy(forward(xtr[idx], True), ytr[idx])
            orth, depth = model.regularizers()
            loss = task + a.lam_orth * orth + a.lam_depth * depth
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; run += task.item()
        log.append({"epoch": ep + 1, "loss": run / per, "seconds": time.time() - t0})
        if not math.isfinite(run): ok = False; break
    n_ad = model.adapter_params() + sum(q.numel() for q in proj.parameters())
    result = {"args": vars(a), "log": log, "finite": ok, "adapter_params": n_ad, "backbone_params": model.backbone_params, "params_pct": 100.0 * n_ad / model.backbone_params}
    model.eval()
    with torch.no_grad():
        for s in a.eval_splits:
            x, y = load(s); hit = 0
            for i in range(0, len(x), 256): hit += (forward(x[i:i + 256], False).argmax(1) == y[i:i + 256]).sum().item()
            result[s] = 100.0 * hit / len(x)
    result["total_seconds"] = time.time() - t0
    if a.save:
        torch.save({"model": {k: v for k, v in model.state_dict().items() if not k.startswith("net.") or ".adapter." in k}, "proj": proj.state_dict()}, os.path.join(a.out, "last.pt"))
    json.dump(result, open(os.path.join(a.out, "result.tmp"), "w")); os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))


if __name__ == "__main__":
    main()
