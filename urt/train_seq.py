"""GPU-cached training with on-GPU RandomResizedCrop + flip.

--tasks 1  : ordinary full-data classification.
--tasks T  : rehearsal-free class-incremental learning; the same adapters are trained sequentially on T disjoint
             class groups, the loss of each task only sees the logits of its own classes, evaluation is over all
             classes seen so far. Reports the accuracy matrix, final accuracy A_T and forgetting F_T.
--holdout f: keep a fraction f of the training images (per class) aside and evaluate on it instead of the test split
             (used for hyper-parameter selection only).
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import timm
from torchvision.ops import roi_align
from .model import AdaptedModel
from .train import load_split


def rrc(x, gen, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3), out=224):
    n, _, h, w = x.shape
    area = h * w * (scale[0] + (scale[1] - scale[0]) * torch.rand(n, device=x.device, generator=gen))
    logr = math.log(ratio[0]) + (math.log(ratio[1]) - math.log(ratio[0])) * torch.rand(n, device=x.device, generator=gen)
    ar = torch.exp(logr)
    cw, ch = torch.sqrt(area * ar).clamp(max=w), torch.sqrt(area / ar).clamp(max=h)
    x0 = torch.rand(n, device=x.device, generator=gen) * (w - cw)
    y0 = torch.rand(n, device=x.device, generator=gen) * (h - ch)
    boxes = torch.stack([torch.arange(n, device=x.device, dtype=x.dtype), x0, y0, x0 + cw, y0 + ch], 1)
    y = roi_align(x, boxes, (out, out), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(n, device=x.device, generator=gen) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), y.flip(3), y)


@torch.no_grad()
def accuracy(model, prep, x, y, seen, batch=500):
    model.eval(); correct = 0
    mask = torch.full((model.head.out_features,), float("-inf"), device=x.device); mask[seen] = 0
    for i in range(0, len(y), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(prep(x[i:i + batch]))
        correct += ((logits.float() + mask).argmax(1) == y[i:i + batch]).sum().item()
    return 100.0 * correct / max(1, len(y))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True); p.add_argument("--task", required=True)
    p.add_argument("--train-split", default="train"); p.add_argument("--test-split", default="test")
    p.add_argument("--backbone", default="vit_base_patch16_224.orig_in21k"); p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup", type=int, default=10); p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--tasks", type=int, default=1)
    p.add_argument("--holdout", type=float, default=0.0); p.add_argument("--no-aug", action="store_true")
    p.add_argument("--save", action="store_true"); p.add_argument("--load", default=None)   # write / evaluate OUT/last.pt
    p.add_argument("--nsp", type=float, default=0.0,
                   help="continual learning: after each task keep the input subspace holding this fraction of the feature energy of "
                        "all tasks seen so far, and restrict later updates to its orthogonal complement (0 = plain sequential)")
    a = p.parse_args()
    if os.path.exists(os.path.join(a.out, "result.json")):
        return
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    x, y = load_split(a.cache, a.task, a.train_split)
    x = torch.from_numpy(np.ascontiguousarray(x)).to(dev); y = y.to(dev)
    C = int(open(os.path.join(a.cache, f"{a.task}_classes.txt")).read())
    if a.holdout > 0:                                   # fixed split (independent of the run seed)
        rng = np.random.RandomState(12345); yc = y.cpu().numpy(); val = np.zeros(len(yc), bool)
        for c in range(C):
            idx = np.where(yc == c)[0]; val[rng.permutation(idx)[:max(1, int(round(a.holdout * len(idx))))]] = True
        val = torch.from_numpy(val).to(dev); xe, ye = x[val], y[val]; x, y = x[~val], y[~val]
    else:
        xe, ye = load_split(a.cache, a.task, a.test_split)
        xe = torch.from_numpy(np.ascontiguousarray(xe)).to(dev); ye = ye.to(dev)
    model = AdaptedModel(a.backbone, C, a.rank).to(dev)
    cfg = timm.data.resolve_data_config({}, model=model.net)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1) * 255
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)

    def prep(u8, train=False):
        z = u8.permute(0, 3, 1, 2).float()
        if train and not a.no_aug:
            z = rrc(z, gen)
        elif z.shape[-1] != 224:
            z = F.interpolate(z, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 255)
        return (z - mean) / std

    order = np.arange(C) if a.tasks == 1 else np.random.RandomState(a.seed).permutation(C)
    groups = [torch.from_numpy(g).to(dev) for g in np.array_split(order, a.tasks)]
    decay = [q for n, q in model.named_parameters() if q.requires_grad and q.ndim == 2 and "basis" not in n]
    plain = [q for n, q in model.named_parameters() if q.requires_grad and not (q.ndim == 2 and "basis" not in n)]
    acc, log, t0, finite = [], [], time.time(), True
    cov_in = [None] * len(model.adapters); cov_z = [None] * len(model.adapters); null_in = null_z = None; nullity = []

    @torch.no_grad()
    def add_covariances(idx_all):
        """uncentred second moments of every adapter's input tokens (d x d) and of its gated latent code (r x r)."""
        model.eval(); grab = {}
        hooks = [ad.register_forward_pre_hook(lambda m, i, k=k: grab.__setitem__(k, i[0])) for k, ad in enumerate(model.adapters)]
        for i in range(0, len(idx_all), 250):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(prep(x[idx_all[i:i + 250]]))
            for k, ad in enumerate(model.adapters):
                h = grab[k].float(); h2 = h.reshape(-1, h.shape[-1]).double()
                z = F.gelu(ad.local(h)) * torch.sigmoid(ad.gate(h.mean(1, keepdim=True))); z2 = z.reshape(-1, z.shape[-1]).double()
                cov_in[k] = h2.t() @ h2 + (0 if cov_in[k] is None else cov_in[k])
                cov_z[k] = z2.t() @ z2 + (0 if cov_z[k] is None else cov_z[k])
        for hk in hooks: hk.remove()

    def complement(cov):
        """projector onto the orthogonal complement of the leading eigen-directions that hold a fraction --nsp of the energy."""
        w, v = torch.linalg.eigh(cov); w = w.clamp_min(0).flip(0); v = v.flip(1)
        k = int((torch.cumsum(w, 0) / w.sum() < a.nsp).sum().item()) + 1
        keep = v[:, :k]; return (torch.eye(len(w), device=cov.device, dtype=cov.dtype) - keep @ keep.t()).float(), len(w) - k
    if a.load:                                          # evaluate a saved final model: accuracy per task group and over all classes
        model.load_state_dict(torch.load(a.load, map_location=dev), strict=False)
        acc.append([accuracy(model, prep, xe[torch.isin(ye, g)], ye[torch.isin(ye, g)], torch.cat(groups)) for g in groups])
    for t, classes in enumerate([] if a.load else groups):
        sel = torch.isin(y, classes).nonzero().squeeze(1)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
        spe = math.ceil(len(sel) / a.batch_size); total, warm = a.epochs * spe, a.warmup * spe
        sched = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        mask = torch.full((C,), float("-inf"), device=dev); mask[classes] = 0
        if null_in is not None:
            old_classes = torch.cat(groups[:t]); head_w0 = model.head.weight.detach()[old_classes].clone(); head_b0 = model.head.bias.detach()[old_classes].clone()
        step = 0
        for epoch in range(a.epochs):
            model.train(); tot = 0.0
            perm = sel[torch.randperm(len(sel), device=dev, generator=gen)]
            for i in range(0, len(perm), a.batch_size):
                idx = perm[i:i + a.batch_size]
                for g in opt.param_groups:
                    g["lr"] = a.lr * sched(step)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(prep(x[idx], True))
                task = F.cross_entropy(logits.float() + mask, y[idx])
                orth, depth = model.regularizers()
                loss = task + a.lam_orth * orth + a.lam_depth * depth
                if null_in is not None:
                    before = [(ad.local.weight.detach().clone(), ad.gate.weight.detach().clone(), ad.gate.bias.detach().clone(),
                               ad.basis.detach().clone(), ad.gamma.detach().clone()) for ad in model.adapters]
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                if null_in is not None:
                    with torch.no_grad():        # keep only the part of the step that old-task features cannot see
                        for ad, (v0, w0, b0, u0, g0), pi, pz in zip(model.adapters, before, null_in, null_z):
                            ad.local.weight.copy_(v0 + (ad.local.weight - v0) @ pi)
                            ad.gate.weight.copy_(w0 + (ad.gate.weight - w0) @ pi)
                            ad.basis.copy_(u0 + (ad.basis - u0) @ pz)
                            ad.gate.bias.copy_(b0); ad.gamma.copy_(g0)
                        model.head.weight[old_classes] = head_w0; model.head.bias[old_classes] = head_b0
                step += 1; tot += task.item() * len(idx)
            if not math.isfinite(tot):
                finite = False; break
            if (epoch + 1) % max(1, a.epochs // 10) == 0:
                log.append({"task": t, "epoch": epoch + 1, "loss": tot / len(sel), "seconds": time.time() - t0})
        if not finite:
            break
        seen = torch.cat(groups[:t + 1])
        acc.append([accuracy(model, prep, xe[torch.isin(ye, g)], ye[torch.isin(ye, g)], seen) for g in groups[:t + 1]])
        print("task", t, ["%.1f" % v for v in acc[-1]], flush=True)
        if a.nsp > 0 and t < len(groups) - 1:
            add_covariances(sel[torch.randperm(len(sel), device=dev, generator=gen)[:2000]])
            pin, pz = zip(*[complement(c) for c in cov_in]), zip(*[complement(c) for c in cov_z])
            (null_in, din), (null_z, dz) = pin, pz
            nullity.append([float(np.mean(din)), float(np.mean(dz))]); print("free dims (input, latent)", nullity[-1], flush=True)
    result = {"args": vars(a), "log": log, "finite": finite, "acc_matrix": acc, "total_seconds": time.time() - t0,
              "adapter_params": model.adapter_params(), "params_pct": 100.0 * model.adapter_params() / model.backbone_params,
              "gamma": [m.gamma.item() for m in model.adapters], "free_dims": nullity}
    if finite:
        T = len(groups)
        result["A_T"] = float(np.mean(acc[-1]))
        if not a.load:                                  # forgetting needs the accuracies recorded during training
            result["F_T"] = float(np.mean([max(acc[i][j] for i in range(j, T - 1)) - acc[-1][j] for j in range(T - 1)])) if T > 1 else 0.0
        result["all"] = accuracy(model, prep, xe, ye, torch.cat(groups))
        result["val" if a.holdout > 0 else "test"] = result["all"]
    if a.save:
        torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("net.") or ".adapter." in k}, os.path.join(a.out, "last.pt"))
    json.dump(result, open(os.path.join(a.out, "result.tmp"), "w"))
    os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))
    print(json.dumps({k: result[k] for k in ("A_T", "F_T", "all", "total_seconds") if k in result}))


if __name__ == "__main__":
    main()
