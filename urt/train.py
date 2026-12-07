import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import timm
from .model import AdaptedModel


def load_split(cache, name, split):
    x = np.load(os.path.join(cache, f"{name}_{split}_x.npy"), mmap_mode="r")
    y = np.load(os.path.join(cache, f"{name}_{split}_y.npy"))
    return x, torch.from_numpy(y).long()


@torch.no_grad()
def evaluate(model, x, y, normalize, device, batch=512):
    model.eval()
    correct = 0
    for i in range(0, len(y), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(normalize(xb))
        correct += (logits.argmax(1).cpu() == y[i:i + batch]).sum().item()
    return 100.0 * correct / len(y)


@torch.no_grad()
def diagnostics2(model, xb):
    """Per-layer statistics on held-out images. update: ||adapter(H) - H||_F / ||H||_F at each insertion site.
    drift: ||H_l - H_l^frozen||_F / ||H_l^frozen||_F for the output tokens of block l, where the frozen reference is the same
    pre-trained backbone with all gates set to zero, run on the same images. Both are computed per image over all tokens and averaged.
    gram: ||U^T U - I||_F of each learned basis."""
    model.eval(); blocks = [m for m in model.net.modules() if type(m).__name__ == "AdaptedBlock"]
    upd = [[] for _ in blocks]; outs = [[] for _ in blocks]; hooks = []
    rel = lambda d, h: (d.flatten(1).norm(dim=1) / h.flatten(1).norm(dim=1).clamp_min(1e-12))
    for i, b in enumerate(blocks):
        hooks.append(b.adapter.register_forward_hook(lambda m, inp, out, i=i: upd[i].append(rel(out.float() - inp[0].float(), inp[0].float()).cpu())))
        hooks.append(b.register_forward_hook(lambda m, inp, out, i=i: outs[i].append(out.float().cpu())))
    for i in range(0, len(xb), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16): model(xb[i:i + 32])
    adapted = [torch.cat(o) for o in outs]; update = [torch.cat(u).mean().item() for u in upd]
    for o in outs: o.clear()
    saved = [b.adapter.gamma.data.clone() for b in blocks]
    for b in blocks: b.adapter.gamma.data.zero_()
    for i in range(0, len(xb), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16): model(xb[i:i + 32])
    for b, g in zip(blocks, saved): b.adapter.gamma.data.copy_(g)
    for h in hooks: h.remove()
    drift = [rel(a - torch.cat(o), torch.cat(o)).mean().item() for a, o in zip(adapted, outs)]
    gram = []
    for b in blocks:
        u = b.adapter.basis.float(); g = u.t() @ u
        gram.append((g - torch.eye(g.shape[0], device=g.device)).norm().item())
    return {"layer_update": update, "layer_drift": drift, "layer_gram": gram}


@torch.no_grad()
def diagnostics(model, xb):
    """erank: exp(entropy of normalised singular values) of the adapted token matrix entering the last block.
    attn_entropy: mean Shannon entropy (nats) of the last block's attention rows, over heads, queries and images."""
    model.eval(); last = model.net.blocks[-1].block; grab = {}
    h1 = last.register_forward_pre_hook(lambda m, i: grab.__setitem__("h", i[0].float()))
    h2 = last.attn.register_forward_pre_hook(lambda m, i: grab.__setitem__("a", i[0].float()))
    eranks, ents = [], []
    for i in range(0, len(xb), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(xb[i:i + 64])
        try:                                   # singular values = sqrt(eig(H H^T)); float64 eigvalsh is robust where GPU SVD fails
            g = grab["h"].double(); s = torch.linalg.eigvalsh(g @ g.transpose(1, 2)).clamp_min(0).sqrt(); p = s / s.sum(-1, keepdim=True)
            eranks.append(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).float())
        except Exception:
            eranks.append(torch.full((len(grab["h"]),), float("nan"), device=xb.device))
        at = last.attn; z = grab["a"]; B, N, D = z.shape; H = at.num_heads
        qkv = at.qkv.float()(z).reshape(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4); q, k = qkv[0], qkv[1]
        if hasattr(at, "q_norm"): q, k = at.q_norm.float()(q), at.k_norm.float()(k)
        w = torch.softmax((q * at.scale) @ k.transpose(-2, -1), -1)
        ents.append(-(w * torch.log(w.clamp_min(1e-12))).sum(-1).mean((1, 2)))
    h1.remove(); h2.remove(); model.float()
    return {"erank": torch.cat(eranks).mean().item(), "attn_entropy": torch.cat(ents).float().mean().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--train-split", default="train800")
    p.add_argument("--eval-splits", nargs="*", default=["val"])
    p.add_argument("--backbone", default="vit_base_patch16_224.orig_in21k")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lam-orth", type=float, default=1e-2)
    p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--save", action="store_true", help="write the trained adapter and head to OUT/last.pt")
    p.add_argument("--load", default=None, help="evaluate a saved last.pt instead of training")
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--norm", default="auto")
    p.add_argument("--variant", default=""); p.add_argument("--diag", action="store_true"); p.add_argument("--diag2", action="store_true")
    a = p.parse_args()
    os.environ["URT_VARIANT"] = a.variant
    if os.path.exists(os.path.join(a.out, "result.json")):
        return
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda"
    xtr, ytr = load_split(a.cache, a.task, a.train_split)
    num_classes = int(open(os.path.join(a.cache, f"{a.task}_classes.txt")).read())
    model = AdaptedModel(a.backbone, num_classes, a.rank, a.checkpoint, a.image_size).to(device)
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=device), strict=False); a.epochs = 0
    cfg = timm.data.resolve_data_config({}, model=model.net)
    if a.norm == "imagenet":
        cfg = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1) * 255
    normalize = lambda u8: (u8.permute(0, 3, 1, 2).float() - mean) / std
    xtr = torch.from_numpy(np.ascontiguousarray(xtr)).to(device)
    ytr = ytr.to(device)

    decay = [q for n, q in model.named_parameters() if q.requires_grad and q.ndim == 2 and "basis" not in n]
    plain = [q for n, q in model.named_parameters() if q.requires_grad and not (q.ndim == 2 and "basis" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": plain, "weight_decay": 0.0}], lr=a.lr)
    steps_per_epoch = math.ceil(len(ytr) / a.batch_size)
    total, warm = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch
    schedule = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    gen = torch.Generator(device=device); gen.manual_seed(a.seed)
    log, step, t0, tot = [], 0, time.time(), 0.0
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(len(ytr), device=device, generator=gen)
        tot = 0.0
        for i in range(0, len(perm), a.batch_size):
            idx = perm[i:i + a.batch_size]
            xb = normalize(xtr[idx])
            if a.flip:
                mask = torch.rand(len(idx), device=device, generator=gen) < 0.5
                xb = torch.where(mask.view(-1, 1, 1, 1), xb.flip(3), xb)
            for g in opt.param_groups:
                g["lr"] = a.lr * schedule(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                task = F.cross_entropy(model(xb), ytr[idx])
            orth, depth = model.regularizers()
            loss = task.float() + a.lam_orth * orth + a.lam_depth * depth
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            tot += task.item() * len(idx)
        if not math.isfinite(tot):
            break
        if (epoch + 1) % 10 == 0 or epoch + 1 == a.epochs:
            orth, depth = model.regularizers()
            log.append({"epoch": epoch + 1, "loss": tot / len(ytr), "orth": orth.item(), "depth": depth.item()})
    train_time = time.time() - t0
    result = {"args": vars(a), "log": log, "train_seconds": train_time, "finite": math.isfinite(tot),
              "adapter_params": model.adapter_params(), "backbone_params": model.backbone_params,
              "params_pct": 100.0 * model.adapter_params() / model.backbone_params,
              "gamma": [m.gamma.item() for m in model.adapters]}
    for split in a.eval_splits:
        x, y = load_split(a.cache, a.task, split)
        result[split] = evaluate(model, x, y, normalize, device)
    if a.diag:                                 # final-layer effective rank and attention entropy on 256 held-out images
        x, _ = load_split(a.cache, a.task, a.eval_splits[0])
        result.update(diagnostics(model, normalize(torch.from_numpy(np.ascontiguousarray(x[:256])).to(device))))
    if a.diag2:
        x, _ = load_split(a.cache, a.task, a.eval_splits[0])
        result.update(diagnostics2(model, normalize(torch.from_numpy(np.ascontiguousarray(x[:128])).to(device))))
    result["total_seconds"] = time.time() - t0
    if a.save:
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("net.") or ".adapter." in k}
        torch.save(state, os.path.join(a.out, "last.pt"))
    with open(os.path.join(a.out, "result.tmp"), "w") as f:
        json.dump(result, f)
    os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))
    print(json.dumps({k: result[k] for k in result if k not in ("args", "log", "gamma")}))


if __name__ == "__main__":
    main()
