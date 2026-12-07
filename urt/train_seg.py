"""Semantic segmentation on ADE20K with a frozen backbone, pre-block adapters and a light decoder on four intermediate layers.
Training: random rescale (0.5-2.0), random crop, flip. Evaluation: sliding window at the training crop size (single-scale, or
multi-scale + flip). --holdout N keeps N training images aside for model selection (--eval holdout)."""
import argparse, glob, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from .model import AdaptedModel

ROOT = os.environ.get("URT_ROOT", "work") + "/data/img/ade/ADEChallengeData2016"


def pairs(split):
    ims = sorted(glob.glob(f"{ROOT}/images/{split}/*.jpg"))
    return [(p, p.replace("/images/", "/annotations/").replace(".jpg", ".png")) for p in ims]


class Train(Dataset):
    def __init__(self, items, crop):
        self.items, self.crop = items, crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c = self.crop
        im, lb = Image.open(self.items[i][0]).convert("RGB"), Image.open(self.items[i][1])
        w, h = im.size; s = c / min(w, h) * np.random.uniform(0.5, 2.0)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im, lb = np.asarray(im.resize((nw, nh), Image.BICUBIC)), np.asarray(lb.resize((nw, nh), Image.NEAREST)).astype(np.int16) - 1
        lb[lb < 0] = 255
        x, y = np.zeros((c, c, 3), np.uint8), np.full((c, c), 255, np.int16)
        t, l = np.random.randint(0, max(nh - c, 0) + 1), np.random.randint(0, max(nw - c, 0) + 1)
        a, b = im[t:t + c, l:l + c], lb[t:t + c, l:l + c]
        x[:a.shape[0], :a.shape[1]], y[:b.shape[0], :b.shape[1]] = a, b
        if np.random.rand() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy()).long()


def tap(net, x, take):
    """patch features (B, C, h, w) of the given blocks, after the final norm; timm ViT and EVA expose this under different names"""
    if hasattr(net, "get_intermediate_layers"): return net.get_intermediate_layers(x, n=take, reshape=True, norm=True)
    return net.forward_intermediates(x, indices=take, norm=True, output_fmt="NCHW", intermediates_only=True)


class Seg(nn.Module):
    def __init__(self, backbone, rank, crop, head, classes=150):
        super().__init__()
        self.body = AdaptedModel(backbone, 1, rank, image_size=crop)
        self.body.head = nn.Identity()
        depth = len(self.body.net.blocks); self.take = [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        d = 4 * self.body.net.embed_dim
        if head == "linear":
            self.dec = nn.Sequential(nn.BatchNorm2d(d), nn.Conv2d(d, classes, 1))
        else:
            self.dec = nn.Sequential(nn.BatchNorm2d(d), nn.Conv2d(d, 768, 1), nn.BatchNorm2d(768), nn.GELU(),
                                     nn.Conv2d(768, 768, 3, padding=1), nn.BatchNorm2d(768), nn.GELU(), nn.Conv2d(768, classes, 1))

    def train(self, mode=True):
        super().train(mode); self.body.net.eval(); return self

    def forward(self, x):
        f = tap(self.body.net, x, self.take)
        return F.interpolate(self.dec(torch.cat(f, 1).float()), size=x.shape[-2:], mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(model, items, crop, norm, scales=(1.0,), flip=False, classes=150):
    model.eval(); inter, union = torch.zeros(classes, dtype=torch.float64), torch.zeros(classes, dtype=torch.float64)
    stride = crop * 2 // 3
    for p, q in items:
        im = Image.open(p).convert("RGB"); lb = torch.from_numpy(np.asarray(Image.open(q)).astype(np.int64) - 1).cuda()
        H, W = lb.shape; prob = torch.zeros(classes, H, W, device="cuda")
        for s in scales:
            k = crop * s / min(W, H); nw, nh = max(1, round(W * k)), max(1, round(H * k))
            x = norm(torch.from_numpy(np.asarray(im.resize((nw, nh), Image.BICUBIC))).cuda()[None])
            ph, pw = max(crop - nh, 0), max(crop - nw, 0)
            x = F.pad(x, (0, pw, 0, ph)); hh, ww = x.shape[-2:]
            ys = sorted({min(t, hh - crop) for t in range(0, max(hh - crop, 0) + stride, stride)}); xs = sorted({min(l, ww - crop) for l in range(0, max(ww - crop, 0) + stride, stride)})
            win = torch.cat([x[:, :, t:t + crop, l:l + crop] for t in ys for l in xs])
            acc, cnt = torch.zeros(classes, hh, ww, device="cuda"), torch.zeros(1, hh, ww, device="cuda")
            for i in range(0, len(win), 8):
                w8 = win[i:i + 8]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(w8).float().softmax(1)
                    if flip: o = 0.5 * (o + model(w8.flip(-1)).float().softmax(1).flip(-1))
                for j in range(len(w8)):
                    t, l = ys[(i + j) // len(xs)], xs[(i + j) % len(xs)]
                    acc[:, t:t + crop, l:l + crop] += o[j]; cnt[:, t:t + crop, l:l + crop] += 1
            prob += F.interpolate((acc / cnt)[None, :, :nh, :nw], size=(H, W), mode="bilinear", align_corners=False)[0]
        pred = prob.argmax(0); keep = lb >= 0
        pk, lk = pred[keep], lb[keep]
        i_ = torch.bincount(lk[pk == lk], minlength=classes).double().cpu()
        inter += i_; union += torch.bincount(pk, minlength=classes).double().cpu() + torch.bincount(lk, minlength=classes).double().cpu() - i_
    return 100.0 * float((inter / union.clamp_min(1))[union > 0].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--backbone", default="vit_giant_patch14_dinov2.lvd142m")
    p.add_argument("--rank", type=int, default=16); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--iters", type=int, default=40000); p.add_argument("--batch-size", type=int, default=16); p.add_argument("--crop", type=int, default=518)
    p.add_argument("--head", default="conv"); p.add_argument("--holdout", type=int, default=0); p.add_argument("--eval", nargs="*", default=["holdout"])
    p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=14); p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--variant", default="")
    a = p.parse_args()
    os.environ["URT_VARIANT"] = a.variant
    if os.path.exists(os.path.join(a.out, "result.json")) and not a.eval_only: return
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
    items = pairs("training"); perm = np.random.RandomState(777).permutation(len(items))
    held = [items[i] for i in perm[:a.holdout]]; items = [items[i] for i in perm[a.holdout:]]
    model = Seg(a.backbone, a.rank, a.crop, a.head).cuda()
    if a.no_adapter:
        for q in model.body.adapters.parameters(): q.requires_grad_(False)
    cfg = timm.data.resolve_data_config({}, model=model.body.net)
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1) * 255; std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1) * 255
    norm = lambda u8: (u8.permute(0, 3, 1, 2).float() - mean) / std
    loader = DataLoader(Train(items, a.crop), batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True,
                        persistent_workers=True, worker_init_fn=lambda w: np.random.seed(a.seed * 1000 + w + int(time.time()) % 100000))
    tr = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    decay = [q for n, q in tr if q.ndim >= 2 and "basis" not in n]; plain = [q for n, q in tr if not (q.ndim >= 2 and "basis" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
    warm = 1500; sched = lambda s: (s + 1) / warm if s < warm else (1 - (s - warm) / (a.iters - warm)) ** 0.9
    step, log, t0, run = 0, [], time.time(), 0.0
    ck = os.path.join(a.out, "ckpt.pt"); state = lambda: {k: v for k, v in model.state_dict().items() if not k.startswith("body.net.") or ".adapter." in k}
    if a.eval_only:                                  # evaluate a finished run (last.pt) on further splits -> eval.json
        model.load_state_dict(torch.load(os.path.join(a.out, "last.pt"), map_location="cuda")["model"], strict=False)
        res = {}
        for e in a.eval:
            if e == "val": res["val_ss"] = evaluate(model, pairs("validation"), a.crop, norm)
            if e == "val_ms": res["val_ms"] = evaluate(model, pairs("validation"), a.crop, norm, scales=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75), flip=True)
        json.dump(res, open(os.path.join(a.out, "eval.json"), "w")); print(res); return
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cuda"); model.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"])
        step, log, t0 = c["step"], c["log"], time.time() - c["elapsed"]
    model.train()
    while step < a.iters:
        for xb, yb in loader:
            if step >= a.iters: break
            for g in opt.param_groups: g["lr"] = a.lr * sched(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(norm(xb.cuda(non_blocking=True)))
            task = F.cross_entropy(out.float(), yb.cuda(non_blocking=True), ignore_index=255)
            orth, depth = model.body.regularizers()
            loss = task + a.lam_orth * orth + a.lam_depth * depth
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            step += 1; run += task.item()
            if not math.isfinite(run): break
            if step % 500 == 0:
                log.append({"iter": step, "loss": run / 500, "seconds": time.time() - t0}); run = 0.0
                open(os.path.join(a.out, "progress.txt"), "a").write("%d %.4f %.0f\n" % (step, log[-1]["loss"], log[-1]["seconds"]))
            if step % 2000 == 0:
                torch.save({"model": state(), "opt": opt.state_dict(), "step": step, "log": log, "elapsed": time.time() - t0}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
        if not math.isfinite(run): break
    n_ad = 0 if a.no_adapter else model.body.adapter_params()
    result = {"args": vars(a), "log": log, "train_seconds": time.time() - t0, "finite": math.isfinite(run), "adapter_params": n_ad,
              "head_params": sum(q.numel() for q in model.dec.parameters()), "backbone_params": model.body.backbone_params, "params_pct": 100.0 * n_ad / model.body.backbone_params}
    torch.save({"model": state(), "step": step}, os.path.join(a.out, "last.pt"))
    for e in a.eval:
        if e == "holdout": result["holdout"] = evaluate(model, held, a.crop, norm)
        if e == "val": result["val_ss"] = evaluate(model, pairs("validation"), a.crop, norm)
        if e == "val_ms": result["val_ms"] = evaluate(model, pairs("validation"), a.crop, norm, scales=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75), flip=True)
    result["total_seconds"] = time.time() - t0
    json.dump(result, open(os.path.join(a.out, "result.tmp"), "w")); os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))


if __name__ == "__main__":
    main()
