"""Domain-generalized semantic segmentation: train on GTAV (synthetic), test on Cityscapes val, BDD100K val and Mapillary
Vistas val (19 Cityscapes classes), with a frozen backbone, pre-block adapters and the same light decoder as train_seg.
Every dataset is read straight from its zip archive (data/raw/dgss). --holdout N keeps N GTAV images aside; that source-domain
score is the only quantity used for model selection. Evaluation: short side resized to the crop size, sliding window.
  python -m urt.train_dg --out DIR --rank 64 --lr 3e-4 --holdout 500 --eval holdout cityscapes bdd mapillary"""
import argparse, glob, io, json, math, os, time, zipfile
import numpy as np
import torch, torch.nn.functional as F
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from .train_seg import Seg

D = os.environ.get("URT_ROOT", "work") + "/data/raw/dgss"
CS = np.full(256, 255, np.uint8)                       # Cityscapes / GTAV label id -> train id
for t, i in enumerate([7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]): CS[i] = t
MV = np.full(256, 255, np.uint8)                       # Mapillary Vistas v1.2 class index -> train id (mapping of RobustNet / Rein)
for t, ids in enumerate([[13, 24, 41], [2, 15], [17], [6], [3], [45, 47], [48], [50], [30], [29], [27], [19], [20, 21, 22], [55], [61], [54], [58], [57], [52]]):
    for i in ids: MV[i] = t
ID = np.arange(256, dtype=np.uint8)
_Z = {}


def member(path, name):
    key = (os.getpid(), path)
    if key not in _Z: _Z[key] = zipfile.ZipFile(path)
    return Image.open(io.BytesIO(_Z[key].read(name)))


def index(pattern, suffix, must=""):
    """{basename without suffix: (zip path, member)} over all archives matching pattern"""
    out = {}
    for z in sorted(glob.glob(pattern)):
        for n in zipfile.ZipFile(z).namelist():
            if n.endswith(suffix) and must in n and "__MACOSX" not in n: out[os.path.basename(n)[:-len(suffix)]] = (z, n)
    return out


def dataset(name):
    """-> list of (image zip, image member, label zip, label member), label lookup table"""
    if name == "gtav": im, lb, lut = index(f"{D}/gtav/*_images.zip", ".png"), index(f"{D}/gtav/*_labels.zip", ".png"), CS
    elif name == "cityscapes": im, lb, lut = index(f"{D}/dgss_val.zip", "_leftImg8bit.png", "/val/"), index(f"{D}/dgss_val.zip", "_gtFine_labelIds.png", "/val/"), CS
    elif name == "bdd": im, lb, lut = index(f"{D}/bdd/bdd100k_images_10k.zip", ".jpg", "/val/"), index(f"{D}/bdd/bdd100k_seg_maps.zip", "_train_id.png", "/val/"), ID
    elif name == "mapillary": im, lb, lut = index(f"{D}/dgss_val.zip", ".jpg", "validation/images/"), index(f"{D}/dgss_val.zip", ".png", "validation/v1.2/labels/"), MV
    else: raise ValueError(name)
    keys = sorted(set(im) & set(lb))
    return [im[k] + lb[k] for k in keys], lut


def load(item, lut):
    im = member(item[0], item[1]).convert("RGB"); lb = member(item[2], item[3])
    if lb.size != im.size: lb = lb.resize(im.size, Image.NEAREST)       # a few GTAV frames come with mismatched label sizes
    return im, lb


class Train(Dataset):
    def __init__(self, items, lut, crop, ts=1.0):
        self.items, self.lut, self.crop, self.ts = items, lut, crop, ts

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c = self.crop
        im, lb = load(self.items[i], self.lut)
        w, h = im.size; s = self.ts * c / min(w, h) * np.random.uniform(0.5, 2.0)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im, lb = np.asarray(im.resize((nw, nh), Image.BICUBIC)), self.lut[np.asarray(lb.resize((nw, nh), Image.NEAREST))]
        x, y = np.zeros((c, c, 3), np.uint8), np.full((c, c), 255, np.uint8)
        t, l = np.random.randint(0, max(nh - c, 0) + 1), np.random.randint(0, max(nw - c, 0) + 1)
        a, b = im[t:t + c, l:l + c], lb[t:t + c, l:l + c]
        x[:a.shape[0], :a.shape[1]], y[:b.shape[0], :b.shape[1]] = a, b
        if np.random.rand() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy()).long()


@torch.no_grad()
def evaluate(model, items, lut, crop, norm, classes=19, scale=1.0):
    model.eval(); inter, union = torch.zeros(classes, dtype=torch.float64), torch.zeros(classes, dtype=torch.float64)
    stride = crop * 2 // 3
    for it in items:
        im, lb = load(it, lut); lb = torch.from_numpy(lut[np.asarray(lb)].astype(np.int64)).cuda()
        H, W = lb.shape; k = scale * crop / min(W, H); nw, nh = max(crop, round(W * k)), max(crop, round(H * k))
        x = norm(torch.from_numpy(np.asarray(im.resize((nw, nh), Image.BICUBIC))).cuda()[None])
        ys = sorted({min(t, nh - crop) for t in range(0, nh - crop + stride, stride)}); xs = sorted({min(l, nw - crop) for l in range(0, nw - crop + stride, stride)})
        win = torch.cat([x[:, :, t:t + crop, l:l + crop] for t in ys for l in xs])
        acc, cnt = torch.zeros(classes, nh, nw, device="cuda"), torch.zeros(1, nh, nw, device="cuda")
        for i in range(0, len(win), 8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(win[i:i + 8]).float().softmax(1)
            for j in range(len(o)):
                t, l = ys[(i + j) // len(xs)], xs[(i + j) % len(xs)]
                acc[:, t:t + crop, l:l + crop] += o[j]; cnt[:, t:t + crop, l:l + crop] += 1
        pred = F.interpolate((acc / cnt)[None], size=(H, W), mode="bilinear", align_corners=False)[0].argmax(0)
        keep = lb < classes; pk, lk = pred[keep], lb[keep]
        i_ = torch.bincount(lk[pk == lk], minlength=classes).double().cpu()
        inter += i_; union += torch.bincount(pk, minlength=classes).double().cpu() + torch.bincount(lk, minlength=classes).double().cpu() - i_
    return 100.0 * float((inter / union.clamp_min(1))[union > 0].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--backbone", default="vit_giant_patch14_dinov2.lvd142m")
    p.add_argument("--rank", type=int, default=16); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--iters", type=int, default=20000); p.add_argument("--batch-size", type=int, default=16); p.add_argument("--crop", type=int, default=518)
    p.add_argument("--head", default="conv"); p.add_argument("--holdout", type=int, default=500); p.add_argument("--eval", nargs="*", default=["holdout"])
    p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=14); p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--eval-only", action="store_true"); p.add_argument("--eval-scale", type=float, default=1.0); p.add_argument("--train-scale", type=float, default=1.0); p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if os.path.exists(os.path.join(a.out, "result.json")) and not a.eval_only: return
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
    items, lut = dataset("gtav"); perm = np.random.RandomState(777).permutation(len(items))
    held = [items[i] for i in perm[:a.holdout]]; items = [items[i] for i in perm[a.holdout:]]
    print("gtav train", len(items), "holdout", len(held), flush=True)
    model = Seg(a.backbone, a.rank, a.crop, a.head, classes=19).cuda()
    if a.no_adapter:
        for q in model.body.adapters.parameters(): q.requires_grad_(False)
    cfg = timm.data.resolve_data_config({}, model=model.body.net)
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1) * 255; std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1) * 255
    norm = lambda u8: (u8.permute(0, 3, 1, 2).float() - mean) / std

    def tests(res):
        for e in a.eval:
            if e == "holdout": its, l2 = held, lut
            else: its, l2 = dataset(e)
            if a.limit: its = its[:a.limit]
            res[e] = evaluate(model, its, l2, a.crop, norm, scale=a.eval_scale); res[e + "_n"] = len(its); print(e, res[e], len(its), flush=True)
        tg = [res[e] for e in ("cityscapes", "bdd", "mapillary") if e in res]
        if tg: res["dg_avg"] = float(np.mean(tg))

    ck = os.path.join(a.out, "ckpt.pt"); state = lambda: {k: v for k, v in model.state_dict().items() if not k.startswith("body.net.") or ".adapter." in k}
    if a.eval_only:
        model.load_state_dict(torch.load(os.path.join(a.out, "last.pt"), map_location="cuda")["model"], strict=False)
        res = {}; tests(res); json.dump(res, open(os.path.join(a.out, "eval.json" if a.eval_scale == 1.0 else "eval_s%g.json" % a.eval_scale), "w")); return
    loader = DataLoader(Train(items, lut, a.crop, a.train_scale), batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True,
                        persistent_workers=True, worker_init_fn=lambda w: np.random.seed(a.seed * 1000 + w + int(time.time()) % 100000))
    tr = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    decay = [q for n, q in tr if q.ndim >= 2 and "basis" not in n]; plain = [q for n, q in tr if not (q.ndim >= 2 and "basis" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
    warm = 1000; sched = lambda s: (s + 1) / warm if s < warm else (1 - (s - warm) / (a.iters - warm)) ** 0.9
    step, log, t0, run = 0, [], time.time(), 0.0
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
    tests(result); result["total_seconds"] = time.time() - t0
    json.dump(result, open(os.path.join(a.out, "result.tmp"), "w")); os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))


if __name__ == "__main__":
    main()
