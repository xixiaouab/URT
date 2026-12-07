"""Training from image files with RandomResizedCrop + horizontal flip (FGVC / few-shot / full-data protocols)."""
import argparse, csv, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from .model import AdaptedModel
from .train import load_split, evaluate


class Files(Dataset):
    def __init__(self, rows, root):
        self.rows, self.root = rows, root
        self.tf = T.Compose([T.RandomResizedCrop(224, interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        with opener(os.path.join(self.root, path)) as im:
            x = np.asarray(self.tf(im.convert("RGB")), dtype=np.uint8)
        return torch.from_numpy(x.copy()), label


_NPY = {}
def opener(path):                              # "npy:/file.npy:17" reads image 17 of a cached uint8 array instead of a file
    if "npy:" in path:
        f, i = path[path.index("npy:") + 4:].rsplit(":", 1)
        if f not in _NPY: _NPY[f] = np.load(f, mmap_mode="r")
        return Image.fromarray(np.asarray(_NPY[f][int(i)]))
    return Image.open(path)


def center(path):                              # Resize(256) + CenterCrop(224), same as the cached eval splits
    with opener(path) as im:
        im = im.convert("RGB"); w, h = im.size; k = 256 / min(w, h)
        im = im.resize((max(256, round(w * k)), max(256, round(h * k))), Image.BICUBIC)
        w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
        return np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest"); p.add_argument("--root", default="/")          # training images; not needed with --load
    p.add_argument("--cache", required=True); p.add_argument("--task", required=True)
    p.add_argument("--train-split", default="train"); p.add_argument("--eval-splits", nargs="*", default=["val"])
    p.add_argument("--backbone", default="vit_base_patch16_224.orig_in21k"); p.add_argument("--checkpoint", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup", type=int, default=10); p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=7)
    p.add_argument("--save", action="store_true"); p.add_argument("--load", default=None)   # write / evaluate OUT/last.pt
    p.add_argument("--shots", type=int, default=0); p.add_argument("--val-shots", type=int, default=0)
    p.add_argument("--holdout", type=int, default=0); p.add_argument("--resume", action="store_true")
    p.add_argument("--variant", default="")
    a = p.parse_args()
    os.environ["URT_VARIANT"] = a.variant
    if os.path.exists(os.path.join(a.out, "result.json")):
        return
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda"
    splits = a.train_split.split("+")
    rows = [] if a.load else [(r["path"], int(r["label"])) for r in csv.DictReader(open(a.manifest)) if r["split"] in splits]
    held = []
    if a.shots:                                # k-shot subset; next val-shots images per class are held out for selection
        rng, by = np.random.RandomState(1000 + a.seed), {}
        for r in sorted(rows):
            by.setdefault(r[1], []).append(r)
        rows = []
        for c in sorted(by):
            perm = [by[c][i] for i in rng.permutation(len(by[c]))]
            rows += perm[:a.shots]; held += perm[a.shots:a.shots + a.val_shots]
    if a.holdout:                              # fixed per-class hold-out from the training split (selection only), same for every seed
        rng, by = np.random.RandomState(777), {}
        for r in sorted(rows):
            by.setdefault(r[1], []).append(r)
        rows = []
        for c in sorted(by):
            perm = [by[c][i] for i in rng.permutation(len(by[c]))]
            held += perm[:a.holdout]; rows += perm[a.holdout:]
    num_classes = int(open(os.path.join(a.cache, f"{a.task}_classes.txt")).read())
    model = AdaptedModel(a.backbone, num_classes, a.rank, a.checkpoint, 224 if "dinov2" in a.backbone else None).to(device)
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=device), strict=False); a.epochs = 0
    cfg = timm.data.resolve_data_config({}, model=model.net)
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1) * 255
    normalize = lambda u8: (u8.permute(0, 3, 1, 2).float() - mean) / std
    g = torch.Generator(); g.manual_seed(a.seed)
    loader = [] if a.load else DataLoader(Files(rows, a.root), batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                                          persistent_workers=True, generator=g, pin_memory=True, drop_last=False,
                                          worker_init_fn=lambda w: (np.random.seed(a.seed * 1000 + w), torch.manual_seed(a.seed * 1000 + w)))
    decay = [q for n, q in model.named_parameters() if q.requires_grad and q.ndim == 2 and "basis" not in n]
    plain = [q for n, q in model.named_parameters() if q.requires_grad and not (q.ndim == 2 and "basis" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
    steps_per_epoch = len(loader)
    total, warm = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch
    schedule = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    log, step, t0, tot, start = [], 0, time.time(), 0.0, 0
    ck = os.path.join(a.out, "ckpt.pt")
    trainable = lambda: {k: v for k, v in model.state_dict().items() if not k.startswith("net.") or ".adapter." in k}
    if a.resume and os.path.exists(ck):
        c = torch.load(ck, map_location=device)
        model.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"])
        log, step, start, t0 = c["log"], c["step"], c["epoch"], time.time() - c["elapsed"]
    for epoch in range(start, a.epochs):
        model.train(); tot = 0.0
        for xb, yb in loader:
            xb, yb = normalize(xb.to(device, non_blocking=True)), yb.to(device)
            for group in opt.param_groups:
                group["lr"] = a.lr * schedule(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                task = F.cross_entropy(model(xb), yb)
            orth, depth = model.regularizers()
            loss = task.float() + a.lam_orth * orth + a.lam_depth * depth
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            step += 1; tot += task.item() * len(yb)
        if not math.isfinite(tot):
            break
        if (epoch + 1) % 10 == 0 or epoch + 1 == a.epochs:
            log.append({"epoch": epoch + 1, "loss": tot / len(rows), "seconds": time.time() - t0})
        if a.resume:
            torch.save({"model": trainable(), "opt": opt.state_dict(), "log": log, "step": step, "epoch": epoch + 1,
                        "elapsed": time.time() - t0}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
            open(os.path.join(a.out, "progress.txt"), "a").write("%d %.4f %.0f\n" % (epoch + 1, tot / len(rows), time.time() - t0))
    result = {"args": vars(a), "log": log, "train_seconds": time.time() - t0, "finite": math.isfinite(tot),
              "adapter_params": model.adapter_params(), "backbone_params": model.backbone_params,
              "params_pct": 100.0 * model.adapter_params() / model.backbone_params,
              "gamma": [m.gamma.item() for m in model.adapters]}
    for split in a.eval_splits:
        if split == "fsval":
            x = np.stack([center(os.path.join(a.root, q)) for q, _ in held])
            y = torch.tensor([c for _, c in held])
        else:
            x, y = load_split(a.cache, a.task, split)
        present = torch.unique(torch.as_tensor(y))
        if len(present) < num_classes:         # eval sets covering a class subset (IN-R / IN-A): restrict logits to those classes
            keep = torch.full((num_classes,), float("-inf"), device=device); keep[present.to(device)] = 0
            model.eval(); hit = 0
            with torch.no_grad():
                for i in range(0, len(y), 512):
                    xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 512])).to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(normalize(xb))
                    hit += ((lg.float() + keep).argmax(1).cpu() == torch.as_tensor(y[i:i + 512])).sum().item()
            result[split] = 100.0 * hit / len(y)
        else:
            result[split] = evaluate(model, x, y, normalize, device)
            gf = os.path.join(a.cache, f"{a.task}_{split}_g.npy")
            if os.path.exists(gf):                 # worst-group accuracy (Waterbirds)
                gr, pred = np.load(gf), []
                model.eval()
                with torch.no_grad():
                    for i in range(0, len(y), 512):
                        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 512])).to(device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred.append(model(normalize(xb)).float().argmax(1).cpu())
                ok = (torch.cat(pred) == torch.as_tensor(y)).numpy()
                result[split + "_groups"] = [100.0 * float(ok[gr == k].mean()) for k in sorted(set(gr.tolist()))]
                result[split + "_wg"] = min(result[split + "_groups"])
    result["total_seconds"] = time.time() - t0
    if a.save:
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("net.") or ".adapter." in k}
        torch.save(state, os.path.join(a.out, "last.pt"))
    json.dump(result, open(os.path.join(a.out, "result.tmp"), "w"))
    os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))


if __name__ == "__main__":
    main()
