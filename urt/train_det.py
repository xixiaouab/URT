"""COCO detection + instance segmentation with a frozen backbone, pre-block adapters, a simple feature pyramid built from
four intermediate layers, and torchvision's Mask R-CNN heads. Inputs are 1022x1022 (73x73 patches of 14) placed on a
1024x1024 canvas so that pyramid strides are exact (4/8/16/32/64). Multi-GPU through DDP (python -m torch.distributed.run).
--holdout N keeps N training images aside for model selection (--eval holdout); --eval val reports COCO val2017."""
import argparse, io, json, math, os, sys, time, zipfile
from collections import OrderedDict
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.models.detection import MaskRCNN
from .model import AdaptedModel

R = os.environ.get("URT_ROOT", "work")
ROOT = R + "/data/img/coco"
S, C = 1022, 1024                                     # image content size (multiple of 14) and canvas size


class Coco(Dataset):
    def __init__(self, coco, split, ids, train, smin=0.5, smax=1.5):
        self.coco, self.split, self.ids, self.train, self.smin, self.smax = coco, split, ids, train, smin, smax
        self.zf = None
        self.cat = {c: i + 1 for i, c in enumerate(sorted(coco.getCatIds()))}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]; info = self.coco.imgs[iid]
        if self.zf is None: self.zf = zipfile.ZipFile(f"{R}/data/raw/coco/{self.split}2017.zip")   # opened per worker; images are read straight from the zip
        im = Image.open(io.BytesIO(self.zf.read(f"{self.split}2017/{info['file_name']}"))).convert("RGB"); W, H = im.size
        if not self.train:
            s = S / max(W, H); nw, nh = max(1, round(W * s)), max(1, round(H * s))
            x = np.zeros((C, C, 3), np.uint8); x[:nh, :nw] = np.asarray(im.resize((nw, nh), Image.BILINEAR))
            return torch.from_numpy(x), torch.tensor([iid, H, W, nh, nw])
        anns = [a for a in self.coco.imgToAnns[iid] if not a.get("iscrowd", 0) and a["bbox"][2] > 1 and a["bbox"][3] > 1]
        s = S / max(W, H) * np.random.uniform(self.smin, self.smax)
        nw, nh = max(1, round(W * s)), max(1, round(H * s))
        t, l = np.random.randint(0, max(nh - S, 0) + 1), np.random.randint(0, max(nw - S, 0) + 1)
        ch, cw = min(S, nh), min(S, nw)
        img = np.asarray(im.resize((nw, nh), Image.BILINEAR))[t:t + ch, l:l + cw]
        ys = np.clip(((np.arange(ch) + t + 0.5) / nh * H).astype(np.int64), 0, H - 1)
        xs = np.clip(((np.arange(cw) + l + 0.5) / nw * W).astype(np.int64), 0, W - 1)
        m = np.stack([self.coco.annToMask(a) for a in anns])[:, ys][:, :, xs] if anns else np.zeros((0, ch, cw), np.uint8)
        lab = np.array([self.cat[a["category_id"]] for a in anns], np.int64)
        if np.random.rand() < 0.5: img, m = img[:, ::-1], m[:, :, ::-1]
        x = np.zeros((C, C, 3), np.uint8); x[:ch, :cw] = img
        M = np.zeros((len(m), C, C), np.uint8); M[:, :ch, :cw] = m
        boxes, keep = np.zeros((len(m), 4), np.float32), np.zeros(len(m), bool)
        for k in range(len(m)):
            r, c = np.where(M[k].any(1))[0], np.where(M[k].any(0))[0]
            if len(r) and len(c) and r[-1] - r[0] >= 2 and c[-1] - c[0] >= 2:
                boxes[k], keep[k] = (c[0], r[0], c[-1] + 1, r[-1] + 1), True
        return torch.from_numpy(x), {"boxes": torch.from_numpy(boxes[keep]), "labels": torch.from_numpy(lab[keep]), "masks": torch.from_numpy(M[keep])}


def collate(b):
    return torch.stack([x for x, _ in b]), [t for _, t in b]


def tap(net, x, take):
    """patch features (B, C, h, w) of the given blocks, after the final norm; timm ViT and EVA expose this under different names"""
    if hasattr(net, "get_intermediate_layers"): return net.get_intermediate_layers(x, n=take, reshape=True, norm=True)
    return net.forward_intermediates(x, indices=take, norm=True, output_fmt="NCHW", intermediates_only=True)


class Pyramid(nn.Module):
    def __init__(self, backbone, rank):
        super().__init__()
        self.body = AdaptedModel(backbone, 1, rank, image_size=S)
        self.body.head = nn.Identity()
        depth = len(self.body.net.blocks); self.take = [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        d, self.out_channels = self.body.net.embed_dim, 256
        gn = lambda: nn.GroupNorm(32, 256)
        self.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(d, 256, 1), gn()) for _ in range(4)])
        self.scale = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(256, 256, 2, 2), gn(), nn.GELU(), nn.ConvTranspose2d(256, 256, 2, 2)),
                                    nn.ConvTranspose2d(256, 256, 2, 2), nn.Identity(), nn.MaxPool2d(2)])
        self.out = nn.ModuleList([nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), gn()) for _ in range(4)])

    def train(self, mode=True):
        super().train(mode); self.body.net.eval(); return self

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = tap(self.body.net, x[:, :, :S, :S], self.take)
        o = OrderedDict()
        for i in range(4):
            y = self.scale[i](self.lat[i](f[i].float()))
            o[str(i)] = self.out[i](F.interpolate(y, size=C // (4 << i), mode="bilinear", align_corners=False))
        o["pool"] = F.max_pool2d(o["3"], 1, 2, 0)
        return o


@torch.no_grad()
def predict(det, ds, path, rank, world, bs=4):
    """Runs this rank's shard and writes COCO-format detections (boxes + RLE masks) to path."""
    import pycocotools.mask as mu
    det.eval(); res = []
    sub = torch.utils.data.Subset(ds, list(range(rank, len(ds), world)))
    for xb, meta in DataLoader(sub, batch_size=bs, num_workers=8):
        out = det([u.permute(2, 0, 1).float() / 255 for u in xb.cuda(non_blocking=True)])
        for o, (iid, H, W, nh, nw) in zip(out, meta.tolist()):
            if len(o["boxes"]) == 0: continue
            b = o["boxes"] * (W / nw); b[:, 0::2].clamp_(0, W); b[:, 1::2].clamp_(0, H)
            m = (F.interpolate(o["masks"][:, :, :nh, :nw], size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0.5)
            rle = mu.encode(np.asfortranarray(m.permute(1, 2, 0).cpu().numpy().astype(np.uint8)))
            b, sc, lb = b.cpu().tolist(), o["scores"].cpu().tolist(), o["labels"].cpu().tolist()
            for k in range(len(b)):
                res.append({"image_id": iid, "category_id": ds.inv[lb[k]], "score": sc[k], "bbox": [b[k][0], b[k][1], b[k][2] - b[k][0], b[k][3] - b[k][1]],
                            "segmentation": {"size": rle[k]["size"], "counts": rle[k]["counts"].decode("ascii")}})
    json.dump(res, open(path, "w"))


def score(coco, ids, paths):
    from pycocotools.cocoeval import COCOeval
    res = [d for p in paths for d in json.load(open(p))]
    if not res: return {"box": 0.0, "mask": 0.0}
    dt = coco.loadRes(res); out = {}
    for name, typ in (("box", "bbox"), ("mask", "segm")):
        e = COCOeval(coco, dt, typ); e.params.imgIds = list(ids); e.evaluate(); e.accumulate(); e.summarize()
        out[name] = 100.0 * float(e.stats[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--backbone", default="vit_giant_patch14_dinov2.lvd142m")
    p.add_argument("--rank", type=int, default=16); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=12); p.add_argument("--batch-size", type=int, default=2, help="per GPU")
    p.add_argument("--smin", type=float, default=0.5); p.add_argument("--smax", type=float, default=1.5)
    p.add_argument("--holdout", type=int, default=0); p.add_argument("--eval", nargs="*", default=["holdout"])
    p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=14); p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--eval-only", action="store_true"); p.add_argument("--limit", type=int, default=0, help="smoke test: use only this many training images")
    a = p.parse_args()
    rank, world = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))          # local GPU index; rank is global
    torch.cuda.set_device(local)
    if world > 1:
        try: dist.init_process_group("nccl")
        except Exception as e:
            print("nccl unavailable, using gloo:", e); dist.init_process_group("gloo")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")) and not a.eval_only: return
    torch.manual_seed(a.seed + rank); np.random.seed(a.seed + rank)
    from pycocotools.coco import COCO
    ctr = COCO(f"{ROOT}/annotations/instances_train2017.json")
    ids = sorted(i for i in ctr.imgs if any(not x.get("iscrowd", 0) for x in ctr.imgToAnns[i]))
    hold = sorted(np.random.RandomState(777).choice(ids, a.holdout, replace=False).tolist()) if a.holdout else []
    hs = set(hold); ids = [i for i in ids if i not in hs]
    if a.limit: ids = ids[:a.limit]
    pyr = Pyramid(a.backbone, a.rank)
    if a.no_adapter:
        for q in pyr.body.parameters(): q.requires_grad_(False)
    cfg = pyr.body.net.pretrained_cfg
    det = MaskRCNN(pyr, num_classes=81, min_size=C, max_size=C, image_mean=list(cfg["mean"]), image_std=list(cfg["std"]), _skip_resize=True).cuda()
    det.transform.size_divisible = 1
    names = {n for n, q in det.named_parameters() if q.requires_grad}
    state = lambda: {k: v for k, v in det.state_dict().items() if k in names}
    model = nn.parallel.DistributedDataParallel(det, device_ids=[local]) if world > 1 else det
    barrier = (lambda: dist.barrier()) if world > 1 else (lambda: None)

    def run_eval(tag):
        coco = ctr if tag == "holdout" else COCO(f"{ROOT}/annotations/instances_val2017.json")
        eids = hold if tag == "holdout" else sorted(coco.imgs)
        ds = Coco(coco, "train" if tag == "holdout" else "val", eids, False); ds.inv = {v: k for k, v in ds.cat.items()}
        predict(det, ds, os.path.join(a.out, f"dets_{tag}_{rank}.json"), rank, world); barrier()
        return score(coco, eids, [os.path.join(a.out, f"dets_{tag}_{r}.json") for r in range(world)]) if rank == 0 else None

    if a.eval_only:
        det.load_state_dict(torch.load(os.path.join(a.out, "last.pt"), map_location="cuda")["model"], strict=False)
        res = {e: run_eval(e) for e in a.eval}
        if rank == 0: json.dump(res, open(os.path.join(a.out, "eval.json"), "w")); print(res)
        return
    ds = Coco(ctr, "train", ids, True, a.smin, a.smax)
    sampler = DistributedSampler(ds, shuffle=True, seed=a.seed, drop_last=True) if world > 1 else None
    loader = DataLoader(ds, batch_size=a.batch_size, sampler=sampler, shuffle=sampler is None, num_workers=a.workers, drop_last=True, collate_fn=collate,
                        pin_memory=True, persistent_workers=True, worker_init_fn=lambda w: np.random.seed((a.seed * 1000 + rank * 100 + w + int(time.time())) % 2 ** 31))
    tr = [(n, q) for n, q in det.named_parameters() if q.requires_grad]
    decay = [q for n, q in tr if q.ndim >= 2 and "basis" not in n]; plain = [q for n, q in tr if not (q.ndim >= 2 and "basis" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
    total = int(a.epochs * len(loader)); warm = min(500, total // 10)
    sched = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    step, log, t0, run, parts = 0, [], time.time(), 0.0, {}
    ck = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cuda"); det.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"])
        step, log, t0 = c["step"], c["log"], time.time() - c["elapsed"]
    if rank == 0: print("train images", len(ids), "holdout", len(hold), "iters", total, "from", step, "trainable", sum(q.numel() for _, q in tr), flush=True)
    model.train(); ok = True
    while step < total and ok:
        if sampler is not None: sampler.set_epoch(step // len(loader))
        for xb, tg in loader:
            if step >= total: break
            for g in opt.param_groups: g["lr"] = a.lr * sched(step)
            imgs = [u.permute(2, 0, 1).float() / 255 for u in xb.cuda(non_blocking=True)]
            tg = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in tg]
            ld = model(imgs, tg); task = sum(ld.values())
            orth, depth = det.backbone.body.regularizers()
            loss = task + (0.0 if a.no_adapter else a.lam_orth * orth + a.lam_depth * depth)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([q for _, q in tr], 1.0); opt.step()
            step += 1; run += task.item()
            for k, v in ld.items(): parts[k] = parts.get(k, 0.0) + v.item()
            if not math.isfinite(run): ok = False; break
            if step % 100 == 0 and rank == 0:
                log.append({"iter": step, "loss": run / 100, "seconds": time.time() - t0, **{k: v / 100 for k, v in parts.items()}})
                open(os.path.join(a.out, "progress.txt"), "a").write("%d %.4f %.0f\n" % (step, run / 100, time.time() - t0))
            if step % 100 == 0: run, parts = 0.0, {}
            if step % 1000 == 0 and rank == 0:
                torch.save({"model": state(), "opt": opt.state_dict(), "step": step, "log": log, "elapsed": time.time() - t0}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    n_ad = 0 if a.no_adapter else det.backbone.body.adapter_params()
    nb = det.backbone.body.backbone_params
    result = {"args": vars(a), "log": log, "train_seconds": time.time() - t0, "finite": ok, "adapter_params": n_ad, "backbone_params": nb,
              "head_params": sum(q.numel() for n, q in tr if ".body." not in n), "params_pct": 100.0 * n_ad / nb, "gpus": world}
    if rank == 0: torch.save({"model": state(), "step": step}, os.path.join(a.out, "last.pt"))
    for e in a.eval:
        r = run_eval(e)
        if rank == 0: result[e] = r
    if rank == 0:
        result["total_seconds"] = time.time() - t0
        json.dump(result, open(os.path.join(a.out, "result.tmp"), "w")); os.replace(os.path.join(a.out, "result.tmp"), os.path.join(a.out, "result.json"))


if __name__ == "__main__":
    main()
