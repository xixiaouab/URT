"""ImageNet-1K 16-shot DG data: train manifest + eval caches (Resize256+CenterCrop224) for IN-val, IN-V2, IN-A, IN-R.
V2 and A are read straight from their tar archives (no small-file extraction)."""
import csv, io, os, sys, tarfile
from multiprocessing import Pool
import numpy as np
from PIL import Image
R = os.environ.get("URT_ROOT", "work"); C = R + "/cache"; IN = os.environ["IMAGENET_ROOT"]

def dec(src):
    im = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src).convert("RGB"); w, h = im.size; k = 256 / min(w, h)
    im = im.resize((max(256, round(w * k)), max(256, round(h * k))), Image.BICUBIC)
    w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.uint8)

def save(pool, name, srcs, labels):
    if os.path.exists(f"{C}/in1k_{name}_x.npy"): return
    x = np.stack(pool.map(dec, srcs, chunksize=32))
    np.save(f"{C}/in1k_{name}_x.npy", x); np.save(f"{C}/in1k_{name}_y.npy", np.array(labels)); print(name, x.shape, len(set(labels)), flush=True)

if __name__ == "__main__":
    wn = sorted(os.listdir(IN + "/train")); assert len(wn) == 1000; idx = {w: i for i, w in enumerate(wn)}
    if not os.path.exists(R + "/data/manifests/in1k.csv"):
        with open(R + "/data/manifests/in1k.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["path", "label", "split"]); n = 0
            for c in wn:
                for e in sorted(os.listdir(f"{IN}/train/{c}")):
                    w.writerow([f"{IN}/train/{c}/{e}", idx[c], "train"]); n += 1
        print("train images", n, flush=True)
    open(C + "/in1k_classes.txt", "w").write("1000")
    with Pool(int(sys.argv[1])) as pool:
        files = [(f"{IN}/val/{c}/{e}", idx[c]) for c in wn for e in sorted(os.listdir(f"{IN}/val/{c}"))]
        save(pool, "val", [p for p, _ in files], [l for _, l in files])
        rows = [r for r in csv.DictReader(open(R + "/data/manifests/inr.csv"))]
        save(pool, "r", [r["path"] for r in rows], [idx[r["path"].split("/")[-2]] for r in rows])
        tf = tarfile.open(R + "/data/raw/imagenetv2.tar.gz", "r:*"); ms = [m for m in tf if m.isfile() and m.name.lower().endswith((".jpeg", ".jpg", ".png"))]
        save(pool, "v2", [tf.extractfile(m).read() for m in ms], [int(m.name.split("/")[-2]) for m in ms])
        tf = tarfile.open(R + "/data/raw/imagenet-a.tar", "r:"); ms = [m for m in tf if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png"))]
        save(pool, "a", [tf.extractfile(m).read() for m in ms], [idx[m.name.split("/")[-2]] for m in ms])
