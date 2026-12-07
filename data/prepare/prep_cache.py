"""prep_cache.py MANIFEST ROOT OUT NAME [--splits train:train800 val:val]: decode + bicubic-resize to 224x224 uint8."""
import argparse, csv, os
from multiprocessing import Pool
import numpy as np
from PIL import Image


MODE = "resize"


def load(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if MODE == "crop":                     # Resize(256) + CenterCrop(224)
            w, h = im.size; s = 256 / min(w, h)
            im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
            w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
            im = im.crop((l, t, l + 224, t + 224))
        else:
            im = im.resize((224, 224), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def init(mode):
    global MODE
    MODE = mode


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest"); p.add_argument("root"); p.add_argument("out"); p.add_argument("name")
    p.add_argument("--splits", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=16); p.add_argument("--mode", default="resize")
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.manifest)))
    os.makedirs(a.out, exist_ok=True)
    classes = max(int(r["label"]) for r in rows) + 1
    for spec in a.splits:
        src, dst = spec.split(":")
        target = os.path.join(a.out, f"{a.name}_{dst}_x.npy")
        if os.path.exists(target):
            continue
        sel = [r for r in rows if r["split"] == src]
        with Pool(a.workers, initializer=init, initargs=(a.mode,)) as pool:
            x = np.stack(pool.map(load, [os.path.join(a.root, r["path"]) for r in sel], chunksize=64))
        np.save(os.path.join(a.out, f"{a.name}_{dst}_y.npy"), np.array([int(r["label"]) for r in sel]))
        np.save(target + ".tmp.npy", x); os.replace(target + ".tmp.npy", target)
        print(a.name, dst, x.shape, flush=True)
    with open(os.path.join(a.out, f"{a.name}_classes.txt"), "w") as f:
        f.write(str(classes))
