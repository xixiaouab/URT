"""Food-101 straight from the tar.gz (avoids extracting 101k small files).
Writes: fs_food_test (Resize256+CenterCrop224), food_train (256x256 center crop, for GPU RandomResizedCrop),
and a fixed random pool of 40 training JPEGs per class as files for the few-shot runs."""
import io, os, tarfile, csv
from multiprocessing import Pool
import numpy as np
from PIL import Image
R = os.environ.get("URT_ROOT", "work"); C = R + "/cache"; POOL = R + "/data/img/food_pool"

def dec(job):
    data, size = job
    im = Image.open(io.BytesIO(data)).convert("RGB"); w, h = im.size; k = 256 / min(w, h)
    im = im.resize((max(256, round(w * k)), max(256, round(h * k))), Image.BICUBIC)
    w, h = im.size; l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)

if __name__ == "__main__":
    tf = tarfile.open(R + "/data/raw/food101.tar.gz", "r|gz")
    meta, imgs = {}, {}
    for m in tf:
        if m.name.startswith("food-101/meta/") and m.name.endswith(".txt"):
            meta[os.path.basename(m.name)] = tf.extractfile(m).read().decode().split()
        elif m.name.endswith(".jpg"):
            imgs[m.name[len("food-101/images/"):-4]] = tf.extractfile(m).read()
    classes = meta["classes.txt"]; print("images", len(imgs), "classes", len(classes), flush=True)
    lab = lambda n: classes.index(n.split("/")[0])
    with Pool(40) as pool:
        te = meta["test.txt"]; x = np.stack(pool.map(dec, [(imgs[n], 224) for n in te], chunksize=64))
        np.save(C + "/fs_food_test_x.npy", x); np.save(C + "/fs_food_test_y.npy", np.array([lab(n) for n in te])); print("test", x.shape, flush=True)
        tr = meta["train.txt"]; x = np.stack(pool.map(dec, [(imgs[n], 256) for n in tr], chunksize=64))
        np.save(C + "/food_train_x.npy", x); np.save(C + "/food_train_y.npy", np.array([lab(n) for n in tr])); print("train", x.shape, flush=True)
    for s in "xy":
        if not os.path.lexists(f"{C}/food_test_{s}.npy"): os.symlink(f"{C}/fs_food_test_{s}.npy", f"{C}/food_test_{s}.npy")
    for n in ["fs_food", "food"]: open(f"{C}/{n}_classes.txt", "w").write("101")
    rng = np.random.RandomState(0); by = {}
    for n in tr: by.setdefault(lab(n), []).append(n)
    rows = []
    for c in sorted(by):
        for n in [by[c][i] for i in rng.permutation(len(by[c]))[:40]]:
            p = f"{POOL}/{n}.jpg"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(imgs[n]); rows.append((p, c, "train"))
    os.makedirs(R + "/data/manifests", exist_ok=True)
    with open(R + "/data/manifests/fs_food.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split"]); w.writerows(rows)
    print("pool", len(rows))
