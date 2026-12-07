"""prep_new.py NPROC SECTION...: caches / manifests for ImageNet-Sketch, Waterbirds, UCF101 (middle frames), DomainNet-real.
Eval images use Resize(256) + CenterCrop(224), the same as the other cached eval splits."""
import csv, io, os, subprocess, sys, tarfile, zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image
R = os.environ.get("URT_ROOT", "work"); C = R + "/cache"; RAW = R + "/data/raw"; IMG = R + "/data/img"; MAN = R + "/data/manifests"
IN = os.environ["IMAGENET_ROOT"]
_Z = {}

def dec(src):
    if isinstance(src, tuple):                       # (zip path, member name)
        if src[0] not in _Z: _Z[src[0]] = zipfile.ZipFile(src[0])
        src = io.BytesIO(_Z[src[0]].read(src[1]))
    im = Image.open(src).convert("RGB"); w, h = im.size; k = 256 / min(w, h)
    im = im.resize((max(256, round(w * k)), max(256, round(h * k))), Image.BICUBIC)
    w, h = im.size; l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.uint8)

def save(pool, task, name, srcs, labels, groups=None):
    x = np.stack(pool.map(dec, srcs, chunksize=64))
    np.save(f"{C}/{task}_{name}_x.npy", x); np.save(f"{C}/{task}_{name}_y.npy", np.array(labels))
    if groups is not None: np.save(f"{C}/{task}_{name}_g.npy", np.array(groups))
    print(task, name, x.shape, "classes", len(set(labels)), flush=True)

def midframe(job):
    import av
    src, dst = job
    if os.path.exists(dst): return 1
    try:
        with av.open(src) as c:
            fr = [f for f in c.decode(video=0)]
        os.makedirs(os.path.dirname(dst), exist_ok=True); fr[len(fr) // 2].to_image().save(dst, quality=95); return 1
    except Exception as e:
        print("FAIL", src, repr(e)[:100], flush=True); return 0

def sketch(pool):
    wn = sorted(os.listdir(IN + "/train")); idx = {w: i for i, w in enumerate(wn)}
    z = RAW + "/imagenet-sketch.zip"; ms = [m for m in zipfile.ZipFile(z).namelist() if m.lower().endswith((".jpeg", ".jpg", ".png"))]
    save(pool, "in1k", "sketch", [(z, m) for m in ms], [idx[m.split("/")[-2]] for m in ms])

def waterbirds(pool):
    d = IMG + "/waterbirds"
    if not os.path.isdir(d):
        os.makedirs(d); tarfile.open(RAW + "/waterbirds_v1.0.tar.gz").extractall(d)
    meta = [p for p, _, fs in os.walk(d) if "metadata.csv" in fs][0]
    rows = list(csv.DictReader(open(meta + "/metadata.csv"))); names = {"0": "train", "1": "val", "2": "test"}
    with open(MAN + "/waterbirds.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split", "group"])
        for r in rows: w.writerow([f"{meta}/{r['img_filename']}", r["y"], names[r["split"]], 2 * int(r["y"]) + int(r["place"])])
    open(C + "/waterbirds_classes.txt", "w").write("2")
    for s in ("val", "test"):
        q = [r for r in rows if names[r["split"]] == s]
        save(pool, "waterbirds", s, [f"{meta}/{r['img_filename']}" for r in q], [int(r["y"]) for r in q], [2 * int(r["y"]) + int(r["place"]) for r in q])
    print("waterbirds train", sum(names[r["split"]] == "train" for r in rows), flush=True)

def ucf(pool):
    avi = IMG + "/ucf101_avi"
    if not os.path.isdir(avi):
        os.makedirs(avi); subprocess.run([os.path.dirname(sys.executable) + "/unrar", "x", "-idq", RAW + "/UCF101.rar", avi + "/"], check=True)
    z = zipfile.ZipFile(RAW + "/ucf101_splits.zip"); rd = lambda n: [l.split()[0] for l in z.read([m for m in z.namelist() if m.endswith(n)][0]).decode().split("\n") if l.strip()]
    cls = {l.split()[1]: int(l.split()[0]) - 1 for l in z.read([m for m in z.namelist() if m.endswith("classInd.txt")][0]).decode().split("\n") if l.strip()}
    root = [p for p, ds, _ in os.walk(avi) if "ApplyEyeMakeup" in ds][0]; out = IMG + "/ucf101"
    sp = {"train": rd("trainlist01.txt"), "test": rd("testlist01.txt")}
    ok = pool.map(midframe, [(f"{root}/{v}", f"{out}/{v[:-4]}.jpg") for s in sp for v in sp[s]], chunksize=8); print("ucf frames", sum(ok), "of", len(ok), flush=True)
    with open(MAN + "/ucf101.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split"])
        for s in sp:
            for v in sp[s]: w.writerow([f"{out}/{v[:-4]}.jpg", cls[v.split("/")[0]], s])
    open(C + "/ucf101_classes.txt", "w").write("101")
    save(pool, "ucf101", "test", [f"{out}/{v[:-4]}.jpg" for v in sp["test"]], [cls[v.split("/")[0]] for v in sp["test"]])

def domainnet(pool):
    z = RAW + "/domainnet/real.zip"
    for s in ("train", "test"):
        q = [l.split() for l in open(f"{RAW}/domainnet/real_{s}.txt") if l.strip()]
        save(pool, "domainnet", s, [(z, p) for p, _ in q], [int(c) for _, c in q])
    open(C + "/domainnet_classes.txt", "w").write("345")

if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as pool:
        for s in sys.argv[2:]: globals()[s](pool)
