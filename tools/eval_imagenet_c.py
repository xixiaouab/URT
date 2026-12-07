"""eval_imagenet_c.py TAR OUT.json RUNDIR...: ImageNet-C top-1 error per (corruption, severity), streamed from one tar, for several saved models."""
import io, json, os, sys, tarfile
from multiprocessing import Pool
import numpy as np, torch, timm
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from urt.model import AdaptedModel
IN = os.environ["IMAGENET_ROOT"]

def dec(b):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if im.size != (224, 224): im = im.resize((224, 224), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)

def main():
    tar, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    idx = {w: i for i, w in enumerate(sorted(os.listdir(IN + "/train")))}
    models = []
    for r in runs:
        a = json.load(open(r + "/result.json"))["args"] if os.path.exists(r + "/result.json") else None
        if a is None: raise SystemExit("no result.json in " + r)
        m = AdaptedModel(a["backbone"], 1000, a["rank"]).cuda()
        f = r + "/last.pt" if os.path.exists(r + "/last.pt") else r + "/ckpt.pt"
        st = torch.load(f, map_location="cuda"); st = st.get("model", st)
        miss, unexp = m.load_state_dict(st, strict=False); assert not unexp and all(k.startswith("net.") for k in miss), (unexp, miss[:5])
        models.append(m.eval())
    cfg = timm.data.resolve_data_config({}, model=models[0].net)
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1) * 255; std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1) * 255
    hit, cnt = {}, {}
    def flush(buf, pool):
        x = torch.from_numpy(np.stack(pool.map(dec, [b for _, _, b in buf], chunksize=16))).cuda()
        y = torch.tensor([l for _, l, _ in buf], device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ok = [(m((x.permute(0, 3, 1, 2).float() - mean) / std).float().argmax(1) == y).cpu().numpy() for m in models]
        for j, (k, _, _) in enumerate(buf):
            cnt[k] = cnt.get(k, 0) + 1
            h = hit.setdefault(k, [0] * len(models))
            for i in range(len(models)): h[i] += int(ok[i][j])
    with Pool(24) as pool, tarfile.open(tar, "r|*") as tf:
        buf = []
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith((".jpeg", ".jpg", ".png")): continue
            p = m.name.split("/"); buf.append((p[-4] + "/" + p[-3], idx[p[-2]], tf.extractfile(m).read()))
            if len(buf) == 1024: flush(buf, pool); buf = []
        if buf: flush(buf, pool)
    json.dump({"runs": runs, "n": cnt, "err": {k: [100.0 * (1 - h / cnt[k]) for h in hit[k]] for k in hit}}, open(out, "w"), indent=1)
    print(out, {k: cnt[k] for k in sorted(cnt)})

if __name__ == "__main__":
    main()
