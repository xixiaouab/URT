"""prep_ms.py: EuroSAT all-bands zip + torchgeo split lists -> cache/eurosatms_{train,val,test}_{x,y}.npy (uint16, N x 13 x 64 x 64)."""
import os
import io, zipfile
import numpy as np, tifffile
R = os.environ.get("URT_ROOT", "work"); RAW = R + "/data/raw/sci"; C = R + "/cache"
z = zipfile.ZipFile(RAW + "/EuroSATallBands.zip"); mem = {m.split("/")[-1][:-4]: m for m in z.namelist() if m.endswith(".tif")}
classes = sorted({k.rsplit("_", 1)[0] for k in mem}); print(len(mem), classes, flush=True)
for s in ("train", "val", "test"):
    names = [l.strip().rsplit(".", 1)[0] for l in open(f"{RAW}/eurosat-{s}.txt") if l.strip()]
    x = np.stack([tifffile.imread(io.BytesIO(z.read(mem[n]))).transpose(2, 0, 1) for n in names]).astype(np.uint16)
    y = np.array([classes.index(n.rsplit("_", 1)[0]) for n in names])
    np.save(f"{C}/eurosatms_{s}_x.npy", x); np.save(f"{C}/eurosatms_{s}_y.npy", y); print(s, x.shape, x.dtype, np.bincount(y), flush=True)
