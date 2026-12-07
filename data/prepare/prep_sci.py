"""prep_sci.py: MedMNIST+ 224px npz -> cached arrays and manifests in the format train_aug.py reads (official train/val/test splits)."""
import os
import csv, sys
import numpy as np
R = os.environ.get("URT_ROOT", "work"); C = R + "/cache"; RAW = R + "/data/raw/sci"; MAN = R + "/data/manifests"
for task in sys.argv[1:]:
    z = np.load(f"{RAW}/{task}_224.npz"); rows = []
    for s in ("train", "val", "test"):
        x, y = z[s + "_images"], z[s + "_labels"].reshape(-1).astype(np.int64)
        if x.ndim == 3: x = np.repeat(x[..., None], 3, axis=-1)
        np.save(f"{C}/{task}_{s}_x.npy", x.astype(np.uint8)); np.save(f"{C}/{task}_{s}_y.npy", y)
        rows += [(f"npy:{C}/{task}_{s}_x.npy:{i}", int(y[i]), s) for i in range(len(y))] if s != "test" else []
        print(task, s, x.shape, "classes", len(set(y.tolist())), flush=True)
    open(f"{C}/{task}_classes.txt", "w").write(str(int(z["train_labels"].max()) + 1))
    with open(f"{MAN}/{task}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split"]); w.writerows(rows)
