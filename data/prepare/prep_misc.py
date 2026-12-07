"""Caches for CIFAR-100 (native 32x32 uint8) and ImageNet-R (224 resize, fixed 80/20 split as in L2P/DualPrompt)."""
import os, pickle, sys, tarfile, csv
import numpy as np
R = os.environ.get("URT_ROOT", "work"); D = R + "/data"; C = R + "/cache"
if not os.path.exists(C + "/cifar100_test_x.npy"):
    with tarfile.open(D + "/raw/cifar100.tar.gz") as t:
        for sp in ["train", "test"]:
            d = pickle.load(t.extractfile(f"cifar-100-python/{sp}"), encoding="bytes")
            x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8)
            np.save(f"{C}/cifar100_{sp}_x.npy", np.ascontiguousarray(x)); np.save(f"{C}/cifar100_{sp}_y.npy", np.array(d[b"fine_labels"]))
            print("cifar100", sp, x.shape)
    open(C + "/cifar100_classes.txt", "w").write("100")
root = D + "/img/imagenet-r"
if os.path.isdir(root) and not os.path.exists(D + "/manifests/inr.csv"):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    rng = np.random.RandomState(0); rows = []
    for i, c in enumerate(classes):
        files = sorted(os.listdir(os.path.join(root, c))); perm = rng.permutation(len(files)); k = int(round(0.8 * len(files)))
        rows += [(f"{root}/{c}/{files[j]}", i, "train" if n < k else "test") for n, j in enumerate(perm)]
    with open(D + "/manifests/inr.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split"]); w.writerows(rows)
    print("inr classes", len(classes), "images", len(rows))
