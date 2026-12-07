"""Build few-shot manifests (absolute paths; split train = official train+val pool, test = official test)."""
import csv, os
R = os.environ.get("URT_ROOT", "work") + "/data"; P = os.environ["FGVC_ROOT"]
os.makedirs(R + "/manifests", exist_ok=True)
def write(name, rows):
    with open(f"{R}/manifests/fs_{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split"]); w.writerows(rows)
    labs = {r[1] for r in rows}
    print(name, "classes", len(labs), "train", sum(r[2] == "train" for r in rows), "test", sum(r[2] == "test" for r in rows),
          "missing", sum(not os.path.exists(r[0]) for r in rows[::50]))
rows = []
for sp, fn in [("train", "trainval.txt"), ("test", "test.txt")]:
    for line in open(f"{R}/img/pets/annotations/{fn}"):
        n, c = line.split()[:2]; rows.append((f"{R}/img/pets/images/{n}.jpg", int(c) - 1, sp))
write("pets", rows)
A = f"{R}/img/aircraft/fgvc-aircraft-2013b/data"
cls = [l.rstrip("\n") for l in open(f"{A}/variants.txt")]; rows = []
for sp, fn in [("train", "images_variant_trainval.txt"), ("test", "images_variant_test.txt")]:
    for line in open(f"{A}/{fn}"):
        n, c = line.rstrip("\n").split(" ", 1); rows.append((f"{A}/images/{n}.jpg", cls.index(c), sp))
write("aircraft", rows)
for d in ["flowers", "cars"]:
    rows = [(f"{P}/images/{r['path']}", int(r["label"]), "test" if r["split"] == "test" else "train") for r in csv.DictReader(open(f"{P}/manifests/{d}.csv"))]
    write(d, rows)
