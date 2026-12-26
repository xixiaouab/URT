"""prep_mllm.py: training mix for vision-tower adaptation, written as 8 shards + one held-out file under data/mllm/mix.
Sources: TextVQA train, DocVQA train, and yes/no object-presence questions built from COCO train2017 annotations
(every image that appears in POPE is excluded). Held-out samples (300 per source) are used only for model selection."""
import glob, json, os, pickle, random, sys, zipfile
import pyarrow.parquet as pq
R = os.environ.get("URT_ROOT", "work"); D = R + "/data/mllm"; NT, NH = 6000, 300
SUF = "\nAnswer the question using a single word or phrase."
rng = random.Random(0); out = []

def sample(pattern, cols):
    fs = sorted(glob.glob(f"{D}/{pattern}")); n = [pq.ParquetFile(f).metadata.num_rows for f in fs]
    pick = sorted(rng.sample(range(sum(n)), NT + NH)); rows, base, k = [], 0, 0
    for f, m in zip(fs, n):
        want = [i - base for i in pick if base <= i < base + m]; base += m
        if want:                                    # read row group by row group (a whole-file take overflows on large image columns)
            pf = pq.ParquetFile(f); g0, ws = 0, set(want)
            for g in range(pf.metadata.num_row_groups):
                k = pf.metadata.row_group(g).num_rows; loc = [i - g0 for i in range(g0, g0 + k) if i in ws]; g0 += k
                if loc: t = pf.read_row_group(g, columns=cols).to_pylist(); rows += [t[i] for i in loc]
        print(pattern, f.split("/")[-1], len(rows), flush=True)
    rng.shuffle(rows); return rows

for r in sample("textvqa/data/train-*", ["question", "answers", "image"]):
    a = max(set(r["answers"]), key=r["answers"].count)
    out.append({"src": "textvqa", "image": r["image"]["bytes"], "q": r["question"].capitalize() + SUF, "a": a, "answers": r["answers"]})
for r in sample("DocVQA/DocVQA/train-*", ["question", "answers", "image"]):
    out.append({"src": "docvqa", "image": r["image"]["bytes"], "q": r["question"] + SUF, "a": r["answers"][0], "answers": r["answers"]})
pope = {int(s.split("_")[-1]) for f in glob.glob(f"{D}/POPE/Full/*.parquet") for s in pq.read_table(f, columns=["image_source"]).column(0).to_pylist()}
ann = json.load(open(R + "/data/img/coco/annotations/instances_train2017.json"))
name = {c["id"]: c["name"] for c in ann["categories"]}; per, freq, co = {}, {}, {}
for x in ann["annotations"]: per.setdefault(x["image_id"], set()).add(x["category_id"])
for s in per.values():
    for c in s:
        freq[c] = freq.get(c, 0) + 1
        for d in s:
            if d != c: co.setdefault(c, {}); co[c][d] = co[c].get(d, 0) + 1
top = sorted(freq, key=freq.get, reverse=True)
files = {im["id"]: im["file_name"] for im in ann["images"]}
ids = [i for i in sorted(per) if i not in pope]; print("coco images", len(per), "after removing POPE images", len(ids), "pope images", len(pope), flush=True)
z = zipfile.ZipFile(R + "/data/raw/coco/train2017.zip"); coco = []
for k, i in enumerate(rng.sample(ids, (NT + NH) // 2)):
    have = sorted(per[i]); pos = rng.choice(have); absent = [c for c in name if c not in per[i]]
    if k % 3 == 0: neg = rng.choice(absent)                                             # random
    elif k % 3 == 1: neg = [c for c in top if c not in per[i]][0]                        # most frequent absent category
    else:                                                                               # most co-occurring absent category
        cand = sorted(((co.get(pos, {}).get(c, 0), c) for c in absent), reverse=True); neg = cand[0][1]
    img = z.read("train2017/" + files[i])
    for c, a in ((pos, "yes"), (neg, "no")):
        coco.append({"src": "coco", "image": img, "q": f"Is there a {name[c]} in the image?" + SUF, "a": a, "answers": [a]})
rng.shuffle(coco); out += coco
import os; os.makedirs(D + "/mix", exist_ok=True)
held = [r for s in ("textvqa", "docvqa", "coco") for r in [x for x in out if x["src"] == s][:NH]]
hid = {id(r) for r in held}; train = [r for r in out if id(r) not in hid]; rng.shuffle(train)
pickle.dump(held, open(D + "/mix/held.pkl", "wb"))
for k in range(8): pickle.dump(train[k::8], open(f"{D}/mix/train_{k}.pkl", "wb"))
print("train", len(train), "held", len(held), "PREP_MLLM_DONE")
