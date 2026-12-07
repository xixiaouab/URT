"""prep_mllm2.py: second training mix (data/mllm/mix2) = the first mix + multiple-choice questions from A-OKVQA train
(6000 for training, 300 held out), so that the adapted tower also sees option-letter answers. Every A-OKVQA image that
appears in POPE is excluded (image ids come from the official annotation file)."""
import glob, json, os, pickle, random, sys
import pyarrow.parquet as pq
D = os.environ.get("URT_ROOT", "work") + "/data/mllm"; NT, NH = 6000, 300; rng = random.Random(1)
SUF = "\nAnswer with the option's letter from the given choices directly."
qid2img = {x["question_id"]: x["image_id"] for x in json.load(open(D + "/A-OKVQA/aokvqa_v1p0_train.json"))}
pope = {int(s.split("_")[-1]) for f in glob.glob(f"{D}/POPE/Full/*.parquet") for s in pq.read_table(f, columns=["image_source"]).column(0).to_pylist()}
rows = []
for f in sorted(glob.glob(D + "/A-OKVQA/data/train-*")):
    pf = pq.ParquetFile(f)
    for g in range(pf.metadata.num_row_groups):
        for r in pf.read_row_group(g).to_pylist():
            if qid2img[r["question_id"]] in pope or len(r["choices"]) != 4: continue
            order = list(range(4)); rng.shuffle(order)                     # shuffle options so the answer letter is uniform
            q = r["question"] + "\n" + "\n".join(f"{'ABCD'[k]}. {r['choices'][j]}" for k, j in enumerate(order)) + SUF
            a = "ABCD"[order.index(r["correct_choice_idx"])]
            rows.append({"src": "aokvqa", "image": r["image"]["bytes"], "q": q, "a": a, "answers": [a]})
    print(f.split("/")[-1], len(rows), flush=True)
rng.shuffle(rows); rows = rows[:NT + NH]; new_held, new_train = rows[:NH], rows[NH:]
os.makedirs(D + "/mix2", exist_ok=True)
pickle.dump(pickle.load(open(D + "/mix/held.pkl", "rb")) + new_held, open(D + "/mix2/held.pkl", "wb"))
for k in range(8):
    t = pickle.load(open(f"{D}/mix/train_{k}.pkl", "rb")) + new_train[k::8]; rng.shuffle(t)
    pickle.dump(t, open(f"{D}/mix2/train_{k}.pkl", "wb")); print("shard", k, len(t), flush=True)
print("letters", {c: sum(r["a"] == c for r in rows) for c in "ABCD"}, "PREP_MLLM2_DONE")
