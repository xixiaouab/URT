"""Reproduce the reported results from the released checkpoints.

    python reproduce.py list                 # what can be reproduced
    python reproduce.py vtab_vit_b16         # one group (see `list`)
    python reproduce.py fgvc fewshot --gpus 4

For every checkpoint of a group this script evaluates the saved adapter on the benchmark's test split and compares the
number with the one recorded when the checkpoint was trained. Nothing is trained and no hyper-parameter is chosen here.

Checkpoints are read from $URT_ROOT/checkpoints/<group>/. A group that is not there yet is downloaded from the release
page of the repository (one archive per group; see README, "Checkpoints"). Data and caches are read from $URT_ROOT.
Outputs go to $URT_ROOT/repro/. Finished evaluations are reused; delete that folder to start over.
"""
import argparse, collections, json, os, shutil, statistics as st, subprocess, sys, tarfile, time, urllib.request

RELEASE = os.environ.get("URT_RELEASE", "https://github.com/xixiaouab/URT/releases/download/checkpoints-v1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("URT_ROOT", "work"))
NAT = "cifar caltech101 dtd oxford_flowers102 oxford_iiit_pet svhn sun397".split()
SPEC = "patch_camelyon eurosat resisc45 diabetic_retinopathy".split()
STR = "clevr_count clevr_dist dmlab dsprites_loc dsprites_ori kitti smallnorb_azi smallnorb_ele".split()
MULTI_GPU = ("urt.train_det", "urt.mllm")                   # evaluation of these modules can be spread over several GPUs


def lookup(d, dotted):
    for k in dotted.split("."):
        d = d[k] if isinstance(d, dict) and k in d else None
    return d


def command(e, out, gpus):
    args = [a.replace("{root}", ROOT) for a in e["args"]]
    head = [sys.executable, "-m", e["module"]]
    if gpus > 1 and e["module"] in MULTI_GPU:
        head = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={gpus}", "-m", e["module"]]
    if e["mode"] == "load":
        return head + args + ["--load", os.path.join(ROOT, "checkpoints", e["ckpt"]), "--out", out]
    link = os.path.join(out, "last.pt")                      # dense / multimodal trainers evaluate OUT/last.pt
    if not os.path.exists(link):
        os.symlink(os.path.join(ROOT, "checkpoints", e["ckpt"]), link)
    return head + args + ["--out", out]


def fetch(group):
    """download and unpack the checkpoint archive of one group into $URT_ROOT/checkpoints/"""
    dst = os.path.join(ROOT, "checkpoints"); os.makedirs(dst, exist_ok=True)
    url, tmp = f"{RELEASE}/{group}.tar", os.path.join(dst, group + ".tar.part")
    print(f"downloading {url}", flush=True)
    try:
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f: shutil.copyfileobj(r, f, 1 << 20)
        with tarfile.open(tmp) as t:
            t.extractall(dst, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dst)
    except Exception as err:
        sys.exit(f"could not download {url} ({err}); fetch {group}.tar from the release page by hand and unpack it in {dst}")
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def evaluate(entries, gpus):
    """run the missing evaluations: single-GPU ones side by side on the available GPUs, multi-GPU ones one after another"""
    todo = []
    for e in entries:
        out = os.path.join(ROOT, "repro", e["id"]); os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, e["result"])): continue
        if not os.path.exists(os.path.join(ROOT, "checkpoints", e["ckpt"])): fetch(e["group"])
        if not os.path.exists(os.path.join(ROOT, "checkpoints", e["ckpt"])): sys.exit(f"the '{e['group']}' archive does not contain {e['ckpt']}")
        todo.append((e, out))

    def launch(e, out, gpu):
        env = dict(os.environ, URT_ROOT=ROOT, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
        if gpu is not None and gpus > 1: env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = open(os.path.join(out, "log.txt"), "w")
        return subprocess.Popen(command(e, out, gpus if gpu is None else 1), cwd=HERE, env=env, stdout=log, stderr=log), e, out, log

    def finish(proc, e, out, log):
        log.close(); ok = proc.returncode == 0 and os.path.exists(os.path.join(out, e["result"]))
        print(("done   " if ok else "FAILED ") + e["id"] + ("" if ok else f"   (see {os.path.join(out, 'log.txt')})"), flush=True)

    wide = [x for x in todo if x[0]["module"] in MULTI_GPU and gpus > 1]; pending = [x for x in todo if x not in wide]
    slots = {g: None for g in range(max(gpus, 1))}
    while pending or any(slots.values()):
        for g in slots:
            if slots[g] and slots[g][0].poll() is not None: finish(*slots[g]); slots[g] = None
            if slots[g] is None and pending: slots[g] = launch(*pending.pop(0), g)
        time.sleep(1)
    for e, out in wide:
        job = launch(e, out, None); job[0].wait(); finish(*job)


def report(name, group, entries):
    rows, worst = [], 0.0
    for e in entries:
        f = os.path.join(ROOT, "repro", e["id"], e["result"])
        got = json.load(open(f)) if os.path.exists(f) else None
        for k, want in e["expect"].items():
            v = lookup(got, k) if got else None
            rows.append((e, k, want, v))
            if v is not None: worst = max(worst, abs(v - want))
    print(f"\n== {name}: {group['title']}")
    missing = sum(v is None for *_, v in rows)
    by = collections.defaultdict(list)                       # (task, shots, metric) -> values over seeds
    for e, k, want, v in rows:
        by[(e["task"], e["shots"], k)].append((want, v))
    print("   %-26s %-14s %9s %9s %7s" % ("task", "metric", "recorded", "this run", "seeds"))
    for (task, shots, k), vals in by.items():
        got = [v for _, v in vals if v is not None]
        print("   %-26s %-14s %9.2f %9s %7d" % (task + (f" ({shots}-shot)" if shots else ""), k, st.mean(w for w, _ in vals), "%.2f" % st.mean(got) if got else "-", len(vals)))
    main = "test" if any(k == "test" for _, _, k in by) else None
    if group["report"] == "vtab":
        def mean_of(col):
            m = {t: st.mean(x[col] for x in vals) for (t, _, k), vals in by.items() if k == "test" and all(x[col] is not None for x in vals)}
            gm = [st.mean(m[t] for t in g if t in m) for g in (NAT, SPEC, STR) if any(t in m for t in g)]
            return (gm, st.mean(gm)) if len(m) == 19 else (None, None)
        for label, col in (("recorded", 0), ("this run", 1)):
            gm, avg = mean_of(col)
            if gm: print("   %-9s Natural %.1f | Specialized %.1f | Structured %.1f | mean of the three groups %.1f" % (label, *gm, avg))
    elif group["report"] == "mean" and main:
        for shots in sorted({s for _, s, k in by if k == main}):
            sel = [vals for (t, s, k), vals in by.items() if k == main and s == shots]
            if len(sel) < 2: continue
            got = [st.mean(v for _, v in vals) for vals in sel if all(v is not None for _, v in vals)]
            print("   mean %s over %d tasks%s: recorded %.2f, this run %s" % (main, len(sel), f" at {shots} shots" if shots else "", st.mean(st.mean(w for w, _ in vals) for vals in sel),
                                                                           "%.2f" % st.mean(got) if len(got) == len(sel) else "-"))
    print("   %d of %d numbers evaluated; largest |difference| from the recorded value: %.3f" % (len(rows) - missing, len(rows), worst))
    return missing, worst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="+", help="group names, `all`, or `list`"); p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--manifest", default=os.path.join(HERE, "checkpoints", "manifest.json")); p.add_argument("--only", help="keep entries whose id contains this text")
    a = p.parse_args()
    man = json.load(open(a.manifest))
    if a.groups == ["list"]:
        for g, info in man["groups"].items(): print("%-18s %4d checkpoints   %s" % (g, info["entries"], info["title"]))
        sys.exit(0)
    names = list(man["groups"]) if a.groups == ["all"] else a.groups
    unknown = [g for g in names if g not in man["groups"]]
    if unknown: sys.exit(f"unknown group(s) {unknown}; run `python reproduce.py list`")
    status = 0
    for g in names:
        entries = [e for e in man["entries"] if e["group"] == g and (not a.only or a.only in e["id"])]
        evaluate(entries, a.gpus)
        missing, worst = report(g, man["groups"][g], entries)
        status |= missing > 0
    sys.exit(status)
