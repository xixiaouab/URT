"""Summarise finished runs (folders that contain result.json).

    python tools/tabulate.py vtab RUNS_DIR [...]            VTAB-1k: per-task mean over seeds, group means, mean of the three groups
    python tools/tabulate.py runs RUNS_DIR [...] --metrics test val     any classification protocol, grouped by task / shots
    python tools/tabulate.py cil RUNS_DIR [...]             class-incremental: final accuracy A_T and forgetting F_T
    python tools/tabulate.py imagenet-c FILE.json [...]     mCE (AlexNet-normalised) from tools/eval_imagenet_c.py outputs
    python tools/tabulate.py diagnostics RUNS_DIR [...]     depth gates, update size, drift and Gram deviation (train.py --diag2)
"""
import argparse, collections, glob, json, math, os, statistics as st

NAT = "cifar caltech101 dtd oxford_flowers102 oxford_iiit_pet svhn sun397".split()
SPEC = "patch_camelyon eurosat resisc45 diabetic_retinopathy".split()
STR = "clevr_count clevr_dist dmlab dsprites_loc dsprites_ori kitti smallnorb_azi smallnorb_ele".split()
GROUPS = [("Natural", NAT), ("Specialized", SPEC), ("Structured", STR)]
ALEXNET_ERR = {"gaussian_noise": 88.6, "shot_noise": 89.4, "impulse_noise": 92.3, "defocus_blur": 82.0, "glass_blur": 82.6, "motion_blur": 78.6,
               "zoom_blur": 79.8, "snow": 86.7, "frost": 82.7, "fog": 81.9, "brightness": 56.5, "contrast": 85.3, "elastic_transform": 64.6,
               "pixelate": 71.8, "jpeg_compression": 60.7}
mean = lambda x: sum(x) / len(x) if x else float("nan")
ok = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))


def load(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*", "result.json"))):
        try: out.append(json.load(open(f)))
        except (OSError, ValueError): pass
    return out


def vtab(dirs, metric):
    for d in dirs:
        tab = collections.defaultdict(list); er, en, pct, bad = [], [], [], []
        for r in load(d):
            t = r["args"]["task"]
            if not r.get("finite", True): bad.append(t)
            if not ok(r.get(metric)): continue
            tab[t].append(r[metric]); pct.append(r.get("params_pct"))
            if ok(r.get("erank")): er.append(r["erank"])
            if ok(r.get("attn_entropy")): en.append(r["attn_entropy"])
        print("==", d); cells, gm = [], []
        for g, tasks in GROUPS:
            for t in tasks:
                v = tab.get(t)
                print("  %-22s %s" % (t, "%6.2f +- %.2f (n=%d)" % (mean(v), st.pstdev(v), len(v)) if v else "missing")); cells.append("%.1f" % mean(v) if v else "--")
            gm.append(mean([mean(tab[t]) for t in tasks if t in tab])); cells.append("%.1f" % gm[-1]); print("  %s mean %.2f" % (g, gm[-1]))
        print("  mean of the three groups %.2f | tasks %d | params %% %s | erank %s | attention entropy %s | non-finite %s" % (
            mean(gm), len(tab), "%.3f" % mean([p for p in pct if ok(p)]) if any(ok(p) for p in pct) else "-", "%.1f" % mean(er) if er else "-", "%.3f" % mean(en) if en else "-", bad))
        print("  LaTeX: " + " & ".join(cells) + " & %.1f" % mean(gm))


def runs(dirs, metrics):
    for d in dirs:
        tab = collections.defaultdict(lambda: collections.defaultdict(list)); meta = {}
        for r in load(d):
            if not r.get("finite", True): continue
            a = r["args"]; k = (a["task"], a.get("shots") or 0); meta[k] = (a["rank"], a["lr"], a["wd"], r.get("params_pct", float("nan")))
            for m in metrics:
                if ok(r.get(m)): tab[k][m].append(r[m])
        print("==", d)
        for k in sorted(tab):
            print("  %-16s %s rank %-3d lr %g wd %g params %% %.3f | " % (k[0], "k=%-2d" % k[1] if k[1] else "", *meta[k]) +
                  "  ".join("%s %.2f +- %.2f (n=%d)" % (m, mean(v), st.pstdev(v), len(v)) for m, v in tab[k].items()))
        for m in metrics:
            for s in sorted({k[1] for k in tab}):
                v = [mean(tab[k][m]) for k in tab if k[1] == s and tab[k][m]]
                if len(v) > 1: print("  mean %s over %d tasks%s: %.2f" % (m, len(v), " at %d shots" % s if s else "", mean(v)))


def cil(dirs):
    for d in dirs:
        tab = collections.defaultdict(list)
        for r in load(d):
            if r.get("finite", True) and ok(r.get("A_T")): tab[(r["args"]["task"], r["args"]["rank"], r["args"]["lr"])].append((r["A_T"], r["F_T"]))
        print("==", d)
        for k in sorted(tab):
            v = tab[k]; print("  %-14s rank %-3d lr %g | A_T %.2f +- %.2f  F_T %.2f +- %.2f (n=%d)" % (*k, mean([x[0] for x in v]), st.pstdev([x[0] for x in v]), mean([x[1] for x in v]), st.pstdev([x[1] for x in v]), len(v)))


def imagenet_c(files):
    err = {}
    for f in files: err.update(json.load(open(f))["err"])
    missing = sorted(c for c in ALEXNET_ERR if any(f"{c}/{s}" not in err for s in range(1, 6)))
    if missing: raise SystemExit("missing corruptions: %s" % missing)
    for i in range(len(next(iter(err.values())))):
        ce = {c: mean([err[f"{c}/{s}"][i] for s in range(1, 6)]) for c in ALEXNET_ERR}
        print("model %d: mCE %.2f, mean error %.2f" % (i, 100 * mean([ce[c] / ALEXNET_ERR[c] for c in ALEXNET_ERR]), mean(list(ce.values()))))


def diagnostics(dirs, thr):
    for d in dirs:
        rs = [r for r in load(d) if r.get("finite", True) and r.get("layer_drift")]
        print("==", d, "(%d finite runs)" % len(rs))
        if not rs: continue
        group = lambda t: "Natural" if t in NAT else "Specialized" if t in SPEC else "Structured" if t in STR else "other"
        for g in ["Natural", "Specialized", "Structured", "other", "all"]:
            sub = [r for r in rs if g == "all" or group(r["args"]["task"]) == g]
            if not sub: continue
            L = len(sub[0]["gamma"]); third = max(L // 3, 1)
            print("  %-11s n=%-2d active gates %.1f/%d | gate mass %.2f (last third %.0f%%) | update %.4f | drift after last block %.3f | Gram deviation mean %.2e" % (
                g, len(sub), mean([sum(abs(x) > thr for x in r["gamma"]) for r in sub]), L, mean([sum(abs(x) for x in r["gamma"]) for r in sub]),
                100 * mean([sum(abs(x) for x in r["gamma"][-third:]) / max(sum(abs(x) for x in r["gamma"]), 1e-12) for r in sub]),
                mean([mean(r["layer_update"]) for r in sub]), mean([r["layer_drift"][-1] for r in sub]), mean([mean(r["layer_gram"]) for r in sub])))
        for key in ("gamma", "layer_update", "layer_drift", "layer_gram"):
            print("  per-block mean |%s|: %s" % (key, " ".join("%.3g" % mean([abs(r[key][l]) for r in rs]) for l in range(len(rs[0][key])))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["vtab", "runs", "cil", "imagenet-c", "diagnostics"]); p.add_argument("paths", nargs="+")
    p.add_argument("--metric", default="test"); p.add_argument("--metrics", nargs="+", default=["test"]); p.add_argument("--threshold", type=float, default=1e-3)
    a = p.parse_args()
    {"vtab": lambda: vtab(a.paths, a.metric), "runs": lambda: runs(a.paths, a.metrics), "cil": lambda: cil(a.paths),
     "imagenet-c": lambda: imagenet_c(a.paths), "diagnostics": lambda: diagnostics(a.paths, a.threshold)}[a.mode]()
