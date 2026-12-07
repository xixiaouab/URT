"""Select hyper-parameters from search runs, using held-out data only.

    python tools/select_config.py RUNS_DIR [RUNS_DIR ...] --metric val --out sel.json

Every sub-folder of RUNS_DIR that contains a result.json counts as one search run. Runs are grouped by task (and by the
number of shots when the trainer records it). Within a group the configuration with the highest METRIC wins; non-finite runs
are ignored. Ties go to the smaller rank, then the smaller learning rate, then the smaller weight decay. When several seeds
of the same configuration exist their metric is averaged (--min-seeds sets how many are required).

METRIC must be a quantity measured on data held out from the training set (for example `val` of the train800/val split,
`fsval`, or `holdout`). A selection that lands on the edge of the learning-rate grid is flagged so the grid can be extended.
"""
import argparse, collections, glob, json, math, os, statistics as st


def load_runs(dirs):
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*", "result.json"))):
            try: r = json.load(open(f))
            except (OSError, ValueError): continue
            r["_dir"] = os.path.dirname(f); yield r


def select(runs, metric, min_seeds=1):
    tab = collections.defaultdict(lambda: collections.defaultdict(list)); lrs = collections.defaultdict(set); skipped = 0
    for r in runs:
        a = r["args"]; v = r.get(metric)
        if not r.get("finite", True) or v is None or (isinstance(v, float) and math.isnan(v)): skipped += 1; continue
        key = (a["task"], a.get("shots") or 0)
        tab[key][(a["rank"], a["lr"], a["wd"])].append(v); lrs[key].add(a["lr"])
    sel = {}
    for key in sorted(tab):
        rows = [(-st.mean(v), cfg, len(v)) for cfg, v in tab[key].items() if len(v) >= min_seeds]
        if not rows: continue
        score, (rank, lr, wd), n = min(rows)                      # highest metric; ties -> smaller rank, lr, wd
        edge = "low" if lr == min(lrs[key]) and len(lrs[key]) > 1 else "high" if lr == max(lrs[key]) and len(lrs[key]) > 1 else ""
        name = key[0] + (f"@{key[1]}" if key[1] else "")
        sel[name] = {"task": key[0], "shots": key[1], "rank": rank, "lr": lr, "wd": wd, metric: -score, "seeds": n,
                     "configs": len(rows), "ties": sum(1 for s, _, _ in rows if s == score), "lr_edge": edge}
    return sel, skipped


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+"); p.add_argument("--metric", default="val"); p.add_argument("--min-seeds", type=int, default=1); p.add_argument("--out")
    a = p.parse_args()
    sel, skipped = select(load_runs(a.runs), a.metric, a.min_seeds)
    for name, s in sel.items():
        print("%-28s %s %.2f  rank %d lr %g wd %g  (%d configs, %d tied%s)" % (name, a.metric, s[a.metric], s["rank"], s["lr"], s["wd"], s["configs"], s["ties"],
                                                                         ", lr on %s edge of grid" % s["lr_edge"] if s["lr_edge"] else ""))
    print("%d groups, %d runs skipped (non-finite or metric missing)" % (len(sel), skipped))
    if a.out: json.dump(sel, open(a.out, "w"), indent=1)
