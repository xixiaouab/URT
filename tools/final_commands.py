"""Turn a selection file into the commands of the final runs.

    python tools/final_commands.py sel.json --module urt.train --out-dir runs/final --seeds 0 1 2 -- \
        --cache $URT_ROOT/cache --train-split train1000 --eval-splits test --backbone vit_base_patch16_224.orig_in21k

Prints one command per (task, seed). Everything after `--` is passed to the trainer unchanged; --task, --rank, --lr, --wd,
--seed and --out are filled in from the selection (and --shots when the selection has it). Run the printed commands in any
way you like; the selected configuration is evaluated once on the test split."""
import argparse, json, shlex, sys

if __name__ == "__main__":
    argv = sys.argv[1:]; extra = []
    if "--" in argv: i = argv.index("--"); argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("selection"); p.add_argument("--module", default="urt.train"); p.add_argument("--out-dir", default="runs/final")
    p.add_argument("--seeds", nargs="+", default=["0"])
    a = p.parse_args(argv)
    for name, s in json.load(open(a.selection)).items():
        for seed in a.seeds:
            cmd = ["python", "-m", a.module, "--task", s["task"], "--rank", str(s["rank"]), "--lr", "%g" % s["lr"], "--wd", "%g" % s["wd"], "--seed", seed,
                   "--out", f"{a.out_dir}/{name.replace('@', '_k')}_s{seed}"]
            if s.get("shots"): cmd += ["--shots", str(s["shots"])]
            print(" ".join(shlex.quote(c) for c in cmd + extra))
