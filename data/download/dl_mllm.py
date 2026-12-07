"""dl_mllm.py: models and benchmarks for the multimodal table, fetched from the HuggingFace hub into data/mllm (resumable)."""
import os
import sys
from huggingface_hub import snapshot_download
D = os.environ.get("URT_ROOT", "work") + "/data/mllm"
JOBS = [("model", "Qwen/Qwen2-VL-7B-Instruct"), ("model", "OpenGVLab/InternVL2-8B"),
        ("dataset", "lmms-lab/POPE"), ("dataset", "lmms-lab/HallusionBench"), ("dataset", "Lin-Chen/MMStar"),
        ("dataset", "lmms-lab/textvqa"), ("dataset", "lmms-lab/DocVQA")]
for kind, repo in JOBS:
    if len(sys.argv) > 1 and not any(k in repo for k in sys.argv[1:]): continue
    try:
        p = snapshot_download(repo, repo_type=kind, local_dir=f"{D}/{repo.split('/')[-1]}", max_workers=4)
        print("OK", repo, p, flush=True)
    except Exception as e:
        print("FAIL", repo, repr(e)[:300], flush=True)
print("DL_MLLM_DONE")
