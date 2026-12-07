"""dl_mllm2.py: newer multimodal models (Qwen3-VL, Qwen2.5-VL, InternVL3.5, InternVL3) from the HuggingFace hub into data/mllm (resumable)."""
import os
import sys
from huggingface_hub import snapshot_download
D = os.environ.get("URT_ROOT", "work") + "/data/mllm"
JOBS = ["Qwen/Qwen3-VL-8B-Instruct", "OpenGVLab/InternVL3_5-8B", "Qwen/Qwen2.5-VL-7B-Instruct", "OpenGVLab/InternVL3-8B"]
for repo in JOBS:
    if len(sys.argv) > 1 and not any(k in repo for k in sys.argv[1:]): continue
    try:
        p = snapshot_download(repo, repo_type="model", local_dir=f"{D}/{repo.split('/')[-1]}", max_workers=8)
        print("OK", repo, p, flush=True)
    except Exception as e:
        print("FAIL", repo, repr(e)[:300], flush=True)
print("DL_MLLM2_DONE")
