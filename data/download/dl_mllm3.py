"""dl_mllm3.py: extra benchmarks (declared before any result was seen): A-OKVQA val, ChartQA test, OCRBench; InfographicVQA val is already on disk."""
import os
from huggingface_hub import snapshot_download
import pyarrow.parquet as pq, glob
D = os.environ.get("URT_ROOT", "work") + "/data/mllm/"
snapshot_download("HuggingFaceM4/A-OKVQA", repo_type="dataset", local_dir=D + "A-OKVQA", allow_patterns=["data/validation-*"])
snapshot_download("lmms-lab/ChartQA", repo_type="dataset", local_dir=D + "ChartQA")
snapshot_download("echo840/OCRBench", repo_type="dataset", local_dir=D + "OCRBench")
for g in ("A-OKVQA/data/validation-*", "ChartQA/**/*.parquet", "OCRBench/**/*.parquet", "DocVQA/InfographicVQA/validation-*"):
    fs = sorted(glob.glob(D + g, recursive=True)); pf = pq.ParquetFile(fs[0]); cols = [c for c in pf.schema_arrow.names if c != "image"]
    print(g, len(fs), sum(pq.ParquetFile(f).metadata.num_rows for f in fs), pf.schema_arrow.names, pf.read_row_group(0, columns=cols).to_pylist()[:2], flush=True)
print("DL3_DONE")
