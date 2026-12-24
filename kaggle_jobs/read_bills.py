"""Reads every bill in the chosen splits with Patram and saves the raw answers.

Decisions and scores are made later from these files, so tuning never needs the GPU again."""
import json
import subprocess
import sys
import time
from pathlib import Path

# {split: readings to make, or None for all}
SPLITS = {"dev": None, "test": None, "cord": None}
DEMO = False  # afterwards start app.py and send it a new bill, as a judge would
BATCH = 6
TIME_LIMIT = 6 * 3600

start = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate", "einops"], check=True)
INPUT = Path("/kaggle/input")
code = next(INPUT.rglob("gstbill/patram.py")).parent.parent
sys.path[:0] = [str(code), str(code.parent / "kaggle_jobs"), *[str(p.parent) for p in INPUT.rglob("fast_copy.py")]]

import torch
from PIL import Image
from fast_copy import fast_copy
from gstbill.patram import Patram, bill_jobs, receipt_jobs

t = time.time()
fast_copy(next(p.parent for p in INPUT.rglob("model.safetensors.index.json")), "/tmp/patram")
print(f"copied weights in {time.time() - t:.0f}s", flush=True)
t = time.time()
patram = Patram("/tmp/patram")
print(f"loaded in {time.time() - t:.0f}s", flush=True)


CORD = {  # split: (file, first row, rows)
    "cord": ("data/test-00000-of-00001-9c204eb3f4e11791.parquet", 0, 100),
    "cord_train": ("data/train-00000-of-00004-b4aaeceff1d90ecb.parquet", 0, 150),
    "cord_val": ("data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet", 0, 100),
}


def cord_jobs(split):
    """CORD v2 (CC BY 4.0, NAVER CLOVA), fetched at a pinned revision."""
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from gstbill.quality import scan_problems
    from gstbill.receipts import cord_truth
    name, first, rows = CORD[split]
    path = hf_hub_download("naver-clova-ix/cord-v2", name, repo_type="dataset", revision="7f0115a4b758a71d6473b8d085751692da2fef98")
    jobs = []
    with open(f"/kaggle/working/labels_{split}.jsonl", "w", encoding="utf-8") as fh:
        for i, row in enumerate(pq.read_table(path).slice(first, rows).to_pylist()):
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            fh.write(json.dumps(dict(id=f"{split}_{i:03d}", truth=cord_truth(json.loads(row["ground_truth"])),
                                     poor_scan=bool(scan_problems(image))), ensure_ascii=False) + "\n")
            jobs += [(f"{split}_{i:03d}", *j) for j in receipt_jobs(image)]
    return jobs


def split_jobs(split):
    if split in CORD:
        return cord_jobs(split)
    labels = next(p for p in INPUT.rglob("labels.jsonl") if p.parent.name == split)
    cases = [json.loads(l) for l in open(labels, encoding="utf-8")]
    return [(c["id"], *j) for c in cases for j in bill_jobs(Image.open(labels.parent / c["image"]))]


check = None
for split, wanted in SPLITS.items():
    jobs = [j for j in split_jobs(split) if wanted is None or j[1] in wanted]
    # Similar questions together, so short answers do not wait for long ones.
    order = {"items": 0, "full": 1, "totals": 2, "header": 3, "text": 4}
    jobs.sort(key=lambda j: (order[j[1]], j[2].width * j[2].height))
    if check is None:  # Batching must not change the answers.
        some = [(j[2], j[3]) for j in jobs[:3]]
        t = time.time(); alone = [patram.ask([j])[0][0] for j in some]; t1 = time.time() - t
        t = time.time(); together = [r[0] for r in patram.ask(some)]; t2 = time.time() - t
        check = [a == b for a, b in zip(alone, together)]
        print("batched answers identical:", check, f"alone {t1:.0f}s together {t2:.0f}s", flush=True)
    with open(f"/kaggle/working/readings_{split}.jsonl", "w", encoding="utf-8") as fh:
        for i in range(0, len(jobs), BATCH):
            if time.time() - start > TIME_LIMIT:
                print("time limit: stopped at", i, "of", len(jobs))
                break
            batch = jobs[i:i + BATCH]
            t = time.time()
            answers = patram.ask([(j[2], j[3]) for j in batch])
            each = round((time.time() - t) / len(batch), 1)
            for (case_id, name, _, _), (answer, pieces) in zip(batch, answers):
                fh.write(json.dumps(dict(id=case_id, reading=name, seconds=each, answer=answer, pieces=pieces), ensure_ascii=False) + "\n")
            fh.flush()
            print(split, i + len(batch), "/", len(jobs), batch[0][1], f"{each}s each", flush=True)
print("peak GB", [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())])
print(f"total {time.time() - start:.0f}s")

if DEMO:  # The app loads its own copy of the model, so free this one first.
    import gc, os
    del patram; gc.collect(); torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], check=True)
    root = Path("/tmp/repo")
    subprocess.run(["cp", "-r", str(code), str(root)], check=True)
    bill = next(INPUT.rglob("fresh/images/clean_000.png"))
    r = subprocess.run([sys.executable, "app.py", "--model", "/tmp/patram", "--bill", str(bill)], cwd=root, capture_output=True, text=True)
    print("APP JSON", r.returncode, r.stdout[-6000:], r.stderr[-3000:], flush=True)
    server = subprocess.Popen([sys.executable, "app.py", "--model", "/tmp/patram"], cwd=root, stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
    try:
        from gradio_client import Client, handle_file
        for _ in range(60):
            time.sleep(10)
            try:
                client = Client("http://127.0.0.1:7860")
                break
            except Exception:
                pass
        t = time.time()
        page, answer = client.predict(handle_file(str(bill)), api_name="/show")
        print(f"APP WEB {time.time() - t:.0f}s", str(answer)[:1500], flush=True)
    except Exception as e:
        print("APP WEB FAILED", repr(e), open("/tmp/server.log").read()[-4000:], flush=True)
    finally:
        server.terminate()
