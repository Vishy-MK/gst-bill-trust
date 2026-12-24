"""Reads a few bills again with the live model and compares with the saved answers. Needs a GPU.

python verify_readings.py --split fresh2 --n 5 [--model folder with the weights]
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

from gstbill.patram import MODEL_ID, Patram, read_bill

p = argparse.ArgumentParser()
p.add_argument("--split", default="fresh2", choices=["dev", "test", "fresh", "fresh2"])
p.add_argument("--n", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--model", default=MODEL_ID)
a = p.parse_args()

folder = Path("data") / a.split
labels = [json.loads(line) for line in open(folder / "labels.jsonl", encoding="utf-8")]
saved = defaultdict(dict)
for line in open(f"results/readings_{a.split}.jsonl", encoding="utf-8"):
    row = json.loads(line)
    saved[row["id"]][row["reading"]] = row["answer"]
patram, same, total = Patram(a.model), 0, 0
for case in random.Random(a.seed).sample(labels, a.n):
    for name, (answer, _) in read_bill(patram, Image.open(folder / case["image"])).items():
        match = answer == saved[case["id"]][name]
        same, total = same + match, total + 1
        print(case["id"], name, "identical" if match else "DIFFERENT", flush=True)
print(f"{same} of {total} answers identical to the saved ones")
