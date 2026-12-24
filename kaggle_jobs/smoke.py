"""First Patram run on Kaggle T4 x2: load time, memory, speed, and raw answers for 10 bills."""
import json
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate", "einops"], check=True)

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

INPUT = Path("/kaggle/input")
code = next(INPUT.rglob("gstbill/extract.py")).parent.parent
sys.path.insert(0, str(code))
from gstbill.extract import PROMPTS, to_bill
from gstbill.rules import check_bill

MODEL = str(next(p.parent for p in INPUT.rglob("config.json") if "patram" in str(p).lower()))
labels = next(INPUT.rglob("labels.jsonl"))
cases = [json.loads(l) for l in open(labels, encoding="utf-8")]
pick = [c for c in cases if c["id"].endswith("_000")] + [c for c in cases if c["id"] in ("clean_001", "clean_002")]

t = time.time()
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
# T4 has no native bfloat16, so use float16 and split layers over both cards.
model = AutoModelForImageTextToText.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto").eval()
print(f"loaded in {time.time() - t:.0f}s", getattr(model, "hf_device_map", None))


def ask(image, prompt, max_new_tokens=2048):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[:, inputs["input_ids"].shape[1]:]
    return processor.post_process_image_text_to_text(new)[0].strip(), new.shape[1]


with open("/kaggle/working/smoke.jsonl", "w", encoding="utf-8") as fh:
    for case in pick:
        image = Image.open(labels.parent / case["image"]).convert("RGB")
        for name, prompt in PROMPTS.items():
            t = time.time()
            answer, tokens = ask(image, prompt)
            row = dict(id=case["id"], prompt=name, seconds=round(time.time() - t, 1), tokens=tokens, answer=answer)
            if name == "schema":
                bill = to_bill(answer)
                row["failed_checks"] = None if bill is None else [c.name for c in check_bill(bill) if c.status == "fail"]
                row["total"], row["true_total"] = bill and bill["total"], case["truth"]["total"]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print({k: v for k, v in row.items() if k != "answer"}, flush=True)
print("peak GB", [round(torch.cuda.max_memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())])
