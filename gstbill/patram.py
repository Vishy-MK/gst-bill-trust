"""Runs Patram 1.5 in batches and records the probability of every generated token."""
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor

from . import receipts
from .extract import PROMPTS, SCHEMA_PROMPT
from .readings import BANDS, band_prompt, crops

MODEL_ID = "bharatgenai/Patram1.5-7B"
REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"


class _TopProbability(LogitsProcessor):
    """Greedy decoding picks the top token, so its probability is Patram's confidence."""

    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        self.steps.append(torch.softmax(scores.float(), -1).max(-1).values.cpu())
        return scores


class Patram:
    def __init__(self, path=MODEL_ID, dtype=None):
        # T4 cards have no native bfloat16.
        dtype = dtype or (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(False) else torch.float16)
        extra = dict(revision=REVISION) if path == MODEL_ID else {}
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, **extra)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, trust_remote_code=True, torch_dtype=dtype, device_map="auto", **extra).eval()

    def ask(self, jobs, max_new_tokens=1400):
        """jobs: [(image, prompt)]. Returns [(answer, [(piece, probability)])]. Halves the batch if memory runs out."""
        try:
            return self._ask(jobs, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            if len(jobs) == 1:
                raise
        torch.cuda.empty_cache()
        half = len(jobs) // 2
        return self.ask(jobs[:half], max_new_tokens) + self.ask(jobs[half:], max_new_tokens)

    def _ask(self, jobs, max_new_tokens):
        tok = self.processor.tokenizer
        texts = [tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
                                         tokenize=False, add_generation_prompt=True) for _, p in jobs]
        inputs = self.processor(text=texts, images=[im for im, _ in jobs], padding=True, return_tensors="pt").to(self.model.device)
        top = _TopProbability()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, logits_processor=[top])
        new = out[:, inputs["input_ids"].shape[1]:].cpu()
        probs = torch.stack(top.steps, 1)
        special = set(tok.all_special_ids)
        results = []
        for ids, ps in zip(new.tolist(), probs.tolist()):
            pieces = [(tok.decode([t]), round(p, 4)) for t, p in zip(ids, ps) if t not in special]
            results.append((tok.decode(ids, skip_special_tokens=True).strip(), pieces))
        return results


def text_job(image):
    """Patram's own parsing mode, which keeps the printed label next to each amount."""
    return "text", image, PROMPTS["markdown"]


def bill_jobs(image):
    """The questions asked of every bill: the whole page, three enlarged crops, and a plain transcription."""
    image = image.convert("RGB")
    parts = crops(image)
    return [("full", image, SCHEMA_PROMPT)] + [(name, parts[name], band_prompt(name)) for name in BANDS] + [text_job(image)]


def receipt_jobs(image):
    image = image.convert("RGB")
    parts = crops(image, receipts.BANDS)
    return [("full", image, receipts.FULL_PROMPT)] + [(n, parts[n], receipts.PROMPTS[n]) for n in receipts.BANDS] + [text_job(image)]


def read_bill(patram, image):
    """{reading name: (answer, pieces)} for one bill."""
    jobs = bill_jobs(image)
    return dict(zip([j[0] for j in jobs], patram.ask([j[1:] for j in jobs])))
