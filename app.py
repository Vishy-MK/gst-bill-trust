"""Demo: upload a bill, see which values are safe to post and which need a person.

python app.py                      needs a GPU with about 18 GB in total (Kaggle T4 x2 works)
python app.py --bill bill.png      one bill, prints JSON
python app.py --replay dev         no GPU: browse saved readings of the test bills
"""
import argparse
import html
import json
from pathlib import Path

from PIL import Image

from evaluate import load_bills
from gstbill.decide import decide
from gstbill.extract import to_bill
from gstbill.quality import scan_problems
from gstbill.readings import BANDS, field_confidence, merge_bands

COLOURS = dict(accept=("#e3f4e8", "#14532d", "Accept"), review=("#fdf0d5", "#7a4100", "Send for review"),
               abstain=("#e8e8ec", "#33333d", "Abstain"))
NAMES = dict(seller_gstin="Seller GSTIN", buyer_gstin="Buyer GSTIN", gst_rate="GST rate (%)", cgst="CGST", sgst="SGST", igst="IGST",
             invoice_no="Invoice number", taxable_value="Taxable value", hsn="HSN", qty="Quantity")


def label(key):
    if key.startswith("items."):
        _, i, k = key.split(".")
        return f"Item {int(i) + 1}: {NAMES.get(k, k.capitalize()).lower() if k != 'hsn' else 'HSN'}"
    return NAMES.get(key, key.replace("_", " ").capitalize())


def decide_from_answers(image, answers):
    """answers: {reading: (text, pieces)}"""
    full, pieces = answers["full"]
    return decide(to_bill(full), merge_bands({n: answers[n][0] for n in BANDS}), field_confidence(pieces), bool(scan_problems(image)))


def to_html(decision, problems=()):
    bg, fg, name = COLOURS[decision["status"]]
    out = [f'<div style="background:{bg};color:{fg};padding:12px 16px;border-radius:6px;margin-bottom:12px">'
           f'<strong style="font-size:1.2em">{name}</strong><br>{html.escape("; ".join(decision["reasons"]))}'
           + (f'<br>Scan: {html.escape(", ".join(problems))}' if problems else "") + "</div>"]
    order = dict(abstain=0, review=1, accept=2)
    out.append('<table style="width:100%;border-collapse:collapse"><tr><th align="left">Field</th><th align="left">Value</th>'
               '<th align="left">Decision</th><th align="left">Why</th></tr>')
    for key, f in sorted(decision["fields"].items(), key=lambda kv: order[kv[1]["status"]]):
        bg, fg, name = COLOURS[f["status"]]
        value = html.escape(str(f["value"])) if f["value"] is not None else "-"
        out.append(f'<tr style="background:{bg};color:{fg}"><td style="padding:6px 8px">{label(key)}</td><td>{value}</td>'
                   f'<td>{name}</td><td>{html.escape("; ".join(f["reasons"]))}</td></tr>')
    return "".join(out) + "</table>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bill", type=Path)
    p.add_argument("--replay", metavar="SPLIT")
    p.add_argument("--model", default=None, help="local folder with the Patram weights")
    p.add_argument("--share", action="store_true", help="make a temporary public link")
    a = p.parse_args()

    if a.replay:
        folder = Path("data") / a.replay
        labels = {r["id"]: r for r in map(json.loads, open(folder / "labels.jsonl", encoding="utf-8"))}
        bills = load_bills(f"results/readings_{a.replay}.jsonl")

        def show(case_id):
            image = Image.open(folder / labels[case_id]["image"])
            problems = scan_problems(image)
            return image, to_html(decide(*bills[case_id], bool(problems)), problems)
    else:
        from gstbill.patram import MODEL_ID, Patram, read_bill
        patram = Patram(a.model or MODEL_ID)

        def show(image):
            if image is None:
                return "Upload a bill first.", None
            decision = decide_from_answers(image, read_bill(patram, image))
            return to_html(decision, scan_problems(image)), decision

    if a.bill:
        print(json.dumps(show(Image.open(a.bill).convert("RGB"))[1], indent=1, ensure_ascii=False))
        return

    import gradio as gr
    with gr.Blocks(title="Zero silent errors for GST bills") as demo:
        gr.Markdown("# Zero silent errors for GST bills\nPatram 1.5 reads the bill twice. A value is accepted only when both readings "
                    "agree, Patram was sure, and the bill's own arithmetic does not argue against it.")
        with gr.Row():
            if a.replay:
                with gr.Column():
                    pick = gr.Dropdown(sorted(bills), label="Test bill")
                    picture = gr.Image(label="Bill")
                table = gr.HTML()
                pick.change(show, pick, [picture, table])
            else:
                with gr.Column():
                    picture = gr.Image(type="pil", label="Bill (do not upload real customers' documents)")
                    button = gr.Button("Read this bill", variant="primary")
                with gr.Column():
                    table = gr.HTML()
                    raw = gr.JSON(label="Full answer")
                button.click(show, picture, [table, raw])
    demo.launch(share=a.share)


if __name__ == "__main__":
    main()
