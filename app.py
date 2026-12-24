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
    return decide(to_bill(full), merge_bands({n: answers[n][0] for n in BANDS}), field_confidence(pieces), bool(scan_problems(image)),
                  text=answers["text"][0])


CHECKS = dict(
    items_sum="the item amounts do not add up to the taxable value", cgst_equals_sgst="CGST and SGST should be equal",
    tax_rate="the tax does not match the rate", total_sum="taxable value + tax + round off does not equal the total",
    words_match_total="the total in words and in figures are different", tax_type_matches_states="wrong tax type for these two states",
    seller_gstin_valid="the GSTIN fails its check digit", buyer_gstin_valid="the GSTIN fails its check digit")


def explain(reason):
    if not reason.startswith("failed check: "):
        return reason.replace("not in the transcription", "does not appear in Patram's plain transcription of the page")
    name = reason.split(": ", 1)[1]
    return CHECKS.get(name, "quantity x rate does not equal the amount" if name.endswith("_product") else name)


def to_html(decision, problems=()):
    def text(value, colour, extra=""):  # !important because Gradio restyles text inside HTML blocks
        return f'<span style="color:{colour} !important;{extra}">{html.escape(str(value))}</span>'

    bg, fg, name = COLOURS[decision["status"]]
    out = [f'<div style="background:{bg};padding:14px 16px;border-radius:8px;margin-bottom:14px">'
           + text(name, fg, "font-size:1.35em;font-weight:700;display:block")
           + text("; ".join([*decision["reasons"], *(f"scan is {p}" for p in problems)]), fg) + "</div>"]
    order = dict(abstain=0, review=1, accept=2)
    for key, f in sorted(decision["fields"].items(), key=lambda kv: order[kv[1]["status"]]):
        bg, fg, name = COLOURS[f["status"]]
        value = f["value"] if f["value"] is not None else "no value given" if f["status"] == "abstain" else "none"
        why = "; ".join(dict.fromkeys(map(explain, f["reasons"])))
        out.append(f'<div style="background:{bg};padding:7px 12px;border-radius:6px;margin-bottom:4px">'
                   '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">'
                   + "<div>" + text(label(key) + ": ", fg) + text(value, fg, "font-weight:700") + "</div>" + text(name, fg, "font-weight:600") + "</div>"
                   + ("" if f["status"] == "accept" and "settled" not in why else text(why, fg, "font-size:.88em")) + "</div>")
    return "".join(out)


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
            return image, to_html(decide(*bills[case_id][:3], bool(problems), text=bills[case_id][3]), problems)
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
        gr.Markdown("# Zero silent errors for GST bills\nPatram 1.5 reads the bill twice and transcribes it once. A value is accepted only when the readings "
                    "agree, Patram was sure, and the bill's own arithmetic does not argue against it.")
        with gr.Row():
            if a.replay:
                with gr.Column():
                    first = next((b for b in sorted(bills) if b.startswith("mismatch")), sorted(bills)[0])
                    pick = gr.Dropdown(sorted(bills), value=first, label="Test bill")
                    picture = gr.Image(label="Bill")
                table = gr.HTML()
                pick.change(show, pick, [picture, table])
                demo.load(show, pick, [picture, table])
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
