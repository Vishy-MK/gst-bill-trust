"""Builds the static demo in docs/ (index.html and bills/) from the saved readings of the 180 held-out bills."""
import json
from pathlib import Path

from PIL import Image

from app import to_html
from evaluate import baseline_decisions, field_results, load_bills, load_split
from gstbill.decide import decide, same
from gstbill.quality import scan_problems

NAMES = dict(clean="Clean print", blur="Blurred", skew="Tilted scan", photocopy="Bad photocopy", low_res="Low resolution", occluded="Part covered",
             mismatch="Total does not add up", injection="Hidden instructions to the model", photo="Phone photo")
PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Zero silent errors for GST bills</title><style>
body{font:16px/1.5 "Segoe UI",system-ui,sans-serif;color:#191919;background:#fff;max-width:1180px;margin:0 auto;padding:24px 16px}h1{margin:0 0 6px;font-size:1.7rem}p{margin:0 0 14px;max-width:75ch}
.row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;align-items:start}@media(max-width:760px){.row{grid-template-columns:minmax(0,1fr)}}
img{width:100%;border:1px solid #ccc;border-radius:8px}label{margin-right:16px;font-weight:600}select{font:inherit;padding:6px 10px;border:1px solid #999;border-radius:6px;background:#fff;color:#191919;margin:4px 0 16px}
#note{padding:10px 14px;border-left:4px solid #257de0;background:#f0f6fd;margin-bottom:14px}a{color:#1a5fb0}</style></head><body>
<h1>Zero silent errors for GST bills</h1>
<p>Patram 1.5 reads each bill three ways. The system then accepts a value, sends it to a person, or gives no value. These are its real decisions on 180 generated bills that were kept out of tuning. The readings are saved, so nothing runs live here.
<a href="https://github.com/Vishy-MK/gst-bill-trust">Code, and how to try your own bill</a> &middot; <a href="writeup.pdf">Write-up</a></p>
<label>Kind of bill <select id="kind"></select></label><label>Bill <select id="bill"></select></label>
<div class="row"><img id="image" alt="The bill"><div><div id="note"></div><div id="out"></div></div></div>
<script>const D=__DATA__,N=__NAMES__,$=i=>document.getElementById(i);
for(const k in N)$("kind").add(new Option(N[k],k));
function kind(){$("bill").replaceChildren();Object.keys(D).filter(i=>i.startsWith($("kind").value+"_")).forEach((i,n)=>$("bill").add(new Option("Example "+(n+1),i)));show()}
function show(){const d=D[$("bill").value];$("image").src="bills/"+$("bill").value+".webp";$("note").textContent=d.note;$("out").innerHTML=d.html}
$("kind").onchange=kind;$("bill").onchange=show;{const h=location.hash.slice(1),k=h.slice(0,-4);$("kind").value=N[k]?k:"photocopy";kind();$("bill").value=D[h]?h:N[k]?k+"_000":"photocopy_015";show()}</script></body></html>"""


def main():
    labels, poor, schema, bands = load_split("fresh2", Path("data"))
    bills = load_bills("results/readings_fresh2.jsonl")
    out = Path("docs/bills")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.webp"):
        old.unlink()
    data = {}
    for i, (full, zoom, conf, text) in sorted(bills.items()):
        image = Image.open(Path("data/fresh2") / labels[i]["image"]).convert("RGB")
        d = decide(full, zoom, conf, poor[i], text=text)
        count = lambda x: sum(f["status"] == "accept" and not same(k, f["value"], t) for k, t, f in field_results([(labels[i]["truth"], x)]))
        plain, ours = count(baseline_decisions(full)), count(d)
        accepted = sum(f["status"] == "accept" for f in d["fields"].values())
        data[i] = dict(html=to_html(d, scan_problems(image)),
                       note="Checked against the true bill: Patram alone " + (f"got {plain} value{'s' * (plain != 1)} wrong, with no warning." if plain else "made no mistakes.")
                            + (f" The system accepted {accepted} values, and {ours or 'none'} of them {'is' if ours == 1 else 'are'} wrong." if accepted else " The system accepted nothing here."))
        image.thumbnail((1100, 1500))
        image.save(out / f"{i}.webp", quality=80)
    Path("docs/index.html").write_text(PAGE.replace("__NAMES__", json.dumps(NAMES)).replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    print(len(data), "bills")


if __name__ == "__main__":
    main()
