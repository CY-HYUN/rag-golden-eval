"""Blind copy of the judge calibration sheet for a person, and the merge back.

    python review/blind_sheet.py make    # writes review/human_label_blind.csv: no judge columns
    python review/blind_sheet.py merge   # copies its 1/0 labels into review/judge_calibration.csv
    python review/blind_sheet.py page [out.html]   # one item per screen with 1/0 buttons, for the unlabelled rows
    python review/blind_sheet.py fill <labels.csv> # the page's export into the blind copy's empty cells
    python review/blind_sheet.py --selftest
Add --enriched to any of the first four to work on the stratified sheet in review/enriched/ (`rge calibration-enrich`).

Label each row by the judge's own rubric (rge/harness.py, FAITH_SYSTEM and CORRECT_SYSTEM, v1):
  human_faithful 1 = every factual claim in `answer` is stated in, or follows directly from, `passages_shown`.
  human_correct  1 = `answer` states the key facts of `gold_answer` and contradicts none; all items of a list;
                     a declined answer is 0.
Leave a cell empty to skip it. Then `uv run python -m rge calibrate` prints agreement and kappa.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

REVIEW = Path(__file__).resolve().parent
SHEET = "judge_calibration.csv"
BLIND = "human_label_blind.csv"
SHOWN = ["item", "type", "question", "passages_shown", "answer", "gold_answer"]
LABELS = {"human_faithful": "human_faithful (1/0)", "human_correct": "human_correct (1/0)"}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def make(review: Path) -> int:
    out = review / BLIND
    if out.exists():
        raise SystemExit(f"{out} exists; delete it first so labels are never overwritten")
    rows = read(review / SHEET)
    blind = [{**{c: r[c] for c in SHOWN}, **{k: r[v] for k, v in LABELS.items()}, "note": r["note"]} for r in rows]
    write(out, blind, SHOWN + list(LABELS) + ["note"])
    return len(blind)


def merge(review: Path) -> int:
    """An empty cell leaves the sheet's as it is, and a label or a note already in the sheet is never overwritten."""
    sheet = read(review / SHEET)
    blind = {r["item"]: r for r in read(review / BLIND)}
    if set(blind) != {r["item"] for r in sheet}:
        raise SystemExit("item ids differ between the blind copy and the sheet")
    n = 0
    for r in sheet:
        b = blind[r["item"]]
        for c in SHOWN:
            if b[c] != r[c]:
                raise SystemExit(f"item {r['item']}: {c} differs; the blind copy is from another sheet")
        for k, v in LABELS.items():
            val = b[k].strip()
            if val not in ("", "0", "1"):
                raise SystemExit(f"item {r['item']} {k}: {val!r} is not 1, 0 or empty")
            if val and r[v].strip() not in ("", val):
                raise SystemExit(f"item {r['item']} {k}: the sheet says {r[v]}, the blind copy {val}; "
                                 "to relabel, empty the sheet's cell first")
            r[v] = val or r[v]
            n += val != ""
        if b["note"] and r["note"] not in ("", b["note"]):
            raise SystemExit(f"item {r['item']} note: the sheet says {r['note']}, the blind copy {b['note']}; "
                             "to change it, empty the sheet's cell first")
        r["note"] = b["note"] or r["note"]
    write(review / SHEET, sheet, list(sheet[0]))
    return n


PAGE = """<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><title>RAG labels</title>
<style>body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:16px auto;padding:0 12px;color:#222}
.box{border:1px solid #ccc;border-radius:6px;padding:8px 12px;margin:8px 0}pre{white-space:pre-wrap;font:14px/1.45 system-ui}
#p{max-height:46vh;overflow:auto;background:#fafafa}button{font-size:15px;padding:6px 14px;margin:2px}
button.on{background:#1f6feb;color:#fff}.k{color:#555;font-size:13px}</style>
<p class="k">faithful 1 = every factual claim in the answer is in, or follows directly from, the passages.<br>
correct 1 = the answer states the key facts of the gold answer and contradicts none; all items of a list; a declined answer is 0.</p>
<div><b id="n"></b> <span class="k" id="t"></span> · labelled <span id="d"></span></div>
<div class="box"><b>Question</b><pre id="q"></pre></div>
<div class="box"><b>Answer</b><pre id="a"></pre></div>
<div class="box"><b>Gold answer</b><pre id="g"></pre></div>
<div class="box"><b>Passages shown</b><pre id="p"></pre></div>
<div>faithful <button data-k="f" data-v="1">1</button><button data-k="f" data-v="0">0</button>
&nbsp; correct <button data-k="c" data-v="1">1</button><button data-k="c" data-v="0">0</button>
&nbsp; note <input id="note" size="40"></div>
<p><button id="prev">&larr; prev</button><button id="next">next &rarr;</button>
<button id="exp">Export CSV</button></p>
<script>
const R=__ROWS__, S=JSON.parse(localStorage.getItem("rge_labels")||"{}");let i=0;
const $=id=>document.getElementById(id), save=()=>localStorage.setItem("rge_labels",JSON.stringify(S));
function show(){const r=R[i],s=S[r.item]||{};$("n").textContent="item "+r.item+" ("+(i+1)+"/"+R.length+")";
$("t").textContent=r.type;$("q").textContent=r.question;$("a").textContent=r.answer;$("g").textContent=r.gold_answer;
$("p").textContent=r.passages_shown;$("p").scrollTop=0;$("note").value=s.note||"";
document.querySelectorAll("button[data-k]").forEach(b=>b.classList.toggle("on",s[b.dataset.k]===b.dataset.v));
$("d").textContent=R.filter(x=>S[x.item]&&S[x.item].f&&S[x.item].c).length+"/"+R.length}
document.querySelectorAll("button[data-k]").forEach(b=>b.onclick=()=>{const s=S[R[i].item]=S[R[i].item]||{};
s[b.dataset.k]=b.dataset.v;save();show()});
$("note").oninput=e=>{(S[R[i].item]=S[R[i].item]||{}).note=e.target.value;save()};
$("prev").onclick=()=>{if(i>0){i--;show()}};$("next").onclick=()=>{if(i<R.length-1){i++;show()}};
$("exp").onclick=()=>{const q=v=>'"'+String(v||"").replace(/"/g,'""')+'"';
const csv="item,human_faithful,human_correct,note\\n"+R.map(r=>{const s=S[r.item]||{};return [r.item,s.f,s.c,s.note].map(q).join(",")}).join("\\n");
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\\ufeff"+csv],{type:"text/csv"}));
a.download="rge_labels.csv";a.click()};show();
</script></html>"""


def page(review: Path, out: Path) -> int:
    """The rows with an empty label, one per screen; the judge's columns are never in the blind copy."""
    rows = [{c: r[c] for c in SHOWN} for r in read(review / BLIND)
            if not (r["human_faithful"].strip() and r["human_correct"].strip())]
    out.write_text(PAGE.replace("__ROWS__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    return len(rows)


def fill(review: Path, labels: Path) -> int:
    """Copies the page's export into the blind copy's empty cells; a cell already labelled is never overwritten."""
    blind = read(review / BLIND)
    by_item = {r["item"]: r for r in blind}
    n = 0
    for x in read(labels):
        if x["item"] not in by_item:
            raise SystemExit(f"item {x['item']} is not in {BLIND}")
        r = by_item[x["item"]]
        for k in LABELS:
            val = x[k].strip()
            if val not in ("", "0", "1"):
                raise SystemExit(f"item {x['item']} {k}: {val!r} is not 1, 0 or empty")
            if val and not r[k].strip():
                r[k], n = val, n + 1
        if x["note"].strip() and not r["note"].strip():
            r["note"] = x["note"].strip()
    write(review / BLIND, blind, list(blind[0]))
    return n


def selftest() -> None:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cols = ["item", "run", "qid", "type", "question", "passages_shown", "answer", "gold_answer",
                "judge_faithful", "judge_correct", "human_faithful (1/0)", "human_correct (1/0)", "note"]
        rows = [dict(zip(cols, [str(i), "R1a", f"q{i}", "factoid", f"Q{i}?", "P", "A", "G", f, c, "", "", ""]))
                for i, f, c in ((1, "1", "0"), (2, "0", "1"))]
        write(d / SHEET, rows, cols)
        assert make(d) == 2
        header = (d / BLIND).read_text(encoding="utf-8-sig").splitlines()[0]
        assert "judge" not in header, header  # the person never sees the judge's verdict
        b = read(d / BLIND)
        b[0]["human_faithful"], b[0]["human_correct"], b[0]["note"] = "1", "0", "n"
        write(d / BLIND, b, list(b[0]))
        assert merge(d) == 2
        s = read(d / SHEET)
        assert (s[0]["human_faithful (1/0)"], s[0]["human_correct (1/0)"], s[1]["human_correct (1/0)"]) == ("1", "0", "")
        assert (s[0]["note"], s[1]["note"]) == ("n", "")
        assert [(r["judge_faithful"], r["judge_correct"]) for r in s] == [("1", "0"), ("0", "1")]  # judge columns untouched
        done = (d / SHEET).read_bytes()
        for change, why in (({"answer": "B"}, "answer differs"), ({"passages_shown": "P2"}, "passages_shown differs"),
                            ({"gold_answer": "G2"}, "gold_answer differs"), ({"human_correct": "1"}, "the sheet says 0"),
                            ({"note": "n2"}, "the sheet says n")):
            write(d / BLIND, [{**b[0], **change}, b[1]], list(b[0]))
            try:
                merge(d)
                raise AssertionError(f"{change} accepted")
            except SystemExit as e:
                assert why in str(e), e
            assert (d / SHEET).read_bytes() == done
        write(d / BLIND, [{**b[0], "human_correct": "", "note": ""}, b[1]], list(b[0]))
        assert merge(d) == 1 and (d / SHEET).read_bytes() == done  # an empty cell is skipped, it erases nothing
        b[1]["human_correct"] = "yes"
        write(d / BLIND, b, list(b[0]))
        try:
            merge(d)
            raise AssertionError("bad label accepted")
        except SystemExit as e:
            assert "not 1, 0 or empty" in str(e)
        try:
            make(d)
            raise AssertionError("existing blind copy overwritten")
        except SystemExit as e:
            assert "exists" in str(e)
        b[1]["human_correct"] = ""
        write(d / BLIND, b, list(b[0]))
        assert page(d, d / "p.html") == 1  # item 1 is fully labelled, item 2 is not
        html = (d / "p.html").read_text(encoding="utf-8")
        assert '"Q2?"' in html and '"Q1?"' not in html and "judge" not in html
        write(d / "l.csv", [{"item": "1", "human_faithful": "0", "human_correct": "", "note": ""},
                            {"item": "2", "human_faithful": "1", "human_correct": "1", "note": "x"}],
              ["item", "human_faithful", "human_correct", "note"])
        assert fill(d, d / "l.csv") == 2  # item 1 keeps its labelled 1; item 2's two empty cells are filled
        b = read(d / BLIND)
        assert (b[0]["human_faithful"], b[1]["human_faithful"], b[1]["human_correct"], b[1]["note"]) == ("1", "1", "1", "x")
    print("selftest ok")


if __name__ == "__main__":
    if "--enriched" in sys.argv:
        sys.argv.remove("--enriched")
        REVIEW /= "enriched"
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "make":
        print(f"wrote {REVIEW / BLIND}: {make(REVIEW)} rows, judge columns left out")
    elif cmd == "merge":
        print(f"merged {merge(REVIEW)} labels into {REVIEW / SHEET}")
    elif cmd == "page":
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.gettempdir()) / "rge_label_page.html"
        print(f"wrote {out}: {page(REVIEW, out)} items to label")
    elif cmd == "fill" and len(sys.argv) > 2:
        print(f"filled {fill(REVIEW, Path(sys.argv[2]))} empty cells of {REVIEW / BLIND}")
    elif cmd == "--selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
