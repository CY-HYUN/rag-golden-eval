"""Hand-computed checks of the metric code. Runs offline in a few seconds; every expected value is worked out in the
comments, not computed by the code under test."""
import contextlib
import io
import json
import math
import tempfile
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from . import harness
from .common import Evidence, Question, chunk_text, hits, parse_json
from .harness import (cell, cohen_kappa, evidence_pieces, generation_metrics, paired_p, ranking, rejudge_faith,
                      retrieval_metrics, retrieve_all, score_run, wilson)
from .retrieve import RUNGS, rrf


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-4)


def reply(text, ok=True):
    return {"text": text, "ok": ok, "stop": "end_turn" if ok else "max_tokens"}


def check_files(q: Question) -> None:
    """The two steps that read back a file they wrote, in a temporary folder: no model, no index, no corpus."""
    cs = [{"id": "A#0", "paper_id": "A", "text": "x"}]
    with tempfile.TemporaryDirectory() as d, mock.patch.multiple(harness, RESULTS=Path(d), chunks=lambda: cs), \
            mock.patch.dict(RUNGS, {"R1": lambda question, k: [0]}, clear=True):
        assert retrieve_all([q]) == {"R1": {"a": [0]}}
        RUNGS["R1"] = None  # from here on the lists can only come from the file
        assert retrieve_all([q]) == {"R1": {"a": [0]}}
        for question, text in (("another?", "x"), ("?", "y")):
            cs[0]["text"] = text
            try:
                retrieve_all([q.model_copy(update={"question": question})])
                raise AssertionError("lists of another question or chunk reused")
            except SystemExit as e:
                assert "retrieval.json" in str(e)

    # rubric v2 on one question that every run answered and v1 passed: R2's reply is cut off, so 5 of 6 stay faithful.
    # The only label agrees with both rubrics (kappa 0/0), and the noise line of an earlier paid run is in the file
    answered = {"id": "a", "type": "factoid", "answer": "A", "gen_ok": True, "abstained": False, "faithful": True, "correct": True,
                "judge_error": False}
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), mock.patch.multiple(
            harness, RESULTS=Path(d), REVIEW=Path(d), chunks=lambda: cs, load_golden=lambda: [q],
            retrieve_all=lambda qs: {rung: {"a": [0]} for rung in ("R1", "R2", "R3", "R4")},
            run_batch=lambda reqs, *a, **k: {c: reply('{"faithful": true}', ok=not c.startswith("R2")) for c in reqs}):
        for run in harness.RUNS_PLAN[1:]:
            (Path(d) / f"{run}.jsonl").write_text(json.dumps(answered) + "\n", encoding="utf-8")
        (Path(d) / "judge_calibration.csv").write_text("run,qid,judge_faithful,human_faithful (1/0)\nR1a,a,1,1\n", encoding="utf-8")
        md = Path(d) / "faithfulness_v2.md"
        md.write_text("Noise floor (3 flips)\n", encoding="utf-8")
        rejudge_faith()
        out = md.read_text(encoding="utf-8")
    assert "v2 faithful 5," in out and "v2 parse failures 1 " in out and "\nNoise floor (3 flips)\n" in out, out
    assert out.count("agreement 1/1, kappa undefined, every label is the same") == 2 and "nan" not in out, out


def check_enriched() -> None:
    """The draw stratified by the judges' verdicts, on ten made-up items: no model, no index, no corpus."""
    opus_no, v2_no, haiku_no, sonnet_no, failed, labelled = "a", "b", "c", "k", "j", "i"
    ids = "abcdefghijk"
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), mock.patch.multiple(
            harness, RESULTS=Path(d), REVIEW=Path(d), passages=lambda ids: "IoU@0.3 by {a,b}@x.org", ENRICH_TAKE=(5, 5, 5, 2),
            load_golden=lambda: [Question(id=i, type="unanswerable", question="?", gold_answer="g", evidence=[],
                                          source_papers=["A"], machine_check="test") for i in ids]):
        jsonl = lambda name, rows: (Path(d) / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        for run in harness.RUNS_PLAN[1:]:
            jsonl(f"{run}.jsonl", [{"id": i, "type": "unanswerable", "answer": "A", "retrieved": [0], "judge_error": i == failed,
                                    "faithful": None if i == failed else i != opus_no, "correct": None if i == failed else True}
                                   for i in ids if run == "R2"])
        jsonl("faithfulness_v2.jsonl", [{"run": "R2", "id": i, "v2": i not in (opus_no, v2_no)} for i in ids])
        jsonl("judge_sensitivity.jsonl", [{"run": "R2", "id": i, "sonnet": {"faithful": i != sonnet_no}, "haiku": {"faithful": i != haiku_no}}
                                          for i in ids])
        (Path(d) / "judge_calibration.csv").write_text(f"run,qid\nR1a,{labelled}\n", encoding="utf-8")
        # i's question is on the first sheet (from another run) and j has no verdict: a and b sit alone in their strata,
        # c and k share one, d to h (5) agree everywhere and 2 of them are drawn
        rows = harness.calibration_draw_enriched()
        by = {r["id"]: (r["stratum"], r["weight"]) for r in rows}
        assert by.pop("a") == ("v1 unfaithful", 1) and by.pop("b") == ("v2 unfaithful", 1), by
        assert by.pop("c") == by.pop("k") == ("another judge unfaithful", 1) and len(by) == 2 and set(by) <= set("defgh"), by
        assert set(by.values()) == {("all faithful", 2.5)}, by
        assert [r["id"] for r in rows] == [r["id"] for r in harness.calibration_draw_enriched()]
        grouped = lambda seq: len([1 for x, y in zip(seq, seq[1:]) if x != y]) == len(set(seq)) - 1
        assert not grouped([r["stratum"] for r in rows]), rows  # the order must not give the stratum away
        harness.calibration_sheet_enriched()
        sheet = Path(d) / "enriched" / "judge_calibration.csv"
        got = harness.read_sheet(sheet)
        assert [r["qid"] for r in got] == [r["id"] for r in rows] and {r["qid"]: r["judge_faithful"] for r in got}["a"] == "0", got
        assert {r["passages_shown"] for r in got} == {"IoU@0.3 by [e-mail]"}, got
        try:
            harness.calibration_sheet_enriched()
            raise AssertionError("existing sheet overwritten")
        except SystemExit as e:
            assert "exists" in str(e)
        # the person fails a, b and one of the two of weight 2.5 on faithfulness, and a on correctness (the judge passed it)
        heavy = min(set(by))
        for unlabelled, why in ((6, "0 of 6"), (1, "5 of 6"), (0, "")):
            text = [list(got[0])] + [[*r.values()][:10] + (["", ""] if n < unlabelled else
                    [int(r["qid"] not in ("a", "b", heavy)), int(r["qid"] != "a")]) + [*r.values()][12:] for n, r in enumerate(got)]
            sheet.write_text("\n".join(",".join(map(str, r)) for r in text), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                try:
                    harness.calibrate_enriched()
                    assert not why, "partly labelled sheet scored"
                except SystemExit as e:
                    assert why and why in str(e), e
        v1, v2, correct, flips = printed.getvalue().splitlines()
        # population 1 + 1 + 2 + 5 = 9. v1 is wrong on b and the heavy one (3.5), v2 on the heavy one (2.5), of 4.5 failed
        assert "agreement 61.1%" in v1 and "v2 unfaithful 0/1" in v1 and "catches 22.2%" in v1, v1
        assert "agreement 72.2%" in v2 and "all faithful 1/2" in v2 and "catches 44.4%" in v2, v2
        assert "agreement 88.9%" in correct and "1 of the 1" in flips, (correct, flips)
    # weights 1, 1 and 8; the judge is right on the first and the last: 9 of 10, not 2 of 3
    assert close(harness.weighted_agreement([(1, True, True), (1, True, False), (8, False, False)]), 0.9)


def run() -> None:
    # four chunks: A[0,100) A[80,180) B[0,100) A[300,400)
    cs = [{"paper_id": "A", "start": 0, "end": 100}, {"paper_id": "A", "start": 80, "end": 180},
          {"paper_id": "B", "start": 0, "end": 100}, {"paper_id": "A", "start": 300, "end": 400}]
    ev = lambda p, s, e: Evidence(paper_id=p, start=s, end=e, quote="x")
    assert hits(cs[1], ev("A", 95, 115)) and not hits(cs[0], ev("A", 95, 115))  # 20 vs 5 of 20 chars covered
    assert not hits(cs[2], ev("A", 0, 10))  # other paper
    golds = [[ev("A", 90, 100)],                      # Q1: c0 and c1 both cover it
             [ev("A", 310, 320), ev("B", 50, 60)],    # Q2: c3 covers the first, c2 the second
             [ev("A", 95, 115)]]                      # Q3: only c1 covers >= 50%
    ranked = [[2, 1, 0], [3, 0, 2], [0, 2]]
    # Q1: first hit at rank 2 (c1); c0 at rank 3 hits the same span, no second gain. DCG 1/log2(3)=0.63093, IDCG 1
    # Q2: hits at ranks 1 and 3. DCG 1 + 1/log2(4) = 1.5, IDCG 1 + 1/log2(3) = 1.63093 -> 0.91972
    # Q3: c0 covers 5 of 20 chars, below half: no hit
    m = retrieval_metrics(ranked, golds, k_list=(1, 5), cs=cs)
    assert close(m["recall@1"], 1 / 3) and close(m["recall@5"], 2 / 3), m
    assert close(m["mrr@10"], (0.5 + 1 + 0) / 3), m
    assert close(m["ndcg@10"], (0.63093 + 0.91972 + 0) / 3), m

    # spans Q2 asks for: c3 and c2 in the top 5 -> 2; only c3 -> 1; c2 at rank 6 is outside; two chunks on one span count once
    assert [evidence_pieces(golds[1], r, cs) for r in ([3, 0, 2], [3, 0], [3, 0, 1, 0, 1, 2], [])] == [2, 1, 1, 0]
    assert evidence_pieces(golds[0], [0, 1], cs) == 1

    def q(i, t):
        return Question(id=i, type=t, question="?", gold_answer="g", evidence=[] if t == "unanswerable" else [ev("A", 0, 5)],
                        source_papers=["A"], machine_check="test")
    qs = [q("a", "factoid"), q("b", "factoid"), q("c", "unanswerable"), q("d", "list"), q("e", "unanswerable"), q("f", "negation")]
    rec = lambda ok, ab, f, c, je=False: {"gen_ok": ok, "abstained": ab, "faithful": f, "correct": c, "judge_error": je}
    recs = {"a": rec(True, False, True, True),        # pass
            "b": rec(True, False, False, True),       # correct but unfaithful: fail
            "c": rec(True, True, None, None),         # unanswerable, abstained: pass
            "d": rec(False, False, None, None),       # generation failed: fail, still in the denominator
            "e": rec(True, False, False, False),      # unanswerable, answered: fail
            "f": rec(True, False, None, True, True)}  # judge reply unparseable: fail
    g = generation_metrics(qs, recs)
    assert close(g["GAA"], 2 / 6) and g["N"] == 6 and g["answered"] == 4, g
    assert close(g["faithfulness"], 1 / 4) and close(g["correctness"], 3 / 4), g  # a,b,e,f answered
    assert close(g["abstention_acc"], 1 / 2) and close(g["false_abstention"], 0) and g["gen_failures"] == 1, g
    assert g["judge_failures"] == 1, g
    g = generation_metrics([qs[0]], {"a": rec(True, True, None, None)})  # nothing answered: 0/0 is no number
    assert g["faithfulness"] is None and g["correctness"] is None and g["false_abstention"] == 1, g

    # both verdicts say true, but one of the two replies was cut at the token limit: a judge failure, never a pass
    one = lambda f_ok, c_ok: score_run([qs[0]], "R1a", {"R1a__a": reply("A")}, {"R1a__a__f": reply('{"faithful": true}', f_ok),
                                       "R1a__a__c": reply('{"correct": true}', c_ok)}, {"R1": {"a": [0]}})["a"]
    assert one(True, True)["pass"] and not one(True, True)["judge_error"]
    for r, cut in ((one(False, True), "faithful"), (one(True, False), "correct")):
        assert not r["pass"] and r["judge_error"] and r[cut] is None, r

    # po = 3/4, pe = .5*.25 + .5*.75 = .5, kappa = (.75 - .5) / .5 = .5
    assert close(cohen_kappa([True, True, False, False], [True, False, False, False]), 0.5)
    assert math.isnan(cohen_kappa([True, True], [True, True]))  # pe = 1: 0/0, not perfect agreement
    assert cell(float("nan")) == cell(None) == "-" and cell(0.0) == "0.000"
    # passes of 140: R1 100, 101 and 102 (mean 101), R3 101
    assert ranking({"R1": (100 / 140 + 101 / 140 + 102 / 140) / 3, "R2": 95 / 140, "R3": 101 / 140, "R4": 83 / 140}) == "R1 = R3 > R2 > R4"
    assert ranking({"R1": (95 / 140 + 96 / 140 + 97 / 140) / 3, "R3": 96 / 140}) == "R1 = R3"  # equal, but not as floats
    # Wilson, z = 1.96: 101/140 -> p = .7214, centre .7155, half-width .0735 -> (.6420, .7890);
    # 0/10 -> centre = half-width = .1387 -> (0, .2775)
    assert paired_p(0, 0) == paired_p(4, 4) == 1 and paired_p(0, 5) == paired_p(5, 0) == 2 / 32 and paired_p(1, 4) == 12 / 32
    lo, hi = wilson(101, 140)
    assert math.isclose(lo, 0.6420, abs_tol=1e-3) and math.isclose(hi, 0.7890, abs_tol=1e-3), (lo, hi)
    lo, hi = wilson(0, 10)
    assert close(lo, 0.0) and math.isclose(hi, 0.2775, abs_tol=1e-3), (lo, hi)
    # 1: 1/61 + 1/62 = .032522 · 3: 1/63 + 1/61 = .032266 · 2: 1/62
    assert rrf([1, 2, 3], [3, 1]) == [1, 3, 2]

    text = " ".join(f"w{i}" for i in range(500))
    ch = chunk_text("P", text)
    assert len(ch) == 3 and ch[1]["text"].split()[0] == "w200" and ch[1]["text"].split()[-1] == "w449", ch[1]
    assert all(text[c["start"]:c["end"]] == c["text"] for c in ch) and ch[-1]["text"].split()[-1] == "w499"

    a = lambda text: parse_json(text, "a")
    assert a('```json\n{"a": 1}\n```') == {"a": 1} and a("no json") is None and a("[1]") is None and a('{"b": 1}') is None
    assert a('{"a": 1} for z_{u,c}') == a('for z_{u,c}: {"a": 1}') == {"a": 1}  # braces that are not JSON
    assert a('{"a": 1} for x^{}') == a('{"a": 1} with {"lr": 0.1}') == {"a": 1}  # JSON, but not the object asked for
    assert a('{"a": 0} Actually, no: {"a": 1}') == {"a": 1} and a('{"a": "x""}') is None
    # withdrawn, and the correction cannot be read
    assert a('{"a": 1} Actually, no: {"a": 0, "b": "x""}') is None and a("""{"a": 1} Actually, no: {'a': 0}""") is None
    # the correction lost its colon, or stops at the key; the key named in prose or as a subscript corrects nothing
    assert a('{"a": 1} then {"a" 0}') is a('{"a": 1} then {"a"') is a('{"a": true} then {"b": 1, "a" false}') is None
    assert a('{"a": 1} I set "a" to 1 as x_{a} holds') == {"a": 1} and a('{"a": 1} then {"a" 0} so {"a": 0}') is None
    assert a('{"a": 1, "b": "it says \\"a\\": 0"}') == {"a": 1, "b": 'it says "a": 0'}  # quoted inside a string: one object

    check_files(qs[0])
    check_enriched()
    try:
        Question.model_validate({**q("z", "factoid").model_dump(), "extra": 1})
        raise AssertionError("unknown field accepted")
    except ValidationError:
        pass
    print("selftest ok")
