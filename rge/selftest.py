"""Hand-computed checks of the metric code. Runs offline in a few seconds; every expected value is worked out in the
comments, not computed by the code under test."""
import math

from pydantic import ValidationError

from .common import Evidence, Question, chunk_text, hits, load_golden, parse_json
from .harness import (cohen_kappa, evidence_pieces, generation_metrics, paired_p, ranking, retrieval_metrics,
                      retrieve_all, score_run, wilson)
from .retrieve import rrf


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-4)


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

    # both verdicts say true, but the faithfulness reply was cut at the token limit: a judge failure, never a pass
    reply = lambda text, ok=True: {"text": text, "ok": ok, "stop": "end_turn" if ok else "max_tokens"}
    one = lambda ok: score_run([qs[0]], "R1a", {"R1a__a": reply("A")}, {"R1a__a__f": reply('{"faithful": true}', ok),
                               "R1a__a__c": reply('{"correct": true}')}, {"R1": {"a": [0]}})["a"]
    assert one(True)["pass"] and not one(True)["judge_error"]
    assert not one(False)["pass"] and one(False)["judge_error"] and one(False)["faithful"] is None

    # po = 3/4, pe = .5*.25 + .5*.75 = .5, kappa = (.75 - .5) / .5 = .5
    assert close(cohen_kappa([True, True, False, False], [True, False, False, False]), 0.5)
    assert math.isnan(cohen_kappa([True, True], [True, True]))  # pe = 1: 0/0, not perfect agreement
    # passes of 140: R1 100, 101 and 102 (mean 101), R3 101
    assert ranking({"R1": (100 / 140 + 101 / 140 + 102 / 140) / 3, "R2": 95 / 140, "R3": 101 / 140, "R4": 83 / 140}) == "R1 = R3 > R2 > R4"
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

    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1} and parse_json("no json") is None and parse_json("[1]") is None
    assert parse_json('{"a": 1} for z_{u,c}') == parse_json('for z_{u,c}: {"a": 1}') == {"a": 1}  # braces that are not JSON
    assert parse_json('{"a": 0} Actually, no: {"a": 1}') == {"a": 1} and parse_json('{"a": "x""}') is None

    golden = load_golden()  # the committed top-10 lists serve the committed questions and no others
    assert len(retrieve_all(golden)["R1"][golden[0].id]) == 10
    try:
        retrieve_all([golden[0].model_copy(update={"question": golden[1].question})] + golden[1:])
        raise AssertionError("lists of another question reused")
    except SystemExit as e:
        assert "retrieval.json" in str(e)
    try:
        Question.model_validate({**q("z", "factoid").model_dump(), "extra": 1})
        raise AssertionError("unknown field accepted")
    except ValidationError:
        pass
    print("selftest ok")
