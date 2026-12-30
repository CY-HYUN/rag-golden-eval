"""The evaluation harness: retrieval metrics, generation, the judge, GAA, the results table, judge calibration.

Generation metrics follow the design doc, section 5.2. A failed generation or an unparseable judge reply is a
recorded failure that counts against the question; nothing is skipped or defaulted to a pass."""
import csv
import json
import math
import random
import re
import subprocess

from .common import (EMB_MODEL, EMB_REV, GEN_MODEL, GOLDEN, JUDGE_MODEL, RERANK_MODEL, RERANK_REV, RESULTS, REVIEW,
                     ROOT, TOP_K_GEN, Question, chunks, hits, key_of, load_golden, params, parse_json, run_batch, sha256)

ABSTAIN = "NOT_IN_CONTEXT"
GEN_SYSTEM = (
    "You answer questions about recent machine-learning research papers. When context passages are given, base "
    "the answer on them. Answer in one to three sentences. If you cannot answer the question reliably, reply with "
    f"exactly {ABSTAIN} and nothing else.")

RUBRIC_VERSION = "v1"
FAITH_SYSTEM = (
    "You check whether an answer is supported by the context passages it was written from. Faithful means every "
    "factual claim in the answer is stated in, or follows directly from, the passages. A claim that is plausible but "
    "not in the passages makes the answer unfaithful. Citation markers such as [2] and wording differences do not "
    "matter. Example: passages say 'trained on 8 GPUs for 3 days'; answer 'trained on 8 A100 GPUs' is unfaithful "
    "(A100 is not stated). Reply with one JSON object only: "
    '{"faithful": true or false, "unsupported": "the first unsupported claim, or empty"}')
# Rubric v2, faithfulness only (2026-10-11). Written after a person's labels showed the v1 judge passing three answers
# the person failed (hedged list, partial answer, component list), so agreement on those same 30 items is in-sample.
FAITH_SYSTEM_V2 = (
    "You check whether an answer is supported by the context passages it was written from. Faithful means every "
    "factual claim in the answer is stated in, or follows directly from, the passages. Check each named item, number, "
    "method, component and qualifier on its own: if any one of them is not in the passages, the answer is unfaithful. "
    "A hedged guess ('likely', 'probably', 'may be') about something the passages do not state is still a claim. "
    "A statement about what the passages do or do not say must itself be true of the passages. Expanding an acronym "
    "the passages do not expand is a claim. Citation markers such as [2] and wording differences do not matter. "
    "Example: passages say 'trained on 8 GPUs for 3 days'; answer 'trained on 8 A100 GPUs' is unfaithful (A100 is not "
    "stated). Reply with one JSON object only: "
    '{"faithful": true or false, "unsupported": "the first unsupported claim, or empty"}')
CORRECT_SYSTEM = (
    "You compare a candidate answer with a reference answer to the same question. Correct means the candidate states "
    "the reference's key facts and contradicts none of them; extra detail is fine unless it contradicts. If the "
    "reference lists several items, the candidate must give all of them. A candidate that declines to answer is "
    "incorrect. Example: reference 'BLEU rose from 31.2 to 33.0'; candidate 'BLEU improved by about 1.8 points' is "
    "correct; candidate 'BLEU improved' is incorrect (key number missing). Reply with one JSON object only: "
    '{"correct": true or false, "why": "one short sentence"}')

RUNS_PLAN = ["R0", "R1a", "R1b", "R1c", "R2", "R3", "R4"]  # R1 three times on identical input: the noise floor


# ---------------------------------------------------------------- prompts

def passages(ids: list[int]) -> str:
    if not ids:
        return "Context passages: none."
    cs = chunks()
    return "Context passages:\n" + "\n\n".join(f"[{n}] (arXiv {cs[i]['paper_id']}) {cs[i]['text']}" for n, i in enumerate(ids, 1))


def gen_request(question: str, ids: list[int]) -> dict:
    # between_tools: Sonnet 5.5's way to answer without a thinking pass. Judges keep their default thinking.
    return params(GEN_MODEL, GEN_SYSTEM, f"{passages(ids)}\n\nQuestion: {question}", 1024, "high") | {"thinking": {"type": "between_tools"}}


def faith_request(question: str, ids: list[int], answer: str, model: str = JUDGE_MODEL, system: str = FAITH_SYSTEM) -> dict:
    return params(model, system, f"{passages(ids)}\n\nQuestion: {question}\n\nAnswer: {answer}", 3000, "low")


def correct_request(question: str, gold: str, answer: str, model: str = JUDGE_MODEL) -> dict:
    return params(model, CORRECT_SYSTEM,
                  f"Question: {question}\n\nReference answer: {gold}\n\nCandidate answer: {answer}", 3000, "low")


def abstained(text: str) -> bool:
    return text.strip().startswith(ABSTAIN)


def verdict(reply: dict, key: str) -> dict | None:
    """The judge's JSON object with `key`, or None (a judge failure) when the reply did not end normally or does not parse."""
    return parse_json(reply["text"], key) if reply["ok"] else None


# ---------------------------------------------------------------- metrics (pure functions; see selftest)

def retrieval_metrics(ranked: list[list[int]], golds: list[list], k_list=(5, 10), cs: list[dict] | None = None) -> dict:
    """ranked[q]: chunk indexes best first; golds[q]: that question's Evidence list (answerable questions only).
    recall@k: at least one gold span hit in the top k. MRR@10: 1/rank of the first hit. nDCG@10: binary gain, each
    gold span counted once (at the first chunk that hits it), ideal = min(#gold spans, 10) hits at the top."""
    cs = cs or chunks()
    out = {f"recall@{k}": 0.0 for k in k_list} | {"mrr@10": 0.0, "ndcg@10": 0.0}
    for r, gold in zip(ranked, golds):
        seen, gains = set(), []
        for i in r[:10]:
            new = {j for j, ev in enumerate(gold) if j not in seen and hits(cs[i], ev)}
            seen |= new
            gains.append(1.0 if new else 0.0)
        first = next((n for n, g in enumerate(gains, 1) if g), None)
        for k in k_list:
            out[f"recall@{k}"] += any(gains[:k])
        out["mrr@10"] += 1.0 / first if first else 0.0
        idcg = sum(1 / math.log2(n + 1) for n in range(1, min(len(gold), 10) + 1))
        out["ndcg@10"] += sum(g / math.log2(n + 1) for n, g in enumerate(gains, 1)) / idcg
    return {k: v / len(golds) for k, v in out.items()}


def score_question(q: Question, rec: dict) -> bool:
    """GAA pass rule (design doc 2.3)."""
    if q.type == "unanswerable":
        return rec["gen_ok"] and rec["abstained"]
    return rec["gen_ok"] and not rec["abstained"] and rec["faithful"] is True and rec["correct"] is True


def generation_metrics(qs: list[Question], recs: dict[str, dict]) -> dict:
    ans = [q for q in qs if q.type != "unanswerable"]
    una = [q for q in qs if q.type == "unanswerable"]
    answered = [q for q in qs if recs[q.id]["gen_ok"] and not recs[q.id]["abstained"]]
    pct = lambda n, d: n / d if d else None  # nothing to count: no number (null in summary.json, "-" in the tables)
    return {
        "N": len(qs), "answered": len(answered),
        "faithfulness": pct(sum(recs[q.id]["faithful"] is True for q in answered), len(answered)),
        "correctness": pct(sum(recs[q.id]["correct"] is True for q in answered), len(answered)),
        "correct_any_grounding": pct(sum(recs[q.id]["correct"] is True for q in ans), len(ans)),
        "abstention_acc": pct(sum(recs[q.id]["gen_ok"] and recs[q.id]["abstained"] for q in una), len(una)),
        "false_abstention": pct(sum(recs[q.id]["gen_ok"] and recs[q.id]["abstained"] for q in ans), len(ans)),
        "GAA": sum(score_question(q, recs[q.id]) for q in qs) / len(qs),
        "gen_failures": sum(not recs[q.id]["gen_ok"] for q in qs),
        "judge_failures": sum(recs[q.id]["judge_error"] for q in qs),
    }


def cell(v: float | None) -> str:
    return "-" if v is None or math.isnan(v) else f"{v:.3f}"


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """nan when both raters give every item the same one label: chance agreement is 1 and kappa is 0/0."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def kappa_text(a: list[bool], b: list[bool], accept: str = "") -> str:
    """Kappa in a sentence, with the threshold it is held against only when there is a value to hold against it."""
    k = cohen_kappa(a, b)
    return "undefined, every label is the same" if math.isnan(k) else f"{k:.2f}{accept}"


def ranking(gaa: dict[str, float]) -> str:
    """The rungs best first, with " = " between equal GAAs (rounded, since the R1 mean carries a float error)."""
    v = {r: round(x, 9) for r, x in gaa.items()}
    order = sorted(v, key=lambda r: -v[r])
    return order[0] + "".join((" = " if v[a] == v[b] else " > ") + b for a, b in zip(order, order[1:]))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for k passes in n. Covers question sampling only, not judge or run-to-run noise."""
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def paired_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p: how often a fair coin splits the questions that only one run passes at least this unevenly."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def paired() -> None:
    """The paired test between rungs, from the per-question passes in results/. No API calls."""
    pairs = [(a, b) for b in ("R2", "R3", "R4") for a in ("R1a", "R1b", "R1c")] + [("R3", "R4"), ("R3-rep", "R4-rep")]
    ok = {r: {j["id"]: j["pass"] for j in map(json.loads, (RESULTS / f"{r}.jsonl").read_text(encoding="utf-8").splitlines())}
          for r in {r for p in pairs for r in p}}
    print("| first | second | only the first passes | only the second passes | p |\n|---|---|---:|---:|---:|")
    for a, b in pairs:
        only_a, only_b = sum(ok[a][q] and not ok[b][q] for q in ok[a]), sum(ok[b][q] and not ok[a][q] for q in ok[a])
        print(f"| {a} | {b} | {only_a} | {only_b} | {paired_p(only_a, only_b):.3f} |")


def evidence_pieces(evidence: list, ranked: list[int], cs: list[dict]) -> int:
    """How many of a question's gold evidence spans the chunks shown to the generator (the top 5) cover."""
    return sum(any(hits(cs[c], ev) for c in ranked[:TOP_K_GEN]) for ev in evidence)


def evidence() -> None:
    """What reranking did to the gold evidence in the top 5, from the files in results/. No API calls."""
    cs, ret = chunks(), retrieve_all(load_golden())
    ok = {r: {j["id"]: j["pass"] for j in map(json.loads, (RESULTS / f"{r}.jsonl").read_text(encoding="utf-8").splitlines())}
          for r in ("R3", "R4")}
    asked = {q.id: len(q.evidence) for q in load_golden() if q.evidence}
    before, after = ({q.id: evidence_pieces(q.evidence, ret[r][q.id], cs) for q in load_golden() if q.evidence} for r in ("R3", "R4"))
    print(f"{len(asked)} answerable questions, hybrid (R3) -> hybrid + rerank (R4), gold evidence in the top {TOP_K_GEN}")
    print(f"some evidence before, none after: {sum(before[i] > 0 == after[i] for i in asked)}")
    print(f"none before, some after:          {sum(before[i] == 0 < after[i] for i in asked)}")
    lost = [i for i in ok["R3"] if ok["R3"][i] and not ok["R4"][i]]
    b, a = {i: before.get(i, 0) for i in lost}, {i: after.get(i, 0) for i in lost}
    part = [i for i in lost if 0 < a[i] < b[i]]
    print(f"\n{len(lost)} questions pass with R3 and fail with R4. Of these, reranking left")
    print(f"no evidence, where there was some: {sum(b[i] > 0 == a[i] for i in lost)}")
    print(f"only part of the evidence:         {len(part)} (evidence spans the question asks for: {[asked[i] for i in part]})")
    print(f"as much evidence as before, or more: {sum(a[i] >= b[i] for i in lost)}")


# ---------------------------------------------------------------- the ladder

def check_frozen() -> str:
    """Refuse to measure unless the golden set's hash file matches the file and is committed unchanged."""
    h = sha256(GOLDEN)
    rec = (ROOT / "data" / "golden_set_v1.sha256").read_text().split()[0]
    if h != rec:
        raise SystemExit(f"golden set hash {h} != recorded {rec}: edit means golden_set_v2 and a full re-run")
    tracked = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", "data/golden_set_v1.jsonl",
                              "data/golden_set_v1.sha256"]).returncode == 0
    if not tracked or not subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch",
                                          "data/golden_set_v1.jsonl", "data/golden_set_v1.sha256"],
                                         capture_output=True).returncode == 0:
        raise SystemExit("golden set and its hash must be committed before the first measurement")
    return h


def retrieve_all(qs: list[Question]) -> dict[str, dict[str, list[int]]]:
    """The top 10 of every rung per question, from results/retrieval.json when it was made from the same questions,
    chunks and settings. A change to the retrieval code itself does not show in that hash: delete the file after one."""
    from . import retrieve as r
    path = RESULTS / "retrieval.json"
    inputs = key_of({"questions": [[q.id, q.question] for q in qs], "chunks": [[c["id"], c["text"]] for c in chunks()],
                     "settings": [r.RRF_K, r.FUSE_DEPTH, r.RERANK_DEPTH, r.BGE_QUERY, EMB_MODEL, EMB_REV, RERANK_MODEL, RERANK_REV]})
    if path.exists():
        out = json.loads(path.read_text())
        if out.pop("inputs", None) != inputs:
            raise SystemExit(f"{path}: made from other questions, chunks or settings; delete it to retrieve again")
        return out
    out = {rung: {q.id: f(q.question, 10) for q in qs} for rung, f in r.RUNGS.items()}
    path.write_text(json.dumps({"inputs": inputs, **out}), newline="\n")
    return out


def judge_all(qs, runs, gens, ret, model: str = JUDGE_MODEL):
    """Faithfulness (passages shown) and correctness (gold shown) for every answered question. R0 shows no
    passages, so an R0 answer has nothing to be faithful to and is unfaithful by definition, without a call."""
    reqs = {}
    for run in runs:
        for q in qs:
            g = gens[f"{run}__{q.id}"]
            if not g["ok"] or abstained(g["text"]):
                continue
            ids = ret[run[:2]][q.id][:TOP_K_GEN] if run != "R0" else []
            if ids:
                reqs[f"{run}__{q.id}__f"] = faith_request(q.question, ids, g["text"], model)
            reqs[f"{run}__{q.id}__c"] = correct_request(q.question, q.gold_answer, g["text"], model)
    tag = f"judge-{RUBRIC_VERSION}" + ("" if model == JUDGE_MODEL else f"-{model}")
    return run_batch(reqs, tag, est_out=600, use_cache=True)


def score_run(qs, run, gens, judged, ret) -> dict[str, dict]:
    """Per-question records of one run: the answer, the two verdicts and the GAA pass."""
    recs = {}
    for q in qs:
        g = gens[f"{run}__{q.id}"]
        rec = {"id": q.id, "type": q.type, "answer": g["text"], "gen_ok": g["ok"], "gen_stop": g["stop"],
               "abstained": g["ok"] and abstained(g["text"]), "faithful": None, "correct": None, "judge_error": False,
               "retrieved": ret[run[:2]][q.id] if run != "R0" else []}
        if rec["gen_ok"] and not rec["abstained"]:
            fr = judged[f"{run}__{q.id}__f"] if run != "R0" else None
            cr = judged[f"{run}__{q.id}__c"]
            fv = verdict(fr, "faithful") if fr else {"faithful": False}  # R0: no passages, see judge_all
            cv = verdict(cr, "correct")
            rec["faithful"] = fv.get("faithful") if fv else None
            rec["correct"] = cv.get("correct") if cv else None
            rec["judge_error"] = not isinstance(rec["faithful"], bool) or not isinstance(rec["correct"], bool)
            rec["judge_why"] = [(fv or {}).get("unsupported"), (cv or {}).get("why")]
        rec["pass"] = score_question(q, rec)
        recs[q.id] = rec
    return recs


def measure(runs: list[str] = RUNS_PLAN, gen_tag: str = "generate-v1", suffix: str = "") -> None:
    """The ladder. With a suffix: a repeat of some runs (new generation batch), written next to the originals as
    results/<run><suffix>.jsonl and added to summary.json; the judge cache serves only identical answers."""
    golden_hash = check_frozen()
    qs = load_golden()
    RESULTS.mkdir(exist_ok=True)
    ret = retrieve_all(qs)
    gen_reqs = {f"{run}__{q.id}": gen_request(q.question, ret[run[:2]][q.id][:TOP_K_GEN] if run != "R0" else [])
                for run in runs for q in qs}
    gens = run_batch(gen_reqs, gen_tag, est_out=200, use_cache=False)
    judged = judge_all(qs, runs, gens, ret)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    path = RESULTS / "summary.json"
    summary = json.loads(path.read_text()) if suffix else {"golden_sha256": golden_hash, "commit": commit,
        "gen_model": GEN_MODEL, "judge_model": JUDGE_MODEL, "rubric": RUBRIC_VERSION, "top_k_gen": TOP_K_GEN, "runs": {}}
    if suffix:
        summary.setdefault("repeats", {})[suffix] = {"runs": runs, "gen_tag": gen_tag, "commit": commit}
    answerable = [q for q in qs if q.type != "unanswerable"]
    summary["n_answerable"] = len(answerable)
    for run in runs:
        recs = score_run(qs, run, gens, judged, ret)
        (RESULTS / f"{run}{suffix}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs.values()),
                                                      encoding="utf-8", newline="\n")
        m = generation_metrics(qs, recs)
        if run != "R0":
            m |= retrieval_metrics([ret[run[:2]][q.id] for q in answerable], [q.evidence for q in answerable])
        m["batches"] = sorted({gens[f"{run}__{q.id}"].get("batch", "") for q in qs} - {""})
        summary["runs"][run + suffix] = m
    summary["judge_batches"] = sorted(set(summary.get("judge_batches", [])) | {v.get("batch", "") for v in judged.values()} - {""})
    path.write_text(json.dumps(summary, indent=1, allow_nan=False), newline="\n")
    calibration_sheet(qs, ret)
    report()


# ---------------------------------------------------------------- judge sensitivity

JUDGE_ALT = ["claude-sonnet-5-5", "claude-haiku-4-5-20251001"]


def judge_sensitivity(models: list[str] = JUDGE_ALT) -> None:
    """Re-judge the committed answers of R1a-R4 with other judge models (same rubric, same effort where the model
    takes it), then: GAA per judge and rung, agreement with the Opus judge on the per-item verdicts (exact match
    and Cohen's kappa), and whether the best rung changes. R0 answered nothing, so it is the same under any judge."""
    qs = load_golden()
    s = json.loads((RESULTS / "summary.json").read_text())
    runs = [r for r in RUNS_PLAN if r != "R0"]
    ret = retrieve_all(qs)
    base = {run: {r["id"]: r for r in map(json.loads, (RESULTS / f"{run}.jsonl").read_text(encoding="utf-8").splitlines())}
            for run in runs}
    gens = {f"{run}__{qid}": {"ok": r["gen_ok"], "text": r["answer"], "stop": r["gen_stop"]}
            for run, rs in base.items() for qid, r in rs.items()}
    verdicts, metrics, batches = {JUDGE_MODEL: base}, {JUDGE_MODEL: {run: s["runs"][run] for run in runs}}, {}
    for model in models:
        judged = judge_all(qs, runs, gens, ret, model)
        batches[model] = sorted({v.get("batch", "") for v in judged.values()} - {""})
        verdicts[model] = {run: score_run(qs, run, gens, judged, ret) for run in runs}
        metrics[model] = {run: generation_metrics(qs, verdicts[model][run]) for run in runs}
    answered = [(run, qid) for run in runs for qid, r in base[run].items() if r["gen_ok"] and not r["abstained"]]
    agree = {}
    for model in models:
        for kind in ("faithful", "correct", "pass"):
            a = [verdicts[JUDGE_MODEL][run][qid][kind] is True for run, qid in answered]
            b = [verdicts[model][run][qid][kind] is True for run, qid in answered]
            agree[(model, kind)] = {"n": len(a), "match": sum(x == y for x, y in zip(a, b)) / len(a),
                                    "kappa": cohen_kappa(a, b), "true_opus": sum(a) / len(a), "true_alt": sum(b) / len(a),
                                    "only_opus": sum(x and not y for x, y in zip(a, b)), "only_alt": sum(y and not x for x, y in zip(a, b))}
    rungs = {"R1": ("R1a", "R1b", "R1c"), "R2": ("R2",), "R3": ("R3",), "R4": ("R4",)}
    gaa = {m: {r: sum(metrics[m][x]["GAA"] for x in xs) / len(xs) for r, xs in rungs.items()} for m in metrics}
    order = {m: ranking(gaa[m]) for m in gaa}
    short = lambda m: m.split("-")[1]
    lines = [f"# Judge sensitivity (measured 2026-10-10)", "",
             f"Same answers (results/R*.jsonl from the 2026-10-08 measurement), same rubric {RUBRIC_VERSION} and prompts, "
             f"judged again by {', '.join(models)}. Effort `low` where the model takes it (Haiku 4.5 rejects the effort "
             f"parameter); thinking left at each model's default (Opus and Sonnet adaptive, Haiku none). "
             f"R0 answered nothing, so its GAA (0.150) is the same under any judge and is left out. "
             f"Verdicts cached by request hash (model included) in cache/llm.jsonl.", "",
             "## GAA per judge", "", "| run | " + " | ".join(short(m) for m in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for run in runs:
        lines.append(f"| {run} | " + " | ".join(f"{metrics[m][run]['GAA']:.3f}" for m in metrics) + " |")
    lines += ["", "Faithfulness / correctness over answered questions, and judge parse failures:", "",
              "| run | " + " | ".join(short(m) for m in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for run in runs:
        lines.append(f"| {run} | " + " | ".join(f"{cell(metrics[m][run]['faithfulness'])} / {cell(metrics[m][run]['correctness'])} "
                                              f"({metrics[m][run]['judge_failures']} fail)" for m in metrics) + " |")
    lines += ["", "## Agreement with the Opus judge", "",
              f"Per-item verdicts on the {len(answered)} answered (run, question) pairs pooled over R1a-R4. A judge failure "
              "counts as false, as in GAA. `true` = share of items the judge marks faithful / correct / passing; the last "
              "two columns split the disagreements by direction. Kappa on faithfulness is dominated by the base rate "
              "(Opus marks almost every answer faithful, so chance agreement is already high).", "",
              "| judge | verdict | n | exact match | Cohen's kappa | true (Opus) | true (this judge) | Opus true, this false | this true, Opus false |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (model, kind), v in agree.items():
        lines.append(f"| {short(model)} | {kind} | {v['n']} | {v['match']:.3f} | {cell(v['kappa'])} | {v['true_opus']:.3f} | "
                     f"{v['true_alt']:.3f} | {v['only_opus']} | {v['only_alt']} |")
    lines += ["", "## Ranking of the rungs (GAA, R1 = mean of the three runs)", "",
              "| judge | order | best | R1 | R2 | R3 | R4 |", "|---|---|---|---:|---:|---:|---:|"]
    for m in gaa:
        lines.append(f"| {short(m)} | {order[m]} | {order[m].split(' > ')[0]} | " + " | ".join(f"{gaa[m][r]:.3f}" for r in rungs) + " |")
    lines += ["", f"Batches: " + "; ".join(f"{short(m)} {', '.join(b)}" for m, b in batches.items()) + ".",
              "Spend per batch: runs/<batch>/usage.json (gitignored); the totals are in the README."]
    (RESULTS / "judge_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    with (RESULTS / "judge_sensitivity.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for run, qid in answered:
            f.write(json.dumps({"run": run, "id": qid, "type": base[run][qid]["type"]} | {
                short(m): {k: verdicts[m][run][qid][k] for k in ("faithful", "correct", "pass")} for m in verdicts}) + "\n")
    print("\n".join(lines))


def rejudge_faith() -> None:
    """Rubric v2 for faithfulness only: the committed R1a-R4 answers and passages, the same judge model and effort, a new
    system prompt. Correctness stays v1. Writes results/faithfulness_v2.md and .jsonl; v1 results are not touched."""
    qs = {q.id: q for q in load_golden()}
    runs = [r for r in RUNS_PLAN if r != "R0"]
    ret = retrieve_all(list(qs.values()))
    base = {run: {r["id"]: r for r in map(json.loads, (RESULTS / f"{run}.jsonl").read_text(encoding="utf-8").splitlines())}
            for run in runs}
    reqs = {}
    for run in runs:
        for qid, r in base[run].items():
            if r["gen_ok"] and not r["abstained"]:
                ids = ret[run[:2]][qid][:TOP_K_GEN]
                reqs[f"{run}__{qid}__f"] = faith_request(qs[qid].question, ids, r["answer"], system=FAITH_SYSTEM_V2)
    k0 = next(iter(reqs))
    run0, qid0, _ = k0.split("__")
    v1_req = faith_request(qs[qid0].question, ret[run0[:2]][qid0][:TOP_K_GEN], base[run0][qid0]["answer"])
    assert reqs[k0] != v1_req and json.dumps(reqs[k0]).count("hedged guess") == 1, "rubric v2 did not reach the request"
    judged = run_batch(reqs, "judge-faith-v2", est_out=600, use_cache=True)
    rows, per_run = [], {}
    for run in runs:
        recs = {}
        for qid, r in base[run].items():
            rec = dict(r)
            if r["gen_ok"] and not r["abstained"]:
                v = verdict(judged[f"{run}__{qid}__f"], "faithful") or {}
                rec["faithful"] = v.get("faithful") if isinstance(v.get("faithful"), bool) else None
                rows.append({"run": run, "id": qid, "type": r["type"], "v1": r["faithful"], "v2": rec["faithful"],
                             "unsupported_v2": v.get("unsupported", "")})
            rec["pass"] = score_question(qs[qid], rec)
            recs[qid] = rec
        per_run[run] = (generation_metrics(list(qs.values()), {k: base[run][k] for k in base[run]}),
                        generation_metrics(list(qs.values()), recs))
    a = [x["v1"] is True for x in rows]
    b = [x["v2"] is True for x in rows]
    real = [x for x in rows if x["v2"] is not None]  # a parse failure is not a verdict: kept out of the flip counts
    sheet = list(csv.DictReader((REVIEW / "judge_calibration.csv").open(encoding="utf-8-sig")))
    v2 = {(x["run"], x["id"]): x["v2"] for x in rows}
    cal = [(s["judge_faithful"] == "1", v2.get((s["run"], s["qid"])) is True, s["human_faithful (1/0)"].strip() == "1")
           for s in sheet if s["human_faithful (1/0)"].strip() in ("0", "1") and (s["run"], s["qid"]) in v2]
    h = [c[2] for c in cal]
    lines = ["# Faithfulness rubric v2 (measured 2026-10-11)", "",
             f"Same committed answers, passages, judge ({JUDGE_MODEL}, effort low) and correctness verdicts (v1); only the "
             "faithfulness system prompt changed (rubric v2 in rge/harness.py). v2 was written after the person's labels on "
             "the 30-item sheet showed three lenient misses, so agreement on those 30 is in-sample, not a held-out test.", "",
             "| run | faithfulness v1 | faithfulness v2 | GAA v1 | GAA v2 |", "|---|---:|---:|---:|---:|"]
    for run, (m1, m2) in per_run.items():
        lines.append(f"| {run} | {cell(m1['faithfulness'])} | {cell(m2['faithfulness'])} | {m1['GAA']:.3f} | {m2['GAA']:.3f} |")
    lines += ["", f"Per item, v1 vs v2 on {len(rows)} answered (run, question) pairs: match {sum(x == y for x, y in zip(a, b)) / len(a):.3f}, "
              f"v1 faithful {sum(a)}, v2 faithful {sum(b)}, flipped to unfaithful {sum(x['v1'] is True and x['v2'] is False for x in real)}, "
              f"flipped to faithful {sum(x['v1'] is not True and x['v2'] is True for x in real)}; v2 parse failures "
              f"{len(rows) - len(real)} (counted as not faithful in the GAA columns, as judge failures are in v1).",
              "", f"Against the person on the calibration sheet (n = {len(cal)}, in-sample for v2): "
              f"v1 agreement {sum(c[0] == c[2] for c in cal)}/{len(cal)}, kappa {kappa_text([c[0] for c in cal], h)}; "
              f"v2 agreement {sum(c[1] == c[2] for c in cal)}/{len(cal)}, kappa {kappa_text([c[1] for c in cal], h, ' (accept at >= 0.6)')}.",
              "", "Spend: runs/<batch>/usage.json for the judge-faith-v2 batch (gitignored); total in the README."]
    path = RESULTS / "faithfulness_v2.md"  # the noise floor line comes from judge_noise_faith, a paid run: keep it
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines += [x for l in old if l.startswith("Noise floor") for x in ("", l)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    with (RESULTS / "faithfulness_v2.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    print("\n".join(lines))


def judge_noise_faith() -> None:
    """Noise floor for the v1 -> v2 comparison: the same v1 faithfulness requests sent again with the cache off, so
    any flip is the judge's own run-to-run variation. Appends to results/faithfulness_v2.md."""
    qs = {q.id: q for q in load_golden()}
    runs = [r for r in RUNS_PLAN if r != "R0"]
    ret = retrieve_all(list(qs.values()))
    base = {run: {r["id"]: r for r in map(json.loads, (RESULTS / f"{run}.jsonl").read_text(encoding="utf-8").splitlines())}
            for run in runs}
    reqs = {f"{run}__{qid}__f": faith_request(qs[qid].question, ret[run[:2]][qid][:TOP_K_GEN], r["answer"])
            for run in runs for qid, r in base[run].items() if r["gen_ok"] and not r["abstained"]}
    judged = run_batch(reqs, "judge-faith-v1-rep", est_out=600, use_cache=False)
    pairs = [(base[k.split("__")[0]][k.split("__")[1]]["faithful"] is True,
              (verdict(v, "faithful") or {}).get("faithful") is True) for k, v in judged.items()]
    line = (f"Noise floor (v1 judged again, cache off, {len(pairs)} pairs): match {sum(a == b for a, b in pairs) / len(pairs):.3f}, "
            f"flipped to unfaithful {sum(a and not b for a, b in pairs)}, flipped to faithful {sum(b and not a for a, b in pairs)}.")
    with (RESULTS / "faithfulness_v2.md").open("a", encoding="utf-8", newline="\n") as f:
        f.write("\n" + line + "\n")
    print(line)


def calibration_draw(n: int) -> list[dict]:
    """n judged answers, stratified by run and question type (seeded). The draw for a larger n starts with the
    draw for a smaller one, so the sheet can grow without changing the items already labelled."""
    pool = {}
    for run in RUNS_PLAN[1:]:  # R0 faithfulness is a rule, not a judge call
        for line in (RESULTS / f"{run}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["faithful"] is not None and not r["judge_error"]:
                pool.setdefault((run, r["type"]), []).append(r | {"run": run})
    rng, picked = random.Random(20261008), []
    strata = sorted(pool)
    rng.shuffle(strata)
    while len(picked) < n and any(pool.values()):
        for s in strata:
            if pool[s] and len(picked) < n:
                picked.append(pool[s].pop(rng.randrange(len(pool[s]))))
    return picked


def calibration_sheet(qs, ret=None, n: int = 30) -> None:
    """The sheet CY labels by hand. A larger n on an existing sheet appends items; labels are never overwritten."""
    path = REVIEW / "judge_calibration.csv"
    old = list(csv.DictReader(path.open(encoding="utf-8-sig"))) if path.exists() else []
    if len(old) >= n:
        return
    picked = calibration_draw(n)
    if [(r["run"], r["id"]) for r in picked[:len(old)]] != [(o["run"], o["qid"]) for o in old]:
        raise SystemExit(f"{path}: its items are not the start of today's draw (results/ changed?); not appending")
    byq = {q.id: q for q in qs}
    REVIEW.mkdir(exist_ok=True)
    with path.open("a" if old else "w", newline="", encoding="utf-8" if old else "utf-8-sig") as f:
        w = csv.writer(f)
        if not old:
            w.writerow(["item", "run", "qid", "type", "question", "passages_shown", "answer", "gold_answer",
                        "judge_faithful", "judge_correct", "human_faithful (1/0)", "human_correct (1/0)", "note"])
        for i, r in enumerate(picked[len(old):], len(old) + 1):
            q = byq[r["id"]]
            ids = r["retrieved"][:TOP_K_GEN]
            w.writerow([i, r["run"], q.id, q.type, q.question, passages(ids), r["answer"], q.gold_answer,
                        int(r["faithful"]), int(r["correct"]), "", "", ""])
    print(f"wrote {path} (items {len(old) + 1}-{len(picked)})")


ENRICH_STRATA = ("v1 unfaithful", "v2 unfaithful", "another judge unfaithful", "all faithful")  # first match wins
ENRICH_TAKE = (99, 99, 13, 10)  # the first two strata whole, a sample of the others


def read_sheet(path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def calibration_draw_enriched(seed: int = 20261217) -> list[dict]:
    """Judged R1a-R4 answers to questions that are not on review/judge_calibration.csv in any run (runs repeat questions
    and sometimes the whole answer, and rubric v2 was written from that sheet), stratified by what the judges said about
    their faithfulness, so that a small sheet holds enough of the rare failures. weight = stratum size / items drawn
    from it: how many answers of the population an item stands for."""
    seen = {r["qid"] for r in read_sheet(REVIEW / "judge_calibration.csv")}
    load = lambda name: map(json.loads, (RESULTS / name).read_text(encoding="utf-8").splitlines())
    v2 = {(r["run"], r["id"]): r["v2"] for r in load("faithfulness_v2.jsonl")}
    others = {(r["run"], r["id"]): r["sonnet"]["faithful"] is True and r["haiku"]["faithful"] is True
              for r in load("judge_sensitivity.jsonl")}
    pool = {s: [] for s in ENRICH_STRATA}
    for run in RUNS_PLAN[1:]:
        for r in load(f"{run}.jsonl"):
            key = (run, r["id"])
            if r["faithful"] is None or r["judge_error"] or r["id"] in seen:
                continue
            passed = (r["faithful"], v2[key] is True, others[key], False)
            pool[ENRICH_STRATA[passed.index(False)]].append(r | {"run": run, "v2": v2[key]})
    rng, picked = random.Random(seed), []
    for (s, rows), take in zip(pool.items(), ENRICH_TAKE):
        got = rng.sample(rows, min(take, len(rows)))
        picked += [r | {"stratum": s, "weight": len(rows) / len(got)} for r in got]
    rng.shuffle(picked)  # the order on the sheet must not tell the person which stratum an item is from
    return picked


EMAIL = re.compile(r"[\w.+{},-]+@(?:[\w-]+\.)+[A-Za-z]{2,}")  # paper authors' addresses, not copied into the sheet; IoU@0.3 stays


def calibration_sheet_enriched() -> None:
    """The stratified sheet, in a folder of its own so review/blind_sheet.py and its file names work on it unchanged."""
    path = REVIEW / "enriched" / "judge_calibration.csv"
    if path.exists():
        raise SystemExit(f"{path} exists; delete it first so labels are never overwritten")
    byq = {q.id: q for q in load_golden()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "run", "qid", "type", "question", "passages_shown", "answer", "gold_answer",
                    "judge_faithful", "judge_correct", "human_faithful (1/0)", "human_correct (1/0)", "note",
                    "judge_faithful_v2", "stratum", "weight"])
        picked = calibration_draw_enriched()
        for i, r in enumerate(picked, 1):
            q = byq[r["id"]]
            shown = EMAIL.sub("[e-mail]", passages(r["retrieved"][:TOP_K_GEN]))
            w.writerow([f"e{i:02d}", r["run"], q.id, q.type, q.question, shown, r["answer"],
                        q.gold_answer, int(r["faithful"]), int(r["correct"]), "", "", "", int(r["v2"] is True),
                        r["stratum"], r["weight"]])
    print(f"wrote {path} ({len(picked)} items)")


def weighted_agreement(rows: list[tuple[float, bool, bool]]) -> float:
    """Share of the population on which judge and person agree, from (weight, judge, person) rows of a stratified sheet."""
    return sum(w for w, j, h in rows if j == h) / sum(w for w, _, _ in rows)


def calibrate_enriched() -> None:
    """Every share is reweighted to the population; plain ones would be wrong, because failures are over-sampled here."""
    rows = read_sheet(REVIEW / "enriched" / "judge_calibration.csv")
    human = lambda r, name: r[f"human_{name} (1/0)"].strip()
    done = sum(human(r, "faithful") in ("0", "1") and human(r, "correct") in ("0", "1") for r in rows)
    if done < len(rows):  # a weight counts the whole stratum, so a partly labelled sheet gives a wrong number
        raise SystemExit(f"{done} of {len(rows)} items have both labels; label them all first")
    for col, name, title in (("judge_faithful", "faithful", "faithfulness rubric v1"),
                             ("judge_faithful_v2", "faithful", "faithfulness rubric v2"), ("judge_correct", "correct", "correctness")):
        cells = [(r["stratum"], float(r["weight"]), r[col] == "1", human(r, name) == "1") for r in rows]
        parts = [f"{s} {sum(j == h for t, _, j, h in cells if t == s)}/{sum(t == s for t, *_ in cells)}" for s in ENRICH_STRATA]
        bad = [c[1:] for c in cells if not c[3]]
        print(f"{title}: reweighted agreement {weighted_agreement([c[1:] for c in cells]):.1%}; the judge catches "
              f"{f'{weighted_agreement(bad):.1%}' if bad else '-'} of what the person fails (reweighted); by group: {', '.join(parts)}")
    flips = [human(r, "faithful") == "0" for r in rows if r["stratum"] == ENRICH_STRATA[1]]
    print(f"v2 against v1: the person sides with v2 on {sum(flips)} of the {len(flips)} answers the two rubrics judge differently")


def calibrate() -> None:
    rows = read_sheet(REVIEW / "judge_calibration.csv")
    for name in ("faithful", "correct"):
        lab = [(r[f"judge_{name}"] == "1", r[f"human_{name} (1/0)"].strip() == "1") for r in rows
               if r[f"human_{name} (1/0)"].strip() in ("0", "1")]
        if not lab:
            print(f"{name}: no human labels yet")
            continue
        j, h = zip(*lab)
        agree = sum(a == b for a, b in lab) / len(lab)
        print(f"{name}: n={len(lab)} agreement {agree:.1%} kappa {kappa_text(list(j), list(h), ' (accept at >= 0.6)')}")


# ---------------------------------------------------------------- report

def report() -> None:
    s = json.loads((RESULTS / "summary.json").read_text())
    runs = s["runs"]
    noise = {k: max(runs[r][k] for r in ("R1a", "R1b", "R1c")) - min(runs[r][k] for r in ("R1a", "R1b", "R1c"))
             for k in ("GAA", "faithfulness", "correctness", "abstention_acc")}
    r1 = {k: sum(runs[r][k] for r in ("R1a", "R1b", "R1c")) / 3 for k in noise}
    cols = ["recall@5", "recall@10", "mrr@10", "ndcg@10", "faithfulness", "correctness", "abstention_acc",
            "false_abstention", "GAA", "answered", "gen_failures", "judge_failures"]
    print(f"golden {s['golden_sha256'][:12]} · N={runs['R0']['N']} (retrieval metrics over the {s['n_answerable']} answerable) · gen {s['gen_model']} · judge {s['judge_model']} "
          f"(vs one person on 30 items: judge correctness kappa 0.91, faithfulness kappa 0.53) · commit {s['commit']}")
    print("| run | " + " | ".join(cols) + " | GAA vs R1 mean |")
    print("|" + "---|" * (len(cols) + 2))
    for r in [k for p in RUNS_PLAN for k in [p] + sorted(x for x in runs if x.startswith(p + "-"))]:  # repeats after their original
        m = runs[r]
        cells = [str(m[c]) if isinstance(m.get(c), int) else cell(m.get(c)) for c in cols]
        d = m["GAA"] - r1["GAA"]
        tag = "" if r.startswith("R1") else f"{d:+.3f}" + (" (within noise)" if abs(d) <= noise["GAA"] else "")
        if "-" in r:
            tag += f"; vs {r.split('-')[0]} {m['GAA'] - runs[r.split('-')[0]]['GAA']:+.3f}"
        print(f"| {r} | " + " | ".join(cells) + f" | {tag} |")
    print("R1 noise (max-min over 3 runs):", {k: round(v, 3) for k, v in noise.items()})
    print("generation batches:", sorted({b for m in runs.values() for b in m["batches"]}), "judge batches:", s["judge_batches"])
