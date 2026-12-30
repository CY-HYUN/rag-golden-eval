# rag-golden-eval

[![Results](https://img.shields.io/badge/results-explore%20every%20answer-2f54eb)](https://cy-hyun.github.io/rag-golden-eval/)

**Explore the results:** [every rung and every answer](https://cy-hyun.github.io/rag-golden-eval/), with the gold answer, its evidence quote and the judge's verdict per question. The page reads the committed `results/`; it calls no model.

![Results page: grounded answer accuracy per retrieval rung, with the run-to-run noise band](docs/results-page.png)

A question-answering system over recent arXiv papers, built eval-first: the golden set and the scorers came before
the pipeline, and every retrieval rung is measured with the same harness, prompt, k and models.

The question it answers: when the retriever changes, did the answers get better, and by more than run-to-run noise?

## What is measured

**Corpus.** 150 arXiv papers with primary category cs.CL or cs.LG, first submitted in July 2026 (after the
generator's stated knowledge cutoff of June 2026, so the closed-book control cannot lean on memory), licensed
CC BY 4.0 only. Metadata from arXiv's OAI-PMH interface (the Atom search API does not return the license), text
from the PDF through pymupdf, each paper cut to its first 10,000 words. The snapshot is committed
(`data/corpus.jsonl.gz`) with the SHA-256 of its uncompressed content in `data/manifest.json`. Papers were split
once, before anything else, into a dev slice (22) and an eval slice (128): `data/split.json`.

**Chunks.** Fixed windows of 250 words with a 50-word overlap. Every chunk keeps its character span in the paper.

**Golden set v1** (`data/golden_set_v1.jsonl`, schema = `Question` in `rge/common.py`, loaded strictly). Questions
were drafted by `claude-opus-5-5` from eval-slice passages, one per call, with the type mix of the design doc
(factoid, multi-hop, negation/contrastive, unanswerable, list). Each answerable question carries its gold evidence:
paper id, character span and the verbatim quote. A draft was kept only when it passed a machine check:

1. every quote is found verbatim in the passage it cites;
2. a separate call (the generator model and the harness prompt) answers the question from the cited passages only,
   and the harness's correctness judge finds that answer consistent with the gold answer;
3. unanswerable questions: shown the 8 BM25 and 8 dense top passages from the whole corpus, the same call abstains.

Every draft and the reason any was dropped is in `data/golden_drafts.jsonl`. **No question has been checked by a
person yet.** `review/human_check.csv` is the sheet for that (a ✓/✗ column per question). The SHA-256 of the
golden set was committed before the first measurement, and `measure` refuses to run if the file or its hash
differs from what is committed.

**The ladder.** Only the retrieval stage changes between rungs; the generator always sees the top 5 chunks.

| rung | retrieval |
|---|---|
| R0 | none: the same prompt with "Context passages: none" (closed-book control) |
| R1 | BM25 (`bm25s`, English stopwords, Snowball stemmer) |
| R2 | dense: `BAAI/bge-small-en-v1.5` @ `5c38ec7c`, Qdrant local mode, cosine |
| R3 | reciprocal rank fusion of R1 and R2 (k = 60, top 50 of each) |
| R4 | R3's top 20 re-scored by `cross-encoder/ms-marco-MiniLM-L6-v2` @ `233902d2` |

**Retrieval metrics** (answerable questions only; their count is in the table). A retrieved chunk hits a gold
evidence span when it covers at least half of it. recall@k: at least one hit in the top k. MRR@10: 1 / rank of the
first hit. nDCG@10: binary gain, each gold span counted once, ideal = min(#spans, 10) hits at the top.

**Generation metrics.** Generator `claude-sonnet-5-5`, judge `claude-opus-5-5`, both through the Message Batches
API. The prompt asks for `NOT_IN_CONTEXT` when the question cannot be answered; a reply starting with it is an
abstention.

- faithfulness: the judge, shown the passages, finds every claim supported. Denominator: answered questions.
  R0 shows no passages, so an R0 answer is unfaithful by definition (no judge call).
- correctness: the judge, shown the gold answer, finds the answer consistent. Denominator: answered questions.
- abstention accuracy: abstained / unanswerable questions. False abstention: abstained / answerable questions.
- **GAA (grounded answer accuracy)**: answerable and (correct and faithful), or unanswerable and abstained, divided
  by **all N questions**. A failed generation, or a judge reply that was cut off or does not parse, counts as a
  failure, never as a pass and never as an exclusion; the counts are in the table.

Judge replies are cached by the hash of the full request (`cache/llm.jsonl`), so a judge request that was answered once
is not paid for again: `judge-sensitivity` and `rejudge-faith` rebuild their tables from the committed cache without an
API call. Generation is never cached, because its repeats are the noise measurement. On a fresh clone `measure` sends all
980 generation requests again, and new answers need new judge calls; the first measurement cost $8.38.

## Run it

```
uv sync
uv run python -m rge report        # the results table below, from the committed results/, no API calls
```

The full pipeline, in order (needs an Anthropic API key in `%USERPROFILE%/.anthropic/text2cad_api.env`, one line,
or the path in `RGE_API_KEY_FILE`; the key is read from the file and passed to the client only):

```
uv run python -m rge selftest      # metric functions on hand-computed examples
uv run python -m rge corpus        # fetch, filter, extract, hash, split (only to rebuild the snapshot)
uv run python -m rge index         # BM25 + dense index over all chunks (79 min for the 5,354 chunks on this laptop's CPU)
uv run python -m rge golden        # draft and machine-check the golden set (cached batches are reused)
uv run python -m rge measure       # the ladder through generation and the judge
uv run python -m rge repeat        # R3 and R4 once more in a new generation batch: the repeat rows
uv run python -m rge judge-sensitivity [model ...]   # re-judge R1a-R4 with other judges: results/judge_sensitivity.md
uv run python -m rge paired        # which rung differences hold on the same 140 questions (exact McNemar, no API calls)
uv run python -m rge evidence      # how often reranking pushed the gold evidence out of the top 5 (no API calls)
uv run python -m rge calibrate     # judge vs human agreement on the labelled items of review/judge_calibration.csv
```

Every LLM stage checks the cumulative spend in `runs/*/usage.json` plus its own estimate against a $60 budget
(`RGE_BUDGET_USD`) before it sends anything, and stops if it would go over.

`results/retrieval.json` holds the top 10 of every rung with a hash of the questions, the chunks and the retrieval
settings. A command that needs those lists stops when the hash differs; delete the file to retrieve again (also after a
change to the retrieval code, which the hash does not cover). That needs the index: run `rge index` first.

The committed calibration sheet has 60 items, and items 31-60 have no person's label yet. To label them:

```
uv run python review/blind_sheet.py page         # the unlabelled items of review/human_label_blind.csv, one per screen with 1/0 buttons
uv run python review/blind_sheet.py fill <csv>   # the page's CSV export into the empty cells of the blind copy
uv run python review/blind_sheet.py merge        # the labels and notes into review/judge_calibration.csv; one already there is never overwritten
uv run python -m rge calibrate
```

For a longer sheet, merge first, then grow it and make a new blind copy. `make` does not overwrite an existing copy, so
the old one has to go; the new one takes its labels from the sheet.

```
uv run python -m rge calibration-grow 90         # append items 61-90; the same seeded draw keeps items 1-60
rm review/human_label_blind.csv
uv run python review/blind_sheet.py make         # the sheet's items without the judge's verdicts
```

A second sheet, `review/enriched/`, is drawn for the failures (`rge calibration-enrich`, 2026-12-30; no labels yet). It
leaves out every question of the first sheet, whichever run answered it, because runs repeat questions and sometimes
whole answers, and rubric v2 was written from that sheet. That leaves 343 judged answers of R1a-R4, of which the v1
judge failed 1, so a random draw would hold almost none. They are split by what the judges said about their
faithfulness, and the first two groups are taken whole:

| group (first match wins) | answers | on the sheet | weight |
|---|---:|---:|---:|
| the v1 judge says unfaithful | 1 | 1 | 1.0 |
| rubric v2 says unfaithful, v1 does not | 7 | 7 | 1.0 |
| Sonnet or Haiku says unfaithful, neither rubric does | 30 | 13 | 2.3 |
| every judge says faithful | 305 | 10 | 30.5 |

Label it with the `page`, `fill` and `merge` commands above plus `--enriched`, then run `uv run python -m rge
calibrate-enriched`. It prints agreement per group and reweighted to the 343. With a weight of 30.5, one label in the
last group moves the reweighted number by 8.9 points, so it is a rough figure. The comparison of the two rubrics does
not depend on the weights: they disagree on the 7 answers of the second group only, each from a different question.

Rule set before any label: v2 replaces v1 if the person sides with v2 on at least 6 of those 7 (a coin would do that
6% of the time). Do not run `calibration-grow` after this draw: the first sheet would take questions this one holds.

## Results

Measured 2026-10-08 on golden_set_v1 (SHA-256 `39f24b7f…`, N = 140, 119 answerable, 21 unanswerable), code at
commit `c95209c`. All generation in batch `msgbatch_01JWp1o3ySwk7ZcnsnTvLFoT`; judge calls in
`msgbatch_01BgYEvXrgK5aZLk4YC2DX79` (4 identical requests were served from `msgbatch_015HoLTb1psKA8DbSAtHFpEi`
through the cache). Per-question results: `results/<run>.jsonl`; the table: `results/summary.json`. The repeat rows
were added 2026-10-10 (`rge repeat`: the same R3 and R4 requests in a new generation batch
`msgbatch_01RuoVYeoxwMn7Zfn335idkX`, judged in `msgbatch_016YEaHynHFUVjJodYwEkqhF`; 14 of the 354 judge requests
were answers identical to the first run and came from the cache): `results/R3-rep.jsonl`, `results/R4-rep.jsonl`.

**Judge partly calibrated**: faithfulness, correctness and GAA below come from `claude-opus-5-5` with rubric v1.
Against one person on 30 items (see "Human check" below), its correctness verdicts pass the 0.6 kappa threshold (29 of 30,
kappa 0.91) and its faithfulness verdicts do not (27 of 30, kappa 0.53), so GAA, which needs both, is not fully calibrated. Two cheaper judges re-scored the same answers on 2026-10-10 (`rge judge-sensitivity`,
`results/judge_sensitivity.md`): dense stayed third and rerank last, see "Judge sensitivity" below.

| run | recall@5 | recall@10 | MRR@10 | nDCG@10 | faithfulness | correctness | abstention acc. | false abstention | GAA | GAA vs R1 mean |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 none | - | - | - | - | - (0 answered) | - | 1.000 | 1.000 | 0.150 | -0.571 |
| R1a BM25 | 0.765 | 0.891 | 0.559 | 0.553 | 0.979 | 0.844 | 1.000 | 0.193 | 0.714 | |
| R1b BM25 | 0.765 | 0.891 | 0.559 | 0.553 | 0.979 | 0.845 | 1.000 | 0.185 | 0.721 | |
| R1c BM25 | 0.765 | 0.891 | 0.559 | 0.553 | 0.990 | 0.854 | 1.000 | 0.193 | 0.729 | |
| R2 dense | 0.689 | 0.849 | 0.468 | 0.481 | 0.989 | 0.824 | 1.000 | 0.235 | 0.679 | -0.043 |
| R3 hybrid | 0.731 | 0.916 | 0.499 | 0.520 | 0.989 | 0.853 | 1.000 | 0.202 | 0.721 | +0.000 (within noise) |
| R3 hybrid, repeat | 0.731 | 0.916 | 0.499 | 0.520 | 0.979 | 0.853 | 1.000 | 0.202 | 0.714 | -0.007 (within noise); vs R3 -0.007 |
| R4 hybrid + rerank | 0.588 | 0.807 | 0.419 | 0.442 | 0.988 | 0.741 | 1.000 | 0.286 | 0.593 | -0.129 |
| R4 hybrid + rerank, repeat | 0.588 | 0.807 | 0.419 | 0.442 | 0.963 | 0.793 | 1.000 | 0.311 | 0.593 | -0.129; vs R4 +0.000 |

Generation failures 0 and judge parse failures 0 in every run. Answered questions per run: R0 0, R1 96 / 97 / 96,
R2 91, R3 95, R4 85; repeats R3 95, R4 82.

**Noise.** The three R1 runs had identical input. GAA spread (max - min) is **0.014** (2 questions of 140);
faithfulness 0.010, correctness 0.010. A difference smaller than 0.014 GAA is reported as within noise. Three runs
give a rough floor, not a confidence interval. The R3 and R4 repeats (2026-10-10) moved GAA by -0.007 and +0.000,
inside that band, but the totals hide most of the movement: per question, 1 of 140 R3 passes and 6 of 140 R4 passes
flipped (3 gained, 3 lost; 3 abstentions changed), and only 48 (R3) and 57 (R4) of the 140 answer texts were
identical to the first run.

**Question sampling.** The run-to-run spread above is not the only uncertainty: the set itself is 140 questions. A
GAA of 0.721 (101 of 140) has a 95% Wilson interval of **0.642 to 0.789**, and R4's 0.593 (83 of 140) has 0.510 to
0.671 (`rge.harness.wilson`, checked in `rge selftest`). These intervals say how precise each value is on its own.
They do not decide whether two rungs differ: every rung answers the same 140 questions, so rung differences are
paired.

**Paired test** (added 2026-12-23, `rge paired`). For two runs, count the questions that only one of them passes. If
the runs were equally good, those questions would split like coin flips (exact two-sided McNemar test).

| comparison | only the first passes | only the second passes | p |
|---|---:|---:|---:|
| BM25 (R1a / R1b / R1c) vs dense (R2) | 22 / 23 / 23 | 17 / 17 / 16 | 0.522 / 0.430 / 0.337 |
| BM25 (R1a / R1b / R1c) vs hybrid + rerank (R4) | 26 / 25 / 25 | 9 / 7 / 6 | 0.006 / 0.002 / 0.001 |
| hybrid (R3) vs hybrid + rerank (R4) | 25 | 7 | 0.002 |
| the same, repeats (R3-rep vs R4-rep) | 24 | 7 | 0.003 |

The reranker's loss holds up. The dense gap does not: 0.043 is larger than the run-to-run noise, but on 140 questions
it cannot be told apart from chance. That is not evidence that the two are equal; this set is too small to say.

**Judge sensitivity** (`results/judge_sensitivity.md`, 2026-10-10, corrected 2026-12-24). The same answers re-judged by
`claude-sonnet-5-5` and `claude-haiku-4-5-20251001` with the same rubric and prompts. Under Opus BM25 and hybrid tie
(R1 = R3 > R2 > R4). Under the other two BM25 is ahead of hybrid (R1 > R3 > R2 > R4), by 0.012 with Sonnet and 0.007 with
Haiku, both less than the 0.014 noise. Dense is third and rerank last under all three judges. Sonnet's GAA per run is
between 0.014 below and 0.014 above Opus's (per-item pass verdicts: 96.8% exact match, Cohen's kappa 0.89; correctness
kappa 0.95). Haiku's is 0.036-0.057 below (pass 87.9%, kappa 0.65): of the 55 answers that pass with Opus and fail with
Haiku, Haiku calls 31 incorrect, 17 unfaithful and 7 both. Kappa on faithfulness is low for both (0.37, -0.02) because
Opus marks 98.6% of answers faithful, so there is little left to agree on beyond the base rate. None of this says which
judge is right; only the human sheet can.
The correction: the parser used to drop a valid verdict when the reply held anything else in braces, and counted it as a
judge failure. In 13 Sonnet and 12 Haiku replies here, and 3 in the rubric v2 run below, that was text that is not JSON,
such as z_{u,c} or {slot}. In 2 more Haiku replies it was a second verdict: the judge says unfaithful, then corrects
itself, and the last verdict counts. All 30 now read "faithful"; none of the Opus verdicts behind the results table was
affected. The tables were rebuilt from the cached replies. One Haiku reply is still not JSON and counts as a failure. A
reply whose correction does not parse is a failure too, but no cached reply is like that.

**Second LLM pass on the calibration sheet** (`review/assistant_check.csv`, 2026-10-10). Not a human check: Claude
Opus 5.5 in an interactive session read the 30 items of `review/judge_calibration.csv` against the rubric, with the
per-item judge columns hidden (the judge's totals, 28 faithful and 23 correct of 30, had been printed before).
Correctness is judged against the same LLM-drafted gold answers the judge used. Correctness matched the judge on 30 of 30 (7 marked incorrect by both). Faithfulness matched on
28 of 30 at first; the two disagreements (items 23 and 27, both "NPE (Neural Posterior Estimation)") were changed to
unfaithful after reading the judge's reason, because the passages give only the acronyms. Same model family as the
judge, and two labels set after seeing its verdict, so this is a consistency check, not a calibration.

**Human check** (`review/judge_calibration.csv`, 2026-10-11). One person (the author) labelled the 30 items on a blind
copy with the judge's verdicts left out (`review/blind_sheet.py`): correctness from the question, the gold answer and
the model's answer; faithfulness from the passages shown and the answer, by rubric v1. `rge calibrate`: correctness
n = 30, agreement 96.7% (29 of 30), Cohen's kappa 0.91, above the 0.6 design threshold. By type: factoid 6/6,
list 8/9, multi-hop 7/7, negation 8/8. The one disagreement, item 6 (list), is an answer that names three of four
layers and calls the fourth "likely the Evaluator ... not explicitly stated": the judge passed it, the person did
not. The second LLM pass above also passed it, so the leniency on hedged list answers is shared by the model family,
which is the kind of bias only a person catches.
Faithfulness n = 30, agreement 90.0% (27 of 30), kappa 0.53, below the threshold. By type: factoid 6/6, list 7/9,
multi-hop 6/7, negation 8/8. All three disagreements (items 6, 22, 26) go one way: the judge called the answer
faithful and the person did not. Two items (23, 27, the NPE/FMPE expansions) were first labelled faithful and
relabelled unfaithful by the person by the rubric's letter (an expansion the passages do not give is an unsupported
claim); with the first labels agreement was 25 of 30, kappa -0.09. Both raters call about 90% of answers faithful,
so kappa swings on one or two items. One labeller, so no inter-rater agreement.
Second round (2026-12-17): `rge calibration-grow 60` drew items 31-60 from the same seeded draw (the first 30 came
out identical), because a kappa that swings on one or two items needs more of them. Items 31-60 were labelled by a
second model (next paragraph); the human numbers above cover items 1-30 (n = 30). The first round's blind copy is kept
as `review/human_label_blind_items1-30.csv`.

**Second-model check on items 31-60** (`review/second_model_31-60.csv`, 2026-12-17). Another
vendor's model (OpenAI GPT 6.3 Astra, high reasoning, in a ChatGPT chat; model name as reported by the author) labelled
the 30 items from a file with the judge's columns left out, by the prompt in `review/second_model_31-60_prompt.md`,
quoting a passage for every claim (`review/second_model_31-60_review.md`). Against the judge: faithfulness 27 of 30
(90.0%), kappa 0.53; correctness 28 of 30 (93.3%), kappa 0.76. All five disagreements go one way, the second model
stricter: faithfulness on items 35 (a passage phrase whose subject is cut off), 39 (a ranking the passages do not state)
and 58 (an approximate projection stated without its qualifier), correctness on items 40 and 45 (the gold answer's reason, "scatter has no parameters", left out). That is
the same direction as the person's disagreements in round one. Two models agreeing is not evidence the labels are
right, so these numbers are not pooled with the human ones.

**Faithfulness rubric v2** (`results/faithfulness_v2.md`, 2026-10-11, `rge rejudge-faith`). One change: the faithfulness
system prompt now says to check each named item, number and qualifier on its own, that a hedged guess is still a claim,
that a statement about what the passages say must be true of them, and that expanding an acronym is a claim. Same
answers, passages, judge, effort and correctness verdicts as v1. On the 560 answered R1a-R4 pairs, 14 verdicts flipped
from faithful to unfaithful and none the other way; every v2 reply parses. Noise floor: the v1 requests sent again with
the cache off flipped 3 of 560, all to unfaithful, with no parse failures (`rge judge-noise-faith`). GAA falls by 0.000 to
0.014 per run; dense stays third and rerank last.
Against the person, v2 agrees on 28 of 30 (kappa 0.71, above 0.6), but v2 was written after seeing that sheet's three
lenient misses, so this is in-sample, not a held-out test. The headline numbers stay on v1; v2 needs fresh labels on
items it was not written from before it replaces them. Spend: $4.49 for v2, $4.28 for the noise run.

**Headline.** Best GAA is BM25 at 0.721 (mean of three runs, N = 140, frozen golden set; against one person on 30 items the judge's correctness passes, kappa 0.91,
and its faithfulness falls short, kappa 0.53, leaning lenient).
Hybrid ties it (0.721, within noise). Dense alone is 0.043 below, a gap the paired test cannot tell from chance (p 0.34 to 0.52), and adding the cross-encoder reranker is 0.129
below, with recall@5 falling from 0.731 to 0.588. H1 (hybrid + rerank beats BM25) is not supported on this set.

What the numbers do and do not say:

- **R0 abstained on all 140 questions.** The shared prompt says to reply NOT_IN_CONTEXT when the question cannot be
  answered reliably, and with no passages the generator always did. So the post-cutoff corpus does need retrieval
  (H2), but R0 tells nothing about how much the model knows: its GAA of 0.150 is exactly the unanswerable share.
- **Abstention accuracy is 1.000 everywhere and carries no signal**: unanswerable questions were kept only when this
  generator, shown BM25 and dense passages, abstained (see Limits).
- **Rerank hurts here because it pushes the evidence out of the top 5** (`rge evidence`, added 2026-12-24). On the 119
  answerable questions, hybrid had some gold evidence in the top 5 and the reranked list had none in 23 cases; the
  reverse happened in 6. Of the 25 questions that hybrid passes and hybrid + rerank fails, 17 lost all their evidence,
  5 lost one of the two spans they ask for, and 3 had as much as before. The order is not inverted by a bug (checked on
  a toy pair and on gold passages). Why this MS MARCO cross-encoder ranks these passages low is not tested. One
  candidate: every question names its method or system, which gives BM25 an exact-match anchor.

Spend (Message Batches prices, read 2026-10-08 from platform.claude.com/docs/en/about-claude/pricing): 6.12 M input
and 0.34 M output tokens, **$11.92** in total ($3.54 building the golden set, $8.38 measuring). The 2026-10-10 runs
added 5.46 M input and 0.30 M output tokens, **$6.66** (judge sensitivity $3.98: Sonnet $2.87, Haiku $1.11; the R3/R4
repeat $2.68: generation $1.05, judge $1.63), from each batch's `usage` fields.

## What changed from the design doc, and why

- **No Docker.** This machine does not run Docker. Qdrant runs in `qdrant-client`'s local mode, on disk under
  `data/index/qdrant`. The Compose stack (Qdrant, FastAPI, harness) is a next step.
- **One API provider.** The only key available is Anthropic's, so the judge (`claude-opus-5-5`) is from the same
  family as the generator (`claude-sonnet-5-5`). Design doc 5.2 asks for a different family to limit
  self-preference bias; this run does not meet that.
- **No temperature 0.** These models do not accept sampling parameters, so every run uses the API default. The three
  R1 runs measure the noise that results.
- **Golden set drafted by an LLM and checked by machine**, not authored and verified by hand. The human pass is the
  sheet in `review/`.
- **150 papers, 10,000 words each.** This laptop's CPU embeds about one chunk per second (measured 2026-10-08), so
  the corpus was held at the low end of the planned 150-300 papers; the dense index then took 79 minutes.
- **k was not tuned.** No dev-slice questions exist yet; k = 5 was fixed before any measurement.

## Limits

- The judge is only partly calibrated. Correctness: one person, 30 items, kappa 0.91 (2026-10-11), one disagreement on
  a hedged list answer. Faithfulness (v1, the headline): 27 of 30, kappa 0.53, below the 0.6 threshold, all three misses
  lenient, so the faithfulness column and GAA likely overstate. Rubric v2 reaches kappa 0.71 on the same 30, in-sample.
  One labeller, 30 items: no inter-rater agreement and a wide margin.
- The golden set has not been read by a person. Machine checks catch quotes that do not exist and gold answers that
  the cited passages do not support; they do not catch a question that is ambiguous, trivial or badly typed.
- Unanswerable questions were vetted with BM25 and dense passages, so they are by construction ones those two
  retrievers do not answer. That favours abstention on R1-R3 in a way a third retriever would not share.
- PDF text extraction keeps equations and tables as flattened text; references are cut, appendices past 10,000 words
  are cut.
- N is about 140, so per-type numbers rest on 14-56 questions each and are low-confidence.

## Next steps

1. Label the 31 items of `review/enriched/`, to test the v2 rubric out of sample before it replaces v1; a person
   labels the golden-set check `review/human_check.csv`, and a
   golden_set_v2 if any question is dropped (v1 and v2 numbers never share a table).
2. Dev-slice questions (about 30) to tune k, fusion depth and the prompt, without touching the golden set.
3. Docker Compose (Qdrant, FastAPI `/ask` + `/health`, harness profile), then a CI regression gate whose thresholds
   come from the measured noise floor.
4. A judge from another model family.

## License

Code: MIT (`LICENSE`). `data/corpus.jsonl.gz` holds text extracted from 150 arXiv papers, each under CC BY 4.0 and
kept with its own arXiv id, title, authors and license URL; the text was extracted from the PDF and cut at 10,000
words. The golden set and results quote short passages from those papers.
