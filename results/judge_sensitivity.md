# Judge sensitivity (measured 2026-10-10)

Same answers (results/R*.jsonl from the 2026-10-08 measurement), same rubric v1 and prompts, judged again by claude-sonnet-5-5, claude-haiku-4-5-20251001. Effort `low` where the model takes it (Haiku 4.5 rejects the effort parameter); thinking left at each model's default (Opus and Sonnet adaptive, Haiku none). R0 answered nothing, so its GAA (0.150) is the same under any judge and is left out. Verdicts cached by request hash (model included) in cache/llm.jsonl.

## GAA per judge

| run | opus | sonnet | haiku |
|---|---|---|---|
| R1a | 0.714 | 0.721 | 0.664 |
| R1b | 0.721 | 0.736 | 0.679 |
| R1c | 0.729 | 0.743 | 0.671 |
| R2 | 0.679 | 0.671 | 0.621 |
| R3 | 0.721 | 0.721 | 0.664 |
| R4 | 0.593 | 0.579 | 0.557 |

Faithfulness / correctness over answered questions, and judge parse failures:

| run | opus | sonnet | haiku |
|---|---|---|---|
| R1a | 0.979 / 0.844 (0 fail) | 0.969 / 0.854 (0 fail) | 0.948 / 0.781 (0 fail) |
| R1b | 0.979 / 0.845 (0 fail) | 0.990 / 0.856 (0 fail) | 0.948 / 0.784 (0 fail) |
| R1c | 0.990 / 0.854 (0 fail) | 1.000 / 0.865 (0 fail) | 0.979 / 0.771 (0 fail) |
| R2 | 0.989 / 0.824 (0 fail) | 0.956 / 0.835 (0 fail) | 0.846 / 0.791 (1 fail) |
| R3 | 0.989 / 0.853 (0 fail) | 0.968 / 0.863 (0 fail) | 0.937 / 0.800 (0 fail) |
| R4 | 0.988 / 0.741 (0 fail) | 0.976 / 0.729 (0 fail) | 0.906 / 0.694 (0 fail) |

## Agreement with the Opus judge

Per-item verdicts on the 560 answered (run, question) pairs pooled over R1a-R4. A judge failure counts as false, as in GAA. `true` = share of items the judge marks faithful / correct / passing; the last two columns split the disagreements by direction. Kappa on faithfulness is dominated by the base rate (Opus marks almost every answer faithful, so chance agreement is already high).

| judge | verdict | n | exact match | Cohen's kappa | true (Opus) | true (this judge) | Opus true, this false | this true, Opus false |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sonnet | faithful | 560 | 0.977 | 0.370 | 0.986 | 0.977 | 9 | 4 |
| sonnet | correct | 560 | 0.986 | 0.949 | 0.829 | 0.836 | 2 | 6 |
| sonnet | pass | 560 | 0.968 | 0.893 | 0.814 | 0.818 | 8 | 10 |
| haiku | faithful | 560 | 0.914 | -0.024 | 0.986 | 0.929 | 40 | 8 |
| haiku | correct | 560 | 0.921 | 0.756 | 0.829 | 0.771 | 38 | 6 |
| haiku | pass | 560 | 0.879 | 0.653 | 0.814 | 0.739 | 55 | 13 |

## Ranking of the rungs (GAA, R1 = mean of the three runs)

| judge | order | best | R1 | R2 | R3 | R4 |
|---|---|---|---:|---:|---:|---:|
| opus | R1 = R3 > R2 > R4 | R1 = R3 | 0.721 | 0.679 | 0.721 | 0.593 |
| sonnet | R1 > R3 > R2 > R4 | R1 | 0.733 | 0.671 | 0.721 | 0.579 |
| haiku | R1 > R3 > R2 > R4 | R1 | 0.671 | 0.621 | 0.664 | 0.557 |

Batches: sonnet msgbatch_01BpUfStwRTRoEoB3MSHPhjb; haiku msgbatch_01NWWHogMbbx2TeKcsJT3A3a.
Spend per batch: runs/<batch>/usage.json (gitignored); the totals are in the README.
