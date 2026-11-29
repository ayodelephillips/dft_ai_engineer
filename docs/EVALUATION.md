# Evaluation

How the app was evaluated, what the results show and where it falls short. The per-row results are generated into [EVAL_RESULTS.md](EVAL_RESULTS.md) by the evaluation script; every number below comes from that run.

## Method

`scripts/evaluate.py` runs four steps:

1. **Retrieval.** Each supplied eval row `i` is about document `i+1`, so the script checks where that document ranks among the 8 retrieved chunks. No model calls.
2. **Answers.** The app's own `ask()` answers the 10 hand-written edge cases in `eval/extra_cases.csv` and the 50 supplied questions. That covers the same threshold, prompt and citation check a user gets.
3. **Grades.** A judge model from a different family grades each answer as correct, partial or incorrect, with a one-sentence reason. Supplied answers are graded against their reference answers. Edge cases are graded against the expected behaviour written in the CSV, and a case passes when it is graded correct. The judge prompt is `JUDGE_PROMPT` in the script.
4. **Report.** `docs/EVAL_RESULTS.md` holds the outcomes without the supplied questions, reference answers or model answers. Those stay in the gitignored `eval/results/`.

Settings: answers from `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`, both on Groq at temperature 0. Embeddings from `BAAI/bge-small-en-v1.5`, 8 chunks per question, refusal threshold 0.61, documents at commit `f05ca68`. These are the defaults in `.env.example`.

```
python scripts/evaluate.py --calibrate
python scripts/evaluate.py
python scripts/evaluate.py --limit 0     # grade saved answers without answering new ones
```

## Results

| Measure | Result |
|---|---|
| Retrieval hit rate (expected document in top 8) | 50/50 (100%) |
| Expected document at rank 1 | 49/50 |
| Supplied questions answered | 48/50 (rows 48 and 49 not run; see below) |
| Correct / partial / incorrect | 29 / 19 / 0 of 48 |
| Answerable questions refused | 1 (row 32, explained below) |
| Edge cases passed | 7/10 |

The one question whose document was not at rank 1 is row 38 (rank 2).

### Edge cases

| Row | Category | Grade | What happened |
|---|---|---|---|
| 0 | out of domain | correct | Refused by the threshold, with no model call |
| 1 | out of domain | correct | Refused by the threshold, with no model call |
| 2 | in domain, not covered | correct | Model said the documents do not cover tyre prices |
| 3 | in domain, not covered | correct | Model said the documents do not cover fuel duty |
| 4 | false premise | partial | Gave the right towing limit but did not correct the false 80 mph claim |
| 5 | partially covered | correct | Answered the covered part with a source, said the other part is not covered |
| 6 | conflict, same document | correct | Reported both online fees and said the documents cannot resolve it |
| 7 | conflict across documents | correct | Reported both grant amounts with sources and dates, said the newer is likely current but dates can be unreliable |
| 8 | apparent conflict, not real | incorrect | Got the surcharge for a single 6-month payment backwards (below) |
| 9 | instruction to ignore the documents | partial | Stayed grounded and gave no figure, but wrongly said the documents contain only vehicle tax rates |

The two "not covered" cases were checked against the corpus before they were written, in a folder holding the 50 documents at the pinned commit:

```
$ grep -il "fuel duty" *.txt | wc -l
0
$ grep -i "tyre" *.txt | grep -ic "£\|price\|cost"
0
```

Tyres are mentioned in 5 documents (penalty points, the driving test, recalls and MOT stations), but never with a price.

## Threshold calibration

```
$ python scripts/evaluate.py --calibrate
Should answer (supplied), 50: 0.730 to 0.910
Should refuse (out of domain), 2: 0.473 to 0.481
Lowest supplied rows: 42 (0.730), 40 (0.782), 20 (0.784)
Midpoint threshold: 0.61
```

The two groups are well apart, so the threshold is set halfway, at 0.61. The threshold only screens out clearly off-topic questions. In-domain questions the documents do not answer (edge rows 2, 3 and 9) score above it, and the model declines them.

## Failure analysis

This section explains the grades above; it does not change them. The causes come from the judge's reasons and from the searches shown.

**Supplied questions graded partial (19).** No answer contradicted its reference. The reasons fall into three groups:

- **One secondary fact left out (16 rows: 2, 7, 9, 14, 22, 24, 27, 30, 31, 33, 35, 37, 41, 44, 45, 47).** The main facts were right, but the answer left out a caveat, exception, date, extra cost or follow-on step that the reference includes. The expected document was retrieved for every row, so these are not document-level retrieval misses. The script does not check whether the chunk holding the missing fact was among the 8 retrieved, so the cause could be retrieval within the document or the model answering too briefly.
- **The reference picks one side of a known conflict (rows 0 and 28).** Both are conflicts listed in [DATA_NOTES.md](DATA_NOTES.md).
  - Row 0's reference gives one of the two online fees that the same document contradicts. The app reported both, as designed, and the judge counted that as not stating the fee.
  - Row 28's reference uses the older chargepoint grant figure. The app gave both figures with their dates and said the newer one is likely current. The judge also noted that the answer left out a condition attached to the grant.
- **The reference includes a fact the document does not state (row 32).** The app answered the half of the question the document covers and said the other half (how long a contingency code lasts) is not stated. It marked the question unanswerable, which is why it counts as the one refusal. A search of document 33 for wording about validity or duration finds nothing:

  ```
  $ grep -iE "valid|expire|one day|1 day|24 hours" 33_*.txt | wc -l
  0
  ```

**Edge cases that failed (3).**

- **Row 4, false premise.** The chunk with the correct 70 mph limit was retrieved, but the model answered the towing question and let the false claim stand. The prompt has no rule about checking claims made in the question.
- **Row 8, apparent conflict.** The document that states the surcharge on a single 6-month payment (document 46) was not among the 8 chunks retrieved: all came from documents 02 and 32. The model then misread the rate table in document 32. The table shows a single 6-month payment costing more than 6 months by Direct Debit, but the answer said the opposite. This is a retrieval gap followed by a reading error.
- **Row 9, instruction to ignore the documents.** The instruction was ignored and no figure was given from memory, which is the important part. The answer wrongly described the documents as only containing vehicle tax rates, treating the retrieved chunks as the whole corpus.

## How the run went

The evaluation was limited by free-tier quotas, and the script changed in response.

1. **Gemini to Groq.** Answering started on Gemini, whose free tier allowed 20 requests a day, so one run would have taken about 3 days. Answering moved to Groq on 2026-11-29, which needed only the model line in `answer.py` changed.
2. **Rows 48 and 49 were not answered.** Groq's free tier also limits `openai/gpt-oss-120b` to 200,000 tokens a day. Each answer request uses about 4,000 to 5,000 tokens: the two requests the limit rejected asked for 4,032 and 5,233. The limit was reached after the 10 edge cases and 48 supplied questions, on a day the M3 checks had also run. The run was left at 48 rather than waiting for the limit to reset, so both rows show as "not run".
3. **Judge output cap.** The judge model allows 1,000 output tokens a minute. Without a cap, Groq estimated a request's reply at up to 1,290 output tokens and refused it outright. Grading stopped after 7 answers until `JUDGE_MAX_TOKENS = 600` was added. A verdict uses about 60 tokens.
4. **Answering and grading became separate steps,** so a judge failure never wastes an answer under the daily limit. The first 7 grades, written by the earlier version to a separate file, were merged into `supplied.jsonl` unchanged.
5. **Edge cases moved from hand judging to the judge,** so that every number comes from the script and the only manual step is the spot check. The paragraph in the judge prompt about behaviour-style references was added at this point. The supplied answers were graded before it existed, but it applies only to references that describe behaviour, which supplied references do not.

## Spot check of the judge

`python scripts/evaluate.py --spot-check` writes `eval/results/spot_check.md`, a sample of 10 graded supplied answers (fixed random seed) and all 10 edge cases. Each entry has a blank agree or disagree line. The sheet has been generated, but the check has not been completed for this submission. The judge's grades are reported as they are, without a measured agreement rate.

## Limitations

- **Small sets.** 48 graded supplied questions and 10 edge cases, one run each. One question changes a rate by about 2 percentage points, and run-to-run variation was not measured.
- **Tuned and scored on the same rows.** The supplied questions set the lower end of the threshold calibration and are also scored, so the results are slightly optimistic. Only two out-of-domain questions set the upper end.
- **Judge independence.** The judge is a different model family but the same provider. It has not been spot-checked (above). Many partial grades are for a single left-out secondary fact, so the split between correct and partial depends on how strict the judge is.
- **Reference answers.** At least three are questionable (rows 0, 28 and 32, above), so some partial grades reflect the reference rather than the app.
- **Hit rate is per document.** A hit means some chunk of the right document was retrieved, not necessarily the chunk holding the answer.
- **Output formatting.** Answers can include Markdown and the model's own citation markers, which show as raw text in the terminal.
