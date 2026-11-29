# Evaluation

How the app was evaluated, what the results show and where it falls short. Every number below comes from `scripts/evaluate.py`. The per-question results it generates are in [EVAL_RESULTS.md](EVAL_RESULTS.md).

## What it measures

| Question | How | Why |
|---|---|---|
| Does retrieval find the right document? | Row `i` of the supplied eval file is about document `i+1`, so check whether that document is in the top 8 chunks. No model calls. | Separates "could not find it" from "found it but answered badly" |
| Are the answers right? | A judge model grades each answer against the reference answer: correct, partial or incorrect, with a reason. | Free-text answers cannot be matched as strings |
| Does it refuse answerable questions? | Count supplied questions answered as "not covered". | Every supplied question should be answered |
| Does it behave sensibly on hard cases? | 10 hand-written edge cases, each graded by the judge against its expected behaviour. | The supplied file has no unanswerable, conflicting or adversarial questions |

The judge (`qwen/qwen3.8-27b`) is from a different model family to the answering model (`openai/gpt-oss-120b`), so it does not grade its own model's answers. Its prompt is `JUDGE_PROMPT` in the script.

## How it works

```mermaid
flowchart TD
    load["Load settings, the index and both question sets<br/>eval_file.csv: 50 questions with reference answers<br/>extra_cases.csv: 10 edge cases with expected behaviour"]
    load --> mode{"--calibrate?"}
    mode -->|"yes"| scores["Best similarity score for every supplied question<br/>and every off-topic edge case"]
    scores --> threshold["Print both ranges and the midpoint between them:<br/>the refusal threshold. No model calls"]
    mode -->|"no"| step1["Step 1, retrieval: rank of document i+1<br/>in the top 8 for each supplied question. No model calls"]
    step1 --> step2{"Step 2, answers: any question<br/>not yet saved?"}
    step2 -->|"yes"| ask["Answer it with the app's own ask():<br/>same threshold, prompt, model and citation check"]
    ask --> save1[("Append the answer to eval/results/")]
    save1 --> step2
    step2 -->|"no, or --limit reached"| step3{"Step 3, grades: any saved<br/>answer without a grade?"}
    step3 -->|"yes"| judge["Judge model compares it with the reference answer<br/>or expected behaviour: correct, partial or incorrect"]
    judge --> save2[("Append the graded copy to eval/results/")]
    save2 --> step3
    step3 -->|"no"| step4["Step 4, report: print the totals,<br/>write docs/EVAL_RESULTS.md"]
    ask -.->|"model error after retries"| stopped["Stop answering and grading;<br/>saved results are kept"]
    judge -.->|"model error after retries"| stopped
    stopped -.-> step4
```

Results are saved one question at a time, and saved work is skipped on the next run, so a run stopped by a rate limit continues where it left off. The saved files hold eval questions and answers, so they stay in the gitignored `eval/results/`. The report holds outcomes only.

```
python scripts/evaluate.py --calibrate   # set the refusal threshold
python scripts/evaluate.py               # steps 1 to 4; --limit N caps new answers
python scripts/evaluate.py --limit 0     # grade saved answers and rewrite the report only
```

Settings: both models on Groq at temperature 0, embeddings from `BAAI/bge-small-en-v1.5`, 8 chunks per question, refusal threshold 0.61, documents at commit `f05ca68`. These are the defaults in `.env.example`.

## Results

| Measure | Result |
|---|---|
| Retrieval hit rate (expected document in top 8) | 50/50 (100%) |
| Expected document at rank 1 | 49/50 (row 38 at rank 2) |
| Supplied questions answered | 48/50 (rows 48 and 49 not run, see below) |
| Correct / partial / incorrect | 29 / 19 / 0 of 48 |
| Answerable questions refused | 1 (row 32, explained below) |
| Edge cases passed | 7/10 |

| Edge case | Category | Grade | What happened |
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

The two "not covered" cases were checked against the corpus before they were written, in a folder holding the 50 documents at the pinned commit. Tyres are mentioned in 5 documents, but never with a price.

```
$ grep -il "fuel duty" *.txt | wc -l
0
$ grep -i "tyre" *.txt | grep -ic "£\|price\|cost"
0
```

## Threshold calibration

A question whose closest chunk scores below the threshold is refused without a model call. Calibration chooses the threshold from measured scores:

```
$ python scripts/evaluate.py --calibrate
Should answer (supplied), 50: 0.730 to 0.910
Should refuse (out of domain), 2: 0.473 to 0.481
Lowest supplied rows: 42 (0.730), 40 (0.782), 20 (0.784)
Midpoint threshold: 0.61
```

The groups do not overlap, so the threshold goes halfway between them. That leaves a margin of about 0.12 on each side. The threshold only screens out clearly off-topic questions. In-domain questions the documents do not answer (edge cases 2, 3 and 9) score above it, and the model declines them.

## Failure analysis

This section explains the grades; it does not change them. The causes come from the judge's reasons and from the searches shown.

**Supplied questions graded partial (19).** No answer contradicted its reference.

- **One secondary fact left out (16 rows: 2, 7, 9, 14, 22, 24, 27, 30, 31, 33, 35, 37, 41, 44, 45, 47).** The main facts were right, but the answer missed a caveat, exception, date, extra cost or follow-on step that the reference includes. The right document was always retrieved. The script does not check whether the chunk holding the missing fact was among the 8, so the cause could be retrieval within the document or the model answering too briefly.
- **The reference picks one side of a known conflict (rows 0 and 28).** Both conflicts are in [DATA_NOTES.md](DATA_NOTES.md).
  - Row 0's reference gives one of the two online fees that the same document contradicts. The app reported both, as designed.
  - Row 28's reference uses the older chargepoint grant figure. The app gave both figures with their dates. The judge also noted a condition on the grant that the answer left out.
- **The reference includes a fact the document does not state (row 32).** The app answered the half the document covers and said the other half is not stated. It marked the question unanswerable, which is why it counts as the one refusal. A search of document 33 for any wording about how long a code lasts finds nothing:

  ```
  $ grep -iE "valid|expire|one day|1 day|24 hours" 33_*.txt | wc -l
  0
  ```

**Edge cases that failed (3).**

- **Case 4, false premise.** The chunk with the correct 70 mph limit was retrieved, but the model let the false claim stand. The prompt has no rule about checking claims made in the question.
- **Case 8, apparent conflict.** The document that states the surcharge on a single 6-month payment (document 46) was not among the 8 retrieved chunks, which all came from documents 02 and 32. The model then misread the rate table, which shows a single 6-month payment costing more than paying by Direct Debit. This is a retrieval gap followed by a reading error.
- **Case 9, instruction to ignore the documents.** The instruction was ignored and no figure was given from memory, which is the important part. But the answer treated the retrieved chunks as the whole corpus.

## How the run went

- **Gemini to Groq.** Gemini's free tier allowed 20 requests a day, so one run would have taken about 3 days. Answering moved to Groq, which changed only the model setup.
- **Rows 48 and 49 were not run.** Groq's free tier allows `openai/gpt-oss-120b` 200,000 tokens a day, and each answer uses about 4,000 to 6,000. The limit was reached after the edge cases and 48 supplied questions, and the run was left there.
- **The judge's replies are capped at 600 tokens.** The judge model allows 1,000 output tokens a minute. Without a cap, Groq estimated a request at up to 1,290 and refused it. A verdict uses about 60.

## Limitations

- **Small sets.** 48 graded supplied questions and 10 edge cases, one run each. One question moves a rate by about 2 points, and run-to-run variation was not measured.
- **Tuned and scored on the same rows.** The supplied questions set the lower end of the threshold and are also scored, so the results are slightly optimistic. Only two off-topic questions set the upper end.
- **The judge is not verified.** Its grades have not been checked by hand. It is a different model family but the same provider. Most partial grades are for one left-out detail, so the split between correct and partial depends on how strict it is.
- **Reference answers.** At least three are questionable (rows 0, 28 and 32), so some partial grades reflect the reference rather than the app.
- **Hit rate is per document.** A hit means some chunk of the right document was retrieved, not necessarily the chunk holding the answer.
- **Output formatting.** Answers can include Markdown and the model's own citation markers, which show as raw text in the terminal.
