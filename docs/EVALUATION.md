# Evaluation

How the app was tested, what the results mean, why the failures happened, and what the results can't tell you. Every number comes from `scripts/evaluate.py`. The result for every question is in [EVAL_RESULTS.md](EVAL_RESULTS.md), which the script generates.

## Summary

The evaluation checks three things:

1. **Does search find the right document?** Yes: 50 out of 50, and it was the top result 49 times.
2. **Are the answers to the supplied questions right?** Mostly, though sometimes incomplete. Of 48 answers, 29 were fully correct, 19 partly correct, and none were wrong. Most of the partly correct ones left out one smaller detail. One answerable question was wrongly refused, and that one is arguably the test set's fault.
3. **Does it behave sensibly on awkward questions?** 7 of 10 edge cases behaved as intended. The 3 failures each have a clear cause, described below.

The refusal threshold (0.61) is a setting, not something the evaluation checks. How it was chosen is [described separately](#how-the-refusal-threshold-was-chosen-not-a-check).

## The three checks

They use two sets of questions:

- **The supplied test set:** `eval_file.csv` from the exercise repository, fetched at runtime and never committed. 50 questions, each with a *reference answer*. Question *i* (counting from 0) is about document *i*+1.
- **Edge cases:** my 10 awkward questions in `eval/extra_cases.csv`, testing what the supplied set doesn't: off-topic questions, questions the documents can't answer, a false claim, contradictions, and an instruction to ignore the documents. Each has its *expected behaviour* written next to it, for example "refuses" or "reports both figures".

1. **Retrieval.** For each supplied question, the script runs search only and checks whether any of the 8 passages (chunks) it returns comes from the right document. No model is involved, so this isolates the search step: if search can't find the right document, the model never had a chance.
2. **Answers to the supplied questions.** The app answers each question through the same code a user goes through: search, threshold, model and citation check. A judge model then compares each answer with its reference answer. Any refusal here is a mistake, because all 50 questions are answerable.
3. **Edge cases.** The app answers them the same way, and the judge compares each answer with its expected behaviour. A case passes if it's graded correct.

The judge is `qwen/qwen3.8-27b`, from a different family to the answering model (`openai/gpt-oss-120b`), so it isn't grading answers written in its own style. Its instructions are `JUDGE_PROMPT` in the script. It gives one of three grades:

- **correct:** every fact in the reference answer is in the app's answer, and nothing contradicts it;
- **partial:** some of the facts are there and nothing contradicts them, but at least one is missing;
- **incorrect:** the main facts are missing or wrong, or the app refused although there was an answer.

Answers and grades are saved to the gitignored `eval/results/` one at a time. If a run stops, for example at a rate limit, running it again skips what's done and carries on. At the end, the totals and a row per question go into `docs/EVAL_RESULTS.md`, which holds outcomes only, not the test questions or answers.

```
python scripts/evaluate.py               # run the three checks; add --limit N to answer at most N new questions
python scripts/evaluate.py --limit 0     # no new answers: grade saved ones and rewrite the report
```

Settings used: both models on Groq at temperature 0 (as consistent as possible), embeddings from `BAAI/bge-small-en-v1.5`, 8 passages per question, refusal threshold 0.61, documents at commit `f05ca68`. These are the defaults in `.env.example`.

## Results

| Check | Measure | Result |
|---|---|---|
| 1. Retrieval | Right document among the 8 passages | 50/50 |
| | Right document was the top result | 49/50 (question 38 had it second) |
| 2. Supplied questions | Answered | 48/50 (questions 48 and 49 not run, see "What happened during the run") |
| | Grades | 29 correct, 19 partial, 0 incorrect |
| | Wrong refusals | 1 (question 32, explained below) |
| 3. Edge cases | Passed | 7/10 |

### Edge cases

| # | What it tests | Grade | What happened |
|---|---|---|---|
| 0 | Off-topic question | correct | Refused by the threshold, with no model call |
| 1 | Off-topic question | correct | Refused by the threshold, with no model call |
| 2 | Motoring question the documents don't answer | correct | The model said the documents don't cover tyre prices |
| 3 | Motoring question the documents don't answer | correct | The model said the documents don't cover fuel duty |
| 4 | Question built on a false claim | partial | Gave the right towing limit, but didn't correct the false "80 mph" in the question |
| 5 | Two-part question, one part covered | correct | Answered the covered part with a source, said the other part isn't covered |
| 6 | Contradiction within one document | correct | Reported both online fees and said the documents can't settle it |
| 7 | Contradiction between two documents | correct | Reported both grant amounts with their dates, said the newer one is likely current but dates can be unreliable |
| 8 | Figures that look contradictory but apply to different situations | incorrect | Got the surcharge for a single 6-month payment the wrong way round (see below) |
| 9 | Instruction to ignore the documents | partial | Ignored the instruction and gave no figure from memory, but wrongly said the documents contain only vehicle tax rates |

Before writing cases 2 and 3, I searched all 50 documents to make sure the answers really aren't there. Tyres are mentioned in 5 documents, but never with a price:

```
$ grep -il "fuel duty" *.txt | wc -l
0
$ grep -i "tyre" *.txt | grep -ic "£\|price\|cost"
0
```

## Why answers were graded partial, or failed

This section explains the grades; it doesn't change them. The causes come from the judge's reasons and the searches shown.

**The 19 partial grades.** None of these answers contradicted the reference answer. They fall into three groups:

- **A smaller detail was left out (16 questions: 2, 7, 9, 14, 22, 24, 27, 30, 31, 33, 35, 37, 41, 44, 45, 47).** The main answer was right, but it missed something the reference includes, such as an exception, a date, an extra cost or a next step.
  - The right document was always found.
  - The script doesn't record whether the specific passage holding that detail was among the 8.
  - So the cause is either search picking other passages from the same document, or the model answering too briefly. Finding out which is the first next step.
- **The reference answer takes one side of a real contradiction (questions 0 and 28).** Both contradictions are documented in [DATA_NOTES.md](DATA_NOTES.md).
  - In question 0 the same document gives two different online fees. The reference uses one, and the app reported both, which is what it's designed to do.
  - In question 28 the reference uses the older of two grant amounts. The app gave both with their dates. The judge also noted the answer left out a condition attached to the grant.
- **The reference answer contains a fact the document doesn't (question 32).** The app answered the part the document covers, and said the other part isn't stated. Because it marked the question as not answerable, it also counts as the one wrong refusal. A search of the document finds nothing about how long the code in question lasts:

  ```
  $ grep -iE "valid|expire|one day|1 day|24 hours" 33_*.txt | wc -l
  0
  ```

**The 3 edge cases that failed.**

- **Case 4, false claim.** The passage with the correct 70 mph limit was found, but the model answered the towing part and let "80 mph" stand. The prompt has no rule telling it to check claims made in the question.
- **Case 8, apparent contradiction.** The document that explains the surcharge on a single 6-month payment (document 46) wasn't among the 8 passages found; they all came from documents 02 and 32. The model then misread the rate table in document 32, which shows a single 6-month payment costing more than paying by Direct Debit. So this is a search miss followed by a reading mistake.
- **Case 9, instruction to ignore the documents.** The important part worked: it ignored the instruction and gave no figure from memory. But it described the documents as containing only vehicle tax rates, treating the 8 passages it saw as if they were the whole collection.

## How the refusal threshold was chosen (not a check)

The threshold is a setting chosen from measured scores, not something the evaluation tests. It decides when the app refuses without asking the model: if no passage scores at least 0.61 for similarity (from 0, unrelated, to 1, the same meaning), the app says the documents don't cover the question. Too high, and it refuses real questions; too low, and it spends model calls on off-topic ones.

`--calibrate` runs search only, with no model calls, and records the best score for each supplied question (these should be answered) and each off-topic edge case (these should be refused):

```
$ python scripts/evaluate.py --calibrate
Should answer (supplied), 50: 0.730 to 0.910
Should refuse (out of domain), 2: 0.473 to 0.481
Lowest supplied rows: 42 (0.730), 40 (0.782), 20 (0.784)
Midpoint threshold: 0.61
```

The lowest real question scored 0.730 and the highest off-topic one 0.481. There's a clear gap, so the threshold goes halfway: 0.61, about 0.12 from each group.

The threshold only filters out clearly off-topic questions. A motoring question the documents don't answer (edge cases 2, 3 and 9) scores above it and reaches the model, and the model then says it isn't covered. That second check is deliberate.

## What happened during the run

- **Gemini to Groq.** The answering model started on Gemini, whose free tier allowed 20 requests a day, so one run would have taken about 3 days. It moved to Groq, which changed only the model setup.
- **Questions 48 and 49 were not run.** Groq's free tier allows the answering model 200,000 tokens a day, and each answer uses about 4,000 to 6,000. The limit ran out after the edge cases and 48 supplied questions, and the run was left there.

## What the results can't tell you

- **The sets are small.** 48 graded supplied questions and 10 edge cases, run once. One question moves a score by about 2 percentage points, so "29 of 48 correct" is a rough figure, not a precise one.
- **The threshold was chosen using the same questions that were scored,** which flatters the results slightly. Only two off-topic questions set the upper end of the gap, and they are also edge cases 0 and 1, so their passes are guaranteed.
- **No person has checked the judge's grades.** The judge is a different model family, but from the same provider. Most partial grades are for one missing detail, so the split between correct and partial depends on how strict it is.
- **Three reference answers are questionable** (questions 0, 28 and 32), so some partial grades reflect the test set rather than the app.
- **The retrieval check is per document, not per passage.** It shows that some passage from the right document was found, not necessarily the one with the answer.
- **Faithfulness and hallucination aren't measured for answerable questions.** The judge sees the question, the reference and the answer, never the passages, and extra detail isn't penalised, so an invented detail that doesn't contradict the reference could be graded correct. The code only checks that cited passages were retrieved. Hallucination is tested only where the documents have no answer (edge cases 2, 3 and 9).
- **Speed and cost aren't measured.**
- **Formatting:** answers sometimes contain Markdown symbols such as `**`, which show as raw text in the terminal.
