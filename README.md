# GOV.UK motoring documents Q&A

A command-line tool that answers questions about 50 GOV.UK motoring guidance documents. It retrieves the most relevant passages, has a foundation model answer from them, and lists the sources with their last-updated dates. It says so when the documents do not cover a question.

## Set up

Requires Poetry 2 and a free Groq API key from https://console.groq.com/keys.

```
poetry python install 3.12   # a standalone Python 3.12 managed by Poetry (skip if you have 3.12)
poetry env use 3.12          # create the virtual environment with Python 3.12
poetry install               # install the dependencies and this project
cp .env.example .env         # then set GROQ_API_KEY in .env
```

Every other setting has a working default; `.env.example` lists them with a comment each. To use the environment directly instead of prefixing commands with `poetry run`, activate it with `.venv/Scripts/activate` (Windows) or `source .venv/bin/activate` (macOS, Linux).

## Run the app

After setting up:

1. **Start it:** `poetry run python app.py`. If you activated the environment, `python app.py` works too.
2. **Wait for "Index ready".** The first run downloads the documents from GitHub at a pinned commit and the embedding model from Hugging Face, then builds the index. That takes about 25 seconds in a fresh clone. Later runs reuse the index and are ready in about 3 seconds.
3. **Type a question and press Enter.** You get the answer, then its sources: each document title and section, with the document's last-updated date.
4. **Ask another question, or type `quit`** (or press Ctrl+C) to exit.

A real session, with the questions typed at the prompt:

```
$ poetry run python app.py
Reusing index with 272 chunks
Index ready: 272 chunks from greg3000/AI-Eng-Exercise at f05ca68

Ask a question (or 'quit'): How do I bake sourdough bread?
Answer: The documents do not cover this question.

Ask a question (or 'quit'): Do I need to tell my insurer if I get penalty points?
Answer: The documents provided explain how penalty points are recorded and when you must send your licence to the DVLA, but they do not say that you must inform your insurer when you receive penalty points. Therefore, the guidance on notifying your insurer about penalty points is not covered in the available GOV.UK extracts.
Sources:
  - Penalty points (endorsements), Returning your driving licence for endorsement (updated 2025-01-27)
  - Penalty points (endorsements), Overview (updated 2025-01-27)
  - Vehicle insurance, If you’re in an accident (updated 2015-03-12)

Ask a question (or 'quit'): quit
```

The first question was refused without a model call, because no document passage was close enough. The second reached the model, which said what the documents do and do not cover.

To answer one question and exit, which is useful in scripts:

```
$ poetry run python app.py --question "What is the speed limit for a car towing a caravan on a dual carriageway?"
Reusing index with 272 chunks
Index ready: 272 chunks from greg3000/AI-Eng-Exercise at f05ca68
Answer: The speed limit for a car (or motorcycle, car‑derived van or dual‑purpose vehicle) towing a caravan or trailer on a dual carriageway is 60 mph (96 km/h).
Sources:
  - Speed limits, Full document (updated 2015-04-06)
```

`poetry run python app.py --rebuild` rebuilds the index before starting. The index rebuilds itself when a setting that changes its contents changes (repository, commit, folder, embedding model or chunk size). **After changing the parsing or chunking code, run with `--rebuild`**, because code changes are not detected.

If something goes wrong:

| Message | Exit code | What to do |
|---|---|---|
| `Configuration error: ... Check .env (copy .env.example and add GROQ_API_KEY).` | 2 | Create `.env` and set `GROQ_API_KEY` |
| `Could not build the document index: ...` | 1 | Check the network connection to GitHub; the message says what failed |
| `The model request failed: Error code: 429 ...` | 1 (with `--question`) | Groq's free-tier rate limit; the message says when to retry. In interactive mode the app keeps running |

## Model and provider

- **Answers:** `openai/gpt-oss-120b` on Groq's free tier, at temperature 0, with structured output (answer, answerable flag, cited chunk IDs). The build started on Gemini, but its free tier allowed 20 requests a day, too few to run the evaluation. Switching to Groq changed only the model setup; the prompt, output schema and chain stayed the same.
- **Evaluation judge:** `qwen/qwen3.8-27b` on Groq, a different model family from the answering model, so it does not grade its own model's answers.
- **Embeddings:** `BAAI/bge-small-en-v1.5`, run locally with fastembed. No API key, no rate limit, and it works offline after the first download.
- **LangChain** is used only for the model step: the prompt template, the Groq chat model and parsing into a Pydantic model. Retrieval calls fastembed and Chroma directly, because wrapping them would add code rather than remove it. LangSmith settings are in `.env.example` but tracing is not wired in: it was planned and cut for time (next steps).

## How it works

```mermaid
flowchart TD
    start(["python app.py"]) --> settings["Load settings from .env<br/>config.py"]
    settings -->|"GROQ_API_KEY missing"| exit2(["Configuration error, exit code 2"])
    settings --> fresh{"Index exists and its fingerprint<br/>matches the settings?<br/>index.py"}
    fresh -->|"yes"| reuse["Reuse the Chroma index"]
    fresh -->|"no, or --rebuild"| fetch["Download the pinned GitHub archive<br/>into memory<br/>source.py"]
    fetch --> parse["Read each header, clean the body<br/>parsing.py"]
    parse --> chunk["Split on headings, rebuild tables,<br/>pack paragraphs into chunks of up to 400 tokens<br/>chunking.py"]
    chunk --> embed["Embed each chunk locally with bge-small<br/>index.py"]
    embed --> store[("Chroma index: 272 chunks<br/>with their metadata")]
    store --> ready["Index ready"]
    reuse --> ready
    ready --> question[/"User types a question"/]
    question --> search["Embed the question,<br/>retrieve the 8 most similar chunks"]
    search --> gate{"Best similarity<br/>at least 0.61?"}
    gate -->|"no"| refuse["Answer: the documents do not cover this<br/>no model call"]
    gate -->|"yes"| model["Groq gpt-oss-120b via LangChain:<br/>rules + question + 8 chunks<br/>returns answer, answerable, citations<br/>answer.py"]
    model --> check["Keep only citations of chunks<br/>that were actually retrieved"]
    check --> warn{"Answer given but<br/>no valid citation left?"}
    warn -->|"yes"| addwarn["Add a warning"]
    warn -->|"no"| show
    addwarn --> show["Print the answer and its sources<br/>with last-updated dates<br/>app.py"]
    refuse --> show
    show -->|"next question"| question
```

The top half runs only when the index is missing or out of date. Every question goes through the bottom half.

## How the documents are used

- **Source.** The documents and the eval file are read from one GitHub archive at a pinned commit, in memory, with HTTPS, a host allowlist and size limits. Nothing from them is stored in this repository.
- **Parsing.** Each header becomes metadata (title, URL, last-updated date, licence), and a missing field fails loudly with the file name. Boilerplate lines and broken bullet points are cleaned up.
- **Chunking.** Text is split on `## ` headings. Tables that were flattened into one cell per line are rebuilt as labelled rows ("Header: value; Header: value"). Whole paragraphs are packed into chunks of up to 400 tokens, counted with the embedding model's own tokenizer. Every chunk starts with "Title > Section (last updated date)". This gives 272 chunks.
- **Retrieval.** Chunks are stored in a local Chroma index with cosine similarity, and each question retrieves the top 8.
- **Refusal.** If the best chunk's similarity (from 0, unrelated, to 1, same meaning) is below 0.61, the app says the documents do not cover the question without calling the model. For in-domain questions the documents do not answer, the model sets `answerable` to false.
  - The 0.61 is a setting chosen from data, not an evaluation result. `poetry run python scripts/evaluate.py --calibrate` runs search only, with no model calls. The supplied questions, which should be answered, score 0.73 to 0.91. The off-topic edge cases, which should be refused, score 0.47 to 0.48. The threshold sits halfway between ([details](docs/EVALUATION.md#how-the-refusal-threshold-was-chosen-not-a-check)).
- **Grounding.** The prompt tells the model to answer only from the supplied chunks, to treat them as data rather than instructions, to cite chunk IDs, and to say which part of a question is not covered.
- **Contradictions.** The documents contain real conflicts, for example two different online fees for a provisional licence, and two chargepoint grant amounts in documents from different years. The prompt tells the model to report both values with their sources and dates rather than pick one, and not to treat different conditions (online versus post) as conflicts. Dates are shown but never treated as proof, because some are unreliable. Details: [docs/DATA_NOTES.md](docs/DATA_NOTES.md).
- **Citations are checked in code.** A cited ID that was not retrieved is dropped. An answer left with no valid source gets a warning.

## Evaluation

`scripts/evaluate.py` checks three things, using two sets of questions.

**The two question sets**

- **The supplied test set** (`eval_file.csv`, fetched from GitHub at runtime). 50 questions, each with a *reference answer*: the correct answer to compare against. Question *i* is about document *i*+1, so we also know which document each answer should come from.
- **My edge cases** (`eval/extra_cases.csv`). 10 awkward questions the supplied set doesn't include:
  - off-topic questions;
  - questions the documents can't answer;
  - a question built on a false claim;
  - the two real contradictions in the documents, and one that only looks like a contradiction;
  - an instruction to ignore the documents.

  Each one has its *expected behaviour* written next to it, for example "refuses" or "reports both figures".

**The three checks**

| Check | What it means | Result |
|---|---|---|
| 1. Retrieval | For each supplied question, was the right document among the 8 passages search gave the model? No model involved. | 50/50 (top result 49 times) |
| 2. Answers to the supplied questions | A second model, the *judge*, compares each answer with the reference answer and gives one of three grades (below). All 50 are answerable, so any refusal is a mistake. | 29 correct, 19 partial, 0 incorrect (48 of 50 run); 1 wrongly refused |
| 3. Edge cases | The judge compares each edge-case answer with its expected behaviour. A case passes if graded correct. | 7/10 |

**The three grades**

- **correct**: every fact in the reference answer is in the app's answer, and nothing contradicts it.
- **partial**: some of the facts are there and nothing contradicts them, but at least one is missing. In 16 of the 19 partial answers, the missing piece was a smaller detail such as an exception, a date or an extra cost.
- **incorrect**: the main facts are missing or wrong, or the app refused although there was an answer.

**Running it**

```
poetry run python scripts/evaluate.py               # run the three checks
poetry run python scripts/evaluate.py --limit 0     # no new answers: grade saved ones and rewrite the report
```

Each answer and grade is saved to `eval/results/` as soon as it's made. The folder is gitignored because it contains the test questions. If a run stops, for example at Groq's free limit of 200,000 tokens a day (about 40 to 50 answers), run it again and it carries on where it stopped. That limit is why 2 supplied questions were not run. `--limit N` answers at most N new questions.

```mermaid
flowchart TD
    load["Load settings, the index and both question sets<br/>eval_file.csv: 50 questions with reference answers (from GitHub)<br/>eval/extra_cases.csv: 10 edge cases with expected behaviour"]
    load --> step1["Retrieval: is the right document among the 8 passages found?<br/>No model calls"]
    step1 --> step2["Answers: the app answers each question not yet saved;<br/>each answer is saved to eval/results/ straight away"]
    step2 --> step3["Grades: the judge compares each saved answer with its<br/>reference answer or expected behaviour: correct, partial or incorrect"]
    step3 --> step4["Report: print the totals and write docs/EVAL_RESULTS.md<br/>(outcomes only, no question or answer text)"]
    step2 -.->|"model error after retries:<br/>saved work is kept, run again to continue"| step4
    step3 -.-> step4
```

**Caveats**

- The sets are small: one question moves a score by about 2 percentage points.
- The threshold was chosen using the same supplied questions that were then scored.
- No person has checked the judge's grades.
- Faithfulness and hallucination are not measured on answerable questions: the judge never sees the passages (next steps).

**More detail**

- [docs/EVALUATION.md](docs/EVALUATION.md): the full write-up, including why each failure happened.
- [docs/EVAL_RESULTS.md](docs/EVAL_RESULTS.md): the result for every question, generated by the script.
- [docs/DATA_NOTES.md](docs/DATA_NOTES.md) and [docs/CORPUS_STATS.md](docs/CORPUS_STATS.md): data problems found by hand, and generated statistics about the documents.

## Development

```
poetry run pytest                      # 57 offline tests: fake embeddings and a fake model, no key needed
poetry run pytest -m integration       # one real model call; needs GROQ_API_KEY
poetry run ruff check . && poetry run ruff format --check .
poetry run mypy src app.py tests scripts
poetry run python scripts/audit_corpus.py > docs/CORPUS_STATS.md
```

## AI-assisted coding

I used AI coding assistants throughout and reviewed every change before committing it myself.

- **Cline** built the skeleton and a first version of the parsing and chunking milestone, steered by `.clinerules` (in this repo) and a private milestone plan
- **My own decisions** shaped the design:
  - pinning the documents to one commit;
  - counting chunk sizes with the embedding model's tokenizer instead of a characters-per-token estimate;
  - using LangChain only for the model step;
  - making the API key required, with a test that config errors never print secrets;
  - deferring LangSmith;
  - moving to Groq when Gemini's quota blocked the evaluation;
  - using a judge from a different model family;
  - having the judge grade the edge cases so every number comes from the script.

  I also asked for several passes to make the code simpler and easier to explain, and for a final review, which found and replaced a README example question that had been copied from the eval file.

## Limitations and next steps

The main limitations are listed in [docs/EVALUATION.md](docs/EVALUATION.md):
- small evaluation sets;
- a judge whose grades have not been checked by hand;
- no measure of faithfulness or hallucination on answerable questions;
- some questionable reference answers;
- unreliable document dates;
- answers that sometimes contain Markdown, which shows raw in the terminal.

The next steps, in order of the evidence for them:

1. **Answers that miss a detail** (16 of the 19 "partial" grades).
   - First find out why: log whether the passage holding the missing detail was among the 8 the model was given.
   - If it wasn't, also send the passages on either side of each one found.
   - If it was, add a prompt rule to include conditions and exceptions.
   - Then rerun the evaluation and check that fewer answers are graded partial.
2. **Questions built on a false claim** (edge case 4 answered "since the limit is 80 mph..." without correcting the 80). Add a prompt rule to point out wrong claims, and more test questions like it.
3. **Search that also matches exact words** (edge case 8 never found the document that answered it). Combine keyword search with the current meaning-based search, or re-sort the results with a reranking model. Check the effect with the retrieval measure and the edge cases.
4. **Check that answers are backed by their passages (faithfulness and hallucination).** The evaluation compares answers with reference answers, but nothing checks that each claim comes from the passages the answer cites. The judge never sees the passages, and the code only checks that cited passages were retrieved. Hallucination is tested only where the documents have no answer (edge cases 2, 3 and 9).
   - Measure it: a second judge prompt gets each saved answer and the text of its cited passages, and lists any claim they don't support. Report the share of answers fully supported, and check a sample by hand. RAGAS offers the same measure as a library, at the cost of a dependency and more model calls.
   - Guard against it in the app, starting with contradictions: ask the model to quote each value it reports, and check in code that the quote appears in the passage it cites.
5. **LangSmith tracing** (planned, cut for time). It records the prompt, passages and output of every model call. The settings already exist, and no code change is needed.
6. **A bigger, maintained test set:**
   - questions from real users, with answers approved by people;
   - a person checks a sample of the judge's grades;
   - fix the three questionable reference answers;
   - keep some questions aside for testing only;
   - rerun calibration whenever the documents or embedding model change.
7. **Model limits.** Groq's paid tier or a backup model, so a full evaluation fits in one run and one provider being down doesn't stop the app.
