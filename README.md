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

## Usage

```
poetry run python app.py                     # ask questions interactively; type quit to exit
poetry run python app.py --question "..."    # answer one question and exit
poetry run python app.py --rebuild           # rebuild the index first
```

A real run:

```
$ poetry run python app.py --question "What is the speed limit for a car towing a caravan on a dual carriageway?"
Reusing index with 272 chunks
Index ready: 272 chunks from greg3000/AI-Eng-Exercise at f05ca68
Answer: The speed limit for a car (or motorcycle, car‑derived van or dual‑purpose vehicle) towing a caravan or trailer on a dual carriageway is 60 mph (96 km/h).
Sources:
  - Speed limits, Full document (updated 2015-04-06)
```

An off-topic question, such as "How do I bake sourdough bread?", gets "The documents do not cover this question." without a model call.

The first run downloads the documents from GitHub at a pinned commit and the embedding model from Hugging Face, then builds the index: about 25 seconds in a fresh clone. Later runs reuse the index and are ready in about 3 seconds; only the model call needs a network connection. The index rebuilds itself when a setting that changes its contents changes (repository, commit, folder, embedding model or chunk size). **After changing the parsing or chunking code, run with `--rebuild`**, because code changes are not detected.

## Model and provider

- **Answers:** `openai/gpt-oss-120b` on Groq's free tier, at temperature 0, with structured output (answer, answerable flag, cited chunk IDs). The build started on Gemini, but its free tier allowed 20 requests a day, too few to run the evaluation. Switching to Groq changed only the model setup; the prompt, output schema and chain stayed the same.
- **Evaluation judge:** `qwen/qwen3.8-27b` on Groq, a different model family from the answering model, so it does not grade its own model's answers.
- **Embeddings:** `BAAI/bge-small-en-v1.5`, run locally with fastembed. No API key, no rate limit, and it works offline after the first download.
- **LangChain** is used only for the model step: the prompt template, the Groq chat model and parsing into a Pydantic model. Retrieval calls fastembed and Chroma directly, because wrapping them would add code rather than remove it. LangSmith settings are in `.env.example` but tracing is not wired in: it was planned and cut for time (next steps).

## How the documents are used

```
GitHub archive (pinned commit) -> parse + clean -> chunk by section -> embed -> Chroma
question -> embed -> top 8 chunks -> similarity check -> model (structured output) -> check citations -> answer + sources
```

- **Source.** The documents and the eval file are read from one GitHub archive at a pinned commit, in memory, with HTTPS, a host allowlist and size limits. Nothing from them is stored in this repository.
- **Parsing.** Each header becomes metadata (title, URL, last-updated date, licence), and a missing field fails loudly with the file name. Boilerplate lines and broken bullet points are cleaned up.
- **Chunking.** Text is split on `## ` headings. Tables that were flattened into one cell per line are rebuilt as labelled rows ("Header: value; Header: value"). Whole paragraphs are packed into chunks of up to 400 tokens, counted with the embedding model's own tokenizer. Every chunk starts with "Title > Section (last updated date)". This gives 272 chunks.
- **Retrieval.** Chunks are stored in a local Chroma index with cosine similarity, and each question retrieves the top 8.
- **Refusal.** If the best chunk scores below 0.61, the app says the documents do not cover the question without calling the model. The threshold was set halfway between off-topic and supplied questions (see [docs/EVALUATION.md](docs/EVALUATION.md)). For in-domain questions the documents do not answer, the model sets `answerable` to false.
- **Grounding.** The prompt tells the model to answer only from the supplied chunks, to treat them as data rather than instructions, to cite chunk IDs, and to say which part of a question is not covered.
- **Contradictions.** The documents contain real conflicts, for example two different online fees for a provisional licence, and two chargepoint grant amounts in documents from different years. The prompt tells the model to report both values with their sources and dates rather than pick one, and not to treat different conditions (online versus post) as conflicts. Dates are shown but never treated as proof, because some are unreliable. Details: [docs/DATA_NOTES.md](docs/DATA_NOTES.md).
- **Citations are checked in code.** A cited ID that was not retrieved is dropped. An answer left with no valid source gets a warning.

## Evaluation

```
poetry run python scripts/evaluate.py --calibrate   # choose the refusal threshold; no model calls
poetry run python scripts/evaluate.py               # retrieval, answers, grades and report
poetry run python scripts/evaluate.py --spot-check  # a sample of grades for checking by hand
```

| Measure | Result |
|---|---|
| Retrieval: expected document in the top 8 | 50/50 (49 at rank 1) |
| Supplied questions, graded by the judge | 29 correct, 19 partial, 0 incorrect (48 of 50 run) |
| Answerable questions refused | 1 |
| Hand-written edge cases passed | 7/10 |

The supplied eval file is used for:
- answer quality against its reference answers;
- the retrieval hit rate, since each row is about one known document;
- false refusals, since every question should be answered;
- the lower end of the threshold calibration;
- a fixed benchmark for checking changes.

It has no unanswerable questions, so `eval/extra_cases.csv` adds 10 edge cases: off-topic questions, gaps in the documents, a false premise, both real conflicts, an apparent conflict and an instruction to ignore the documents. The set is small and used for both tuning and scoring, so the results are slightly optimistic.

Two supplied rows were not run because the answering model reached Groq's daily limit of 200,000 tokens. Each answer uses about 4,000 to 6,000 tokens, so a full run needs more than one day's allowance on the free tier. The script saves results as it goes and resumes where it stopped: `--limit N` caps new answers, and `--limit 0` only grades and rewrites the report.

- [docs/EVALUATION.md](docs/EVALUATION.md): method, results, failure analysis and limitations.
- [docs/EVAL_RESULTS.md](docs/EVAL_RESULTS.md): per-question results, generated by the script.
- [docs/DATA_NOTES.md](docs/DATA_NOTES.md) and [docs/CORPUS_STATS.md](docs/CORPUS_STATS.md): data problems found by hand, and generated corpus statistics.

## Development

```
poetry run pytest                      # 58 offline tests: fake embeddings and a fake model, no key needed
poetry run pytest -m integration       # one real model call; needs GROQ_API_KEY
poetry run ruff check . && poetry run ruff format --check .
poetry run mypy src app.py tests scripts
poetry run python scripts/audit_corpus.py > docs/CORPUS_STATS.md
```

## AI-assisted coding

I used AI coding assistants throughout and reviewed every change before committing it myself.

- **Cline** built the skeleton and a first version of the parsing and chunking milestone, steered by `.clinerules` (in this repo) and a private milestone plan. Reviewing it with Claude Code showed it did not work: dates failed to parse, the text cleaner was never called, and the audit script printed numbers that no run had produced.
- **Claude Code** (in VS Code) fixed that milestone and built the rest under the same rules: plan first, stop at each milestone for my review, never commit.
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
- a judge whose grades have not been spot-checked by a person;
- some questionable reference answers;
- unreliable document dates;
- answers that sometimes contain Markdown, which shows raw in the terminal.

The next steps, in order of the evidence for them:

1. **Missing secondary facts** (16 of the 19 partial grades). Log whether the chunk holding the fact was retrieved. Then add each retrieved chunk's neighbours, or a prompt rule to include conditions and exceptions. Measure the partial rate.
2. **False premises** (edge case 4). Add a prompt rule to correct wrong claims in the question, and more cases like it.
3. **Hybrid keyword and vector search, or reranking** (edge case 8 missed the document that answered it). Measure the hit rate and edge-case passes.
4. **LangSmith tracing**, planned and cut for time. The settings exist and the LangChain step needs no code change, so every evaluation row would get a trace of its prompt, chunks and output.
5. **Check reported conflicts in code.** Ask the model for a quote for each value, and check that it appears in the cited chunk.
6. **A maintained golden dataset.** Questions reviewed by people, a completed spot check of the judge, fixes to the questionable references, a held-out part never used for tuning, and the threshold reviewed whenever the documents or embedding model change.
7. **Model limits.** Groq's paid tier, or a fallback model, so a full evaluation fits in one run and an overloaded model does not stop the app.
