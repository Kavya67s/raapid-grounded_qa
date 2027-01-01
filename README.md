# Grounded clinical document QA

This is my submission for the RAAPID Applied AI Engineer assignment.

**The app is live: [raapid-grounded-qa-production.up.railway.app](https://raapid-grounded-qa-production.up.railway.app)**

It is hosted on Railway, so you can try it in your browser without installing anything. Click an example question, or type your own. A new answer usually takes 20 to 40 seconds.

**Walkthrough video: two parts. Please watch Part 1 before Part 2.**

1. [Part 1: the live app (4:26)](https://www.loom.com/share/d2837612e27449709cb6cd1e3dbc9ce5)
2. [Part 2: how it works, results and Task 2 (4:12)](https://www.loom.com/share/921edddb19574f21a0e58839d9bfe227)

My written answers: [architecture note](docs/architecture_note.pdf) and [Task 2](docs/task2_answers.pdf).

You ask a question about a patient note or a coding policy. The service finds the right part of the documents, answers from it, and shows the exact sentence or the lookup it used. If the documents don't have the answer, it says so. It does not guess.

Example:

```
Q: Is congestive heart failure supported for submission for PT-1001?
A: Congestive heart failure is not supported for submission for PT-1001 because it appears
   only on a problem list with no MEAT element documented in any face-to-face encounter
   note. [note-1001-b#2][note-1001-b#3][policy-meat#2][policy-meat#1]
```

All patients, notes and policies here are made up. Please don't put real patient data in it.

## How to run it

You need Python 3.11 or newer and an API key. I used NVIDIA's API because the key is free ([build.nvidia.com](https://build.nvidia.com)). Any OpenAI-compatible API works, for example Groq. An answer takes about 20 seconds, sometimes longer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env               # open .env and paste your key
```

Start the web page:

```bash
uvicorn app.api:app
```

Then open http://127.0.0.1:8000. Click one of the example questions to start. The API docs are at `/docs`.

Or use the terminal:

```bash
python -m app.cli --pretty "Which ICD-10 codes are supported for the diabetes and kidney disease of PT-1001?"
python -m app.cli --pretty "What is the recommended starting dose of apixaban for atrial fibrillation?"
```

The second question is not covered by the documents, so the service should refuse. Remove `--pretty` to see the full JSON.

To see what happens when a tool is down (this can take one or two minutes, because the model keeps trying):

```bash
SIMULATE_TOOL_TIMEOUT=icd10_lookup python -m app.cli --pretty "Which ICD-10 code fits the COPD of PT-1002?"
```

On Windows PowerShell, set it first:

```powershell
$env:SIMULATE_TOOL_TIMEOUT="icd10_lookup"
python -m app.cli --pretty "Which ICD-10 code fits the COPD of PT-1002?"
Remove-Item Env:SIMULATE_TOOL_TIMEOUT
```

## How it works

1. Clean the question and hide things like phone numbers and SSNs.
2. Search only the notes of the patient in the question, plus the policies.
3. If nothing matches, stop here and say so. This mostly means the question is off topic, but unusual wording can cause it too. No model call is made. For a patient question, send that patient's main sections instead, because the words may just be different.
4. Send the matching parts to the model. It can call two tools: `icd10_lookup` and `check_eligibility`.
5. Check the model's answer with code. Is the quote real? Was the code looked up? Is the quote about the same disease as the code? Does the note say "possible"?
6. Ask a second, different model whether each quote really supports its claim, and whether the question was answered. If it can't run, don't show the answer.
7. If a check fails, tell the model what was wrong and let it try again, two times at most. If it still fails, don't show the answer.

Every answer about a patient is marked for review by a certified coder.

## Where things are

| Path | What is in it |
|---|---|
| `app/service.py` | The main flow |
| `app/validation.py`, `app/wording.py` | The checks on the model's answer |
| `app/chunking.py`, `app/retrieval.py` | Splitting documents and searching them |
| `app/second_check.py` | The second model call that compares claims with their quotes |
| `app/tools.py` | The two mock tools |
| `app/llm.py` | Talks to the model, with retries and backup models |
| `app/prompts/` | First prompt (v1) and improved prompt (v2) |
| `app/api.py`, `app/static/` | API and web page |
| `data/` | Made-up notes, policies and lookup tables |
| `tests/`, `evals/` | Offline tests and live evaluation |
| `docs/` | Architecture note and Task 2 answers |

## Tests

```bash
python -m pytest -q                        # offline, no key needed
python -m evals.run_eval --reworded        # offline, search test with reworded questions
python -m evals.run_eval                   # live, 10 main questions
python -m evals.run_eval --fresh           # live, 5 extra questions
python -m evals.run_eval --prompt v1       # live, with the first prompt
python -m evals.run_eval --resume          # live, ask again only the questions that hit a rate limit
python -m evals.run_extra                  # live, 3 harder questions
python -m evals.run_second_check           # live, 22 tricky claims for the second check
python -m evals.run_second_check --set fresh     # live, 22 more claims written later
python -m evals.run_second_check --set meaning   # live, 22 claims that are mostly yes/no mix-ups
python -m evals.run_second_check --set codes     # live, 22 claims about ICD-10 codes and HCCs
```

On a free plan the live runs are slow because of rate limits. Full answers from the two final runs are in `evals/results/`, and earlier runs are in `evals/results/older/`.

## What it can't do yet

- A wrong answer with a real quote can still get through. The code checks are simple, and the second check is a model that can be wrong too. That is why a coder has to review it.
- The search also works on words. In a test with 24 reworded questions, it found the right part 23 times, and ranked it first 15 times.
- It answers about one patient at a time and doesn't remember earlier questions.
- If a code question matches no document, it says no, even when the code is in its lookup table.

There is more on this in [the architecture note](docs/architecture_note.md).

## Hosting

The app is live on Railway: https://raapid-grounded-qa-production.up.railway.app. It uses a free model key with daily limits, so it can be slow. If it is down, please run the app on your computer with the steps above. `render.yaml` is an extra setup file for Render, which I have not used.

For other hosts there is a `Dockerfile`. Set `LLM_API_KEY` as a secret on the host, and set `TRUST_PROXY=1` if the host puts a proxy in front (Railway does). `/health` is the health check. The public page has daily and per-visitor limits. They slow down misuse of the free quota, but they are not real access control.
