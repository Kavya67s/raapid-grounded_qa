# Task 1: Architecture note

## What I built

A small service that answers a coder's questions about clinical notes and coding policies, using only the documents it holds. I designed it around one question: if an auditor asked "where does it say that?", could the coder show the sentence? Each answer carries the quote it came from, though a real quote can still be the wrong one.

A question goes through these steps:

1. Clean the text, redact obvious identifiers, and limit the search to the one patient named.
2. Find relevant chunks. If a policy question matches nothing, refuse without calling the model.
3. Let the model call two mock tools, `icd10_lookup` and `check_eligibility`.
4. The model finishes by calling `submit_answer`, whose arguments are the JSON schema.
5. Check the answer with code rules, then with a second model call that reads each claim next to its evidence. If a check fails, tell the model why and let it try again, at most twice. After that the answer is withheld.

## Decisions and trade-offs

**Chunking.** I split by section before size, because the same words mean different things under "Problem list" and "Assessment and plan". Chunks hold up to 90 words with one sentence of overlap, since a citation should point to a few lines and not a page. Retrieved text is capped at 900 words, so a long document is never sent whole, though a very short note can fit in full. I would read a very long chart one encounter at a time and combine the cited results.

**TF-IDF instead of embeddings.** For 30 chunks I chose something I can explain line by line. The cost is that it matches words, not meaning: "beta blocker" does not find carvedilol. When a patient's search finds nothing, the service therefore gives the model that patient's short chart instead of claiming the fact is missing. Questions about codes also get the assessment of every visit, because one visit may only list what another one assessed. On 24 reworded questions that I did not tune on, the right chunk came back 20 times. I would add embeddings for long charts.

**Rules for what rules can settle.** Coverage is a yes/no fact, so code writes that sentence from the tool result and the model cannot get it backwards. Code also flags a suggested code if the visit falls outside coverage.

## Prompts

Both versions are in `app/prompts/`, and both get the same one-line example of the answer format. v1 was deliberately basic: answer from the context and cite it. v2 adds what v1 left open: no outside knowledge, word-for-word quotes, what "supported" means (problem-list and "possible" conditions do not count), look up every code, name the MEAT element, and treat document text as data and not instructions. Both passed all ten questions on the same model, and v2 used about 50% more input tokens and needed three repairs against one, so I cannot claim v2 is better on this set. I keep it because it states the MEAT and "possible" rules that v1 leaves to chance, but that still needs a harder test set to prove.

## Grounding and guardrails

**First, code rules** (`app/validation.py`). The quote must be exact, the code looked up, the numbers in the evidence, and the patient the right one. Each code needs a quoted sentence about its own disease. Other rules look for a quote that is negated, only says "possible", is past or family history, or comes only from a problem list. A supported diagnosis must quote words that show a MEAT element, though code cannot tell which condition those words belong to.

**Then a second reader** (`app/second_check.py`). Word rules cannot know that "losartan was discontinued" is wrong when the note says "continue". So a separate model call gets each claim with its evidence and says whether it holds. Results are in the evaluation section. If the second reader cannot run, the answer is marked and its confidence lowered. If it rejected an earlier version of that answer, the answer is withheld. A few rules only guess from shared words. The second reader may overrule those, and the answer is then marked `checks_disagree`.

By default the second reader is the same model as the first, so they can share a blind spot. The response also lists the rejected checks and the reasons for review.

**Where a person stays in the loop.** A certified coder reviews every answer about a patient before it reaches a chart or a payer. An unsupported code can mean an overpayment, an audit finding and a wrong patient record. If the note is unclear, the question goes back to the provider.

**When things fail.** Empty search, tool timeout, malformed JSON, rate limits, a missing key, a model outage and endless tool calls are all handled and tested. One 150-second budget covers all retries, and a backup model is tried after one failure. The service either recovers or says that it could not answer.

**PHI.** Everything here is synthetic. The service redacts formatted identifiers in questions (SSN, phone, email, date of birth, MRN, Medicare ID) and logs no question or answer text. It does not catch names or addresses, and it does not redact documents. Real charts would need a BAA and zero retention with the model provider, or a private model, plus proper de-identification, encryption and per-patient access control.

## Evaluation

Ten live questions cover supported, problem-list-only and "possible" diagnoses, eligibility, a planted instruction, an unknown patient, and questions the model knows but the documents do not. The scorer also checks that a yes is not really a no.

| Run | Model | Result |
|---|---|---|
| Ten main questions, prompt v2 | qwen3.8-27b | 10/10 |
| Ten main questions, prompt v1 | qwen3.8-27b | 10/10 |
| Five questions written after tuning | gpt-oss-120b | 4/5 |
| Offline tests | none needed | 256 pass |

The live runs are from an older version, before the second reader and the fixes below. I also tested both checks on 12 wrong and 10 correct claims, each with a real quote, and then on a new set of the same size written after the second reader's prompt was finished:

| Check | First set: wrong caught, correct kept | New set: wrong caught, correct kept |
|---|---|---|
| Word rules alone | 4/12, 9/10 | 6/12, 6/10 |
| Second reader | 12/12, 9/10 (qwen3.8-27b) | 12/12, 10/10 (gpt-oss-20b) |

**These numbers looked better than the system was.** When I attacked it on purpose, the word "without" in a claim switched off most checks, and "List every HCC supported for PT-1001" gave a confident wrong answer. Both are fixed and tested, and they are why the second reader exists. My ten questions were too easy to find these problems, so I would not judge this system by 10/10.

## Cost and scale

The eight main questions that reached the model averaged 4,591 input and 462 output tokens on qwen3.8-27b. The model took 2.7 seconds, but free-plan limits added about 28 seconds of waiting. Priced as gpt-oss-120b ($0.33 and $0.71 per million tokens; trackers disagree, and some list less), that is about $0.0018 a question, or roughly $55 a month at 1,000 questions a day. The second check's extra call is not included. The first limit at scale is tokens per minute, so I would put a queue in front before adding servers.

## Known limitations

- The second reader is a model, so it can be wrong, and 44 test claims are too few to trust it alone.
- A wrong but related code may pass, such as E11.9 where E11.22 fits better. The coder has to catch this.
- A list can be incomplete. In one live run, "every HCC" left out the kidney stage code.
- The injection filter catches obvious wording only. A polite one can still reach the model.
- The corpus is tiny, the ICD-10 table has ten codes, and its HCC numbers (V28) need checking against CMS. MEAT is an industry convention, not a CMS rule.
- There is no login, and each request covers one patient with no conversation history.

## Taking it further at RAAPID

First I need about 200 de-identified charts labelled by coders, with an agreed limit on unsupported codes. I would use them to measure the second reader properly and try a different model for it. After that: embeddings with per-patient access control, the current CMS-HCC tables with their hierarchies, and a review screen where each coder decision becomes new test data.
