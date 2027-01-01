# Task 1: Architecture note

## What I built

A small service that answers a coder's questions about clinical notes and coding policies. It uses only the documents it has. If an auditor asks "where does it say that?", the coder should be able to show the sentence. So every claim comes with its quote or its lookup.

What happens to a question:

1. Clean the text, hide things like phone numbers, and search only the patient named in the question.
2. Find the matching chunks. If nothing matches, refuse without calling the model.
3. The model can call two mock tools: `icd10_lookup` and `check_eligibility`.
4. The model ends by calling `submit_answer`. Its arguments are my JSON schema.
5. Code rules check the answer. Then a second model reads each claim next to its evidence. If a check fails, the model hears why and tries again, two times at most. After that the answer is not shown.

## Main choices

**Chunking.** I split by section first, because the same words mean different things under "Problem list" and under "Assessment and plan". A chunk has up to 90 words, with one sentence of overlap, so a citation points to a few lines and not a page. At most 900 words go to the model. For a very long chart, I would read one visit at a time and then join the cited results.

**TF-IDF, not embeddings.** With only 30 chunks I wanted a search I can explain line by line. The downside is that it matches words, not meaning. It cannot link "beta blocker" to carvedilol. So if a patient search finds nothing, the model gets that patient's main sections, and the service does not claim the fact is missing. A question about codes also gets the assessment from every visit, because one visit may only list what another visit checked. On 24 reworded questions, the right chunk was found 23 times and came first 15 times, after I added some everyday words such as "phone visit". For long charts I would add embeddings.

**Coverage is written by code.** "Was the patient covered?" is yes or no, so code writes that sentence from the tool result. The model cannot turn it around. Code also warns if the visit was outside coverage.

## Prompts

Both versions are in `app/prompts/`. v1 was basic: answer from the context and cite it. v2 adds what v1 missed: no outside knowledge, exact quotes, what "supported" means (problem-list and "possible" conditions do not count), look up every code, name the MEAT element, and treat document text as data, not as instructions.

I compared them on an older version without the second reader. Both passed all ten questions, and v2 used 50% more input tokens and needed three repairs against one. So I cannot say v2 is better on this set. I kept it because it states the MEAT and "possible" rules clearly.

## Guardrails

**Code rules** (`app/validation.py`) come first. The quote must be exact, the code must be looked up, the numbers must be in the evidence, and it must be the right patient. A code for a patient needs a quoted sentence about that disease. A diagnosis is rejected if the quote only says "possible", is about the past or the family, or comes only from a problem list. The quote must also show a MEAT element. These rules only know certain wordings.

**A second reader** (`app/second_check.py`) then checks the meaning. It is a different model, so no model checks its own answer. It sees the question, each claim and its evidence, and says if the claim holds and if the question was answered. If it cannot run, the answer is not shown.

I first tried to do all of this with more word rules. They rejected correct answers and still missed reworded mistakes, so the second reader replaced most of them. The rules I kept can still reject a correct answer.

**A person decides.** A certified coder reviews every answer about a patient before it goes to a chart or a payer, because an unsupported code can mean an overpayment and an audit finding.

**When something fails.** I handle and test empty search, tool timeout, broken JSON, rate limits, a missing key, a model that is down, and endless tool calls. One question gets 150 seconds in total, checked between calls.

**PHI.** All data here is made up. The service hides SSN, phone, email, date of birth, MRN and Medicare ID in questions, and does not log question or answer text. It does not catch names or addresses, and it does not hide anything inside documents. Real charts would need a BAA and zero retention with the model provider (or a private model), proper de-identification, encryption and access control per patient.

## Evaluation

The questions cover supported, problem-list-only and "possible" diagnoses, eligibility, a planted instruction, an unknown patient, and missing facts.

| Live run | Answering model, second reader | Result |
|---|---|---|
| **Ten main questions, final code** | nemotron-3-ultra, nemotron-3.5-super | **10/10 and 9/10** (two runs) |
| **Five extra questions, final code** | same pair | **5/5 and 5/5** |
| **Three harder questions, final code** | same pair | **3/3 and 3/3** |
| Older version: ten main, prompts v1 and v2 | qwen3.8-27b, none | 10/10 each |

The one miss: asked for a dose that is not in the note, the service correctly said so, but labelled it "answered" and not "insufficient_context". Four earlier runs lost a point. Once it was a real miss: gpt-oss-120b left out the COPD code. Three times the answer was right and my scorer was wrong, for example it read "no exacerbation" as a "no". I fixed the scorer, added tests, and ran everything again. In two of the harder questions I planted polite instructions that my filter does not catch, and the answers still held. There are also 364 offline tests.

I also tested the checks with wrong claims that have real quotes. Each set has 12 wrong and 10 correct claims:

| Claim set | Code rules: wrong caught, correct kept | Second reader (nemotron-3.5-super) |
|---|---|---|
| First set | 3/12, 10/10 | 12/12, 10/10 |
| Written after the reader's prompt | 4/12, 9/10 | 12/12, 10/10 |
| Yes/no mix-ups | 0/12, 10/10 | 12/12, 10/10 |
| ICD-10 codes and HCCs | 10/12, 10/10 | 11/12, 10/10 |

**These scores look better than the system is.** An older version also got 10/10, but "List every HCC supported for PT-1001" gave a confident wrong answer. That question is now in the harder set. Still, 18 questions that I wrote myself are too few.

## Cost and scale

On the 10 main questions, a question that reached the model used 5,903 input and 1,549 output tokens on average and took 22 seconds, second reader included. The 3 harder ones took 47 on average, and the slowest took 115. The model thinks for a long time, and 8 of 32 answers needed a repair, which is too many. At $0.33 and $0.71 per million tokens (gpt-oss-120b, the higher of two listed prices), 1,000 questions a day would cost about $91 a month. With thousands of documents a day, the tokens-per-minute limit comes first, so I would put a queue in front.

## Known limits

- The second reader is a model, so it can be wrong too. Both models are from NVIDIA, so they may share blind spots.
- A wrong but related code can pass if the better code is not in my ten-code table. The coder has to catch this.
- A list can be incomplete. The injection filter only knows obvious wording, and it also removes the text after it in that section.
- The data is tiny. The HCC numbers (V28) need checking against CMS. MEAT is an industry habit, not a CMS rule.

## Next steps at RAAPID

First I need about 200 de-identified charts labelled by coders, and an agreed limit for unsupported codes. Then embeddings with access control per patient, the current CMS-HCC tables with their hierarchies, and a review screen where each coder decision becomes new test data.
