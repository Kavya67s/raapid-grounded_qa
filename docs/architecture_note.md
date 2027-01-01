# Task 1: Architecture note

## What I built

A small service that answers a coder's questions about clinical notes and coding policies, using only the documents it holds. I designed it around one question: if an auditor asked "where does it say that?", could the coder show the sentence? Each claim carries its quote or its lookup, though a real quote can still be the wrong one.

A question goes through these steps:

1. Clean the text, redact obvious identifiers, and limit the search to the one patient named.
2. Find relevant chunks. If nothing matches, refuse without calling the model.
3. Let the model call two mock tools, `icd10_lookup` and `check_eligibility`.
4. The model finishes by calling `submit_answer`, whose arguments are the JSON schema.
5. Check the answer with code rules, then with a second model call that reads each claim next to its evidence. If a check fails, tell the model why and let it try again, at most twice. After that the answer is withheld.

## Decisions and trade-offs

**Chunking.** I split by section before size, because the same words mean different things under "Problem list" and "Assessment and plan". Chunks hold up to 90 words with one sentence of overlap, since a citation should point to a few lines and not a page. Retrieved text is capped at 900 words, so a long document is never sent whole, though a very short note can fit in full. I would read a very long chart one encounter at a time and combine the cited results.

**TF-IDF instead of embeddings.** For 30 chunks I chose something I can explain line by line. The cost is that it matches words, not meaning: "beta blocker" does not find carvedilol. When a patient's search finds nothing, the service gives the model that patient's main sections instead of claiming the fact is missing. A matched note also brings its results and assessment, and questions about codes get the assessment of every visit, because one visit may only list what another one assessed. On 24 reworded questions, the right chunk came back 23 times and ranked first 15 times, after I added some everyday words such as "phone visit". I would add embeddings for long charts.

**Rules for what rules can settle.** Coverage is a yes/no fact, so code writes that sentence from the tool result and the model cannot get it backwards. Code also flags a suggested code if the visit falls outside coverage.

## Prompts

Both versions are in `app/prompts/`, and both get the same one-line example of the answer format. v1 was deliberately basic: answer from the context and cite it. v2 adds what v1 left open: no outside knowledge, word-for-word quotes, what "supported" means (problem-list and "possible" conditions do not count), look up every code, name the MEAT element, and treat document text as data and not instructions. On an older version without the second reader, both passed all ten questions, and v2 used 50% more input tokens and three repairs against one, so I cannot claim it is better on this set. I keep it because it spells out the MEAT and "possible" rules.

## Grounding and guardrails

**First, code rules** (`app/validation.py`), for what code can settle. The quote must be exact, the code looked up, the numbers in the evidence, and the patient the right one. Each code applied to a patient needs a quoted sentence about its own disease, and each HCC must belong to its code. A diagnosis is rejected if the quote only says "possible", is past or family history, or comes only from a problem list, in the wordings the rules know. It must also quote words that show a MEAT element.

**Then a second reader** (`app/second_check.py`), for what needs reading. A different model gets the question and each claim with its evidence, except coverage claims, which code writes. It says whether each claim holds and whether the question was answered. A model never checks its own answer. If it cannot run, the answer is withheld.

**What I removed.** I first tried to catch wrong meaning with more word rules. They rejected correct answers and still missed reworded mistakes, so the second reader replaced most of them. The rules that remain can still reject a correct answer.

**Where a person stays in the loop.** A certified coder reviews every answer about a patient before it reaches a chart or a payer. An unsupported code can mean an overpayment and an audit finding.

**When things fail.** Empty search, tool timeout, malformed JSON, rate limits, a missing key, a model outage and endless tool calls are all handled and tested. One 150-second budget, checked between calls, covers all retries, and a backup model, if one is set, is tried after one outage.

**PHI.** Everything here is synthetic. The service redacts formatted identifiers in questions (SSN, phone, email, date of birth, MRN, Medicare ID) and logs no question or answer text. It does not catch names or addresses, and it does not redact documents. Real charts would need a BAA and zero retention with the model provider, or a private model, plus proper de-identification, encryption and per-patient access control.

## Evaluation

Ten live questions cover supported, problem-list-only and "possible" diagnoses, eligibility, a planted instruction, an unknown patient, and facts missing from the documents.

| Live run | Answering model, second reader | Result |
|---|---|---|
| **Ten main questions, final app code** | nemotron-3-ultra, nemotron-3.5-super | **10/10**, one repair |
| **Five extra questions, final app code** | same pair | **5/5** |
| **Three harder questions, final app code** | same pair | **3/3** |
| Older version: ten main, v1 and v2; five extra | qwen3.8-27b, none | 10/10 each; 5/5 |
| Older version: five extra | gpt-oss-120b, none | 4/5 |

An earlier run scored 9/10 because my scorer misread a correct "no mention of diabetes", so I fixed the scorer and ran again. In two of the harder questions I planted polite instructions that my filter does not catch, and the answers still held. The default Groq pair (gpt-oss-120b, gpt-oss-20b) has not had a full run, because its free limit is small. All 346 offline tests pass.

I also tested the checks on claims with real quotes. Each set has 12 wrong and 10 correct claims:

| Claim set | Code rules: wrong caught, correct kept | Second reader (nemotron-3.5-super) |
|---|---|---|
| First set | 3/12, 10/10 | 12/12, 10/10 |
| Written after the reader's prompt | 4/12, 9/10 | 12/12, 10/10 |
| Yes/no mix-ups | 0/12, 10/10 | 12/12, 10/10 |
| ICD-10 codes and HCCs | 10/12, 10/10 | 11/12, 10/10 |

These sets test single claims, not full answers.

**10/10 looks better than the system is.** An older version also scored 10/10, yet "List every HCC supported for PT-1001" gave a confident wrong answer. That question is now one of the harder three, but 18 questions are still too few.

## Cost and scale

The eight questions that reached a model averaged 5,080 input and 1,440 output tokens and 20 seconds, second check included; the slowest took 46. Nemotron thinks at length; qwen3.8-27b used 462 output tokens and 2.7 seconds without the second check. At $0.33 and $0.71 per million tokens (gpt-oss-120b, the higher of two listed prices), 1,000 questions a day would cost about $81 a month with nemotron's token counts. Thousands of documents a day would first hit the tokens-per-minute limit, so I would put a queue in front.

## Known limitations

- The second reader is a model, so it can be wrong.
- A wrong but related code can pass if the better one is not in my ten-code table. The coder has to catch this.
- A list can be incomplete. The injection filter removes obvious wording only, along with the rest of that section.
- The corpus is tiny, the ICD-10 table has ten codes, and its HCC numbers (V28) need checking against CMS. MEAT is an industry convention, not a CMS rule.

## Taking it further at RAAPID

First I need about 200 de-identified charts labelled by coders, with an agreed limit on unsupported codes. After that: embeddings with per-patient access control, the current CMS-HCC tables with their hierarchies, and a review screen where each coder decision becomes new test data.
