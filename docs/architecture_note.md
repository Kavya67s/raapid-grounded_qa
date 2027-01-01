# Task 1: Architecture note

**Live app (hosted on Railway):** [raapid-grounded-qa-production.up.railway.app](https://raapid-grounded-qa-production.up.railway.app)  
**Code:** [github.com/Kavya67s/raapid-grounded_qa](https://github.com/Kavya67s/raapid-grounded_qa)  
**Walkthrough video (watch Part 1 before Part 2):** [Part 1: the live app](https://www.loom.com/share/d2837612e27449709cb6cd1e3dbc9ce5), then [Part 2: how it works and results](https://www.loom.com/share/921edddb19574f21a0e58839d9bfe227)

## What I built

I built a small tool for medical coders. You ask a question about a patient note or a coding policy. It answers only from the documents, and it shows the proof for every claim. If the documents do not have the answer, it says so.

What happens when you ask a question:

1. **Clean.** It hides things like phone numbers, and finds which patient you are asking about.
2. **Search.** It looks only in that patient's notes and the policies. If nothing matches, it refuses and does not call the model.
3. **Use tools.** The model can call two mock tools: `icd10_lookup` for codes and `check_eligibility` for insurance.
4. **Answer.** The model must reply in a fixed JSON format.
5. **Check.** Code rules check the answer first. Then a second model checks it again. If a check fails, the model is told why and can try again, two times at most. If it still fails, the answer is not shown.

## Why I built it this way

**Splitting the documents.** I split each note by section, because the same words mean different things in a "Problem list" and in an "Assessment and plan". Each part has up to 90 words, so the proof is a few lines and not a full page. If a section is longer than that, the next part repeats the last sentence, so a fact is not cut in half. The model gets at most 900 words. For a very long chart, I would read one visit at a time and then join the results.

**Simple search.** I used TF-IDF, which matches words. There are only 30 parts, and I can explain every result. The weak side is that it does not understand meaning. For example, it cannot connect "beta blocker" with carvedilol. So if a search for a patient finds nothing, the model gets the main sections of that patient's notes. I tested 24 reworded questions. The right part was found 23 times, and came first 15 times. This was after I added some everyday words, such as "phone visit". For bigger data I would add embeddings.

**Coverage answers.** "Was the patient covered?" is a yes or no question. So code writes that sentence from the tool result, and the model cannot change it.

## Prompts

Both prompts are in `app/prompts/`.

- **Version 1** was basic: answer from the documents and cite them.
- **Version 2** adds clear rules: no outside knowledge, copy exact quotes, look up every code, and do not count "possible" or problem-list-only conditions as supported. It also says that text inside a document is data, not an instruction.

On an older build, both passed all ten questions. Version 2 also used 50% more input tokens and needed more retries (three against one). So I cannot say it is better. I kept it because its rules are clearer.

## Guardrails

- **Code rules** (`app/validation.py`). The quote must be exact, the code must be looked up, and it must be the right patient. "Possible", past, family and problem-list-only conditions are rejected. The quote must also show a MEAT element (monitored, evaluated, assessed or treated). These rules only know certain wordings, and sometimes they reject a correct answer.
- **Second check** (`app/second_check.py`). A different model reads each claim next to its proof and says if the proof really supports it. If this check cannot run, the answer is not shown. I first tried to do this with more word rules, but they missed reworded mistakes.
- **Human review.** A certified coder must review every patient answer. A wrong code can mean a wrong payment and an audit problem.
- **When something breaks.** I handle and test empty search, tool timeout, broken JSON, rate limits, a missing key and a model that is down.
- **Patient data.** All data here is made up. The tool hides SSN, phone, email, date of birth, MRN and Medicare ID in questions, but not names or addresses, and it hides nothing inside documents. Real charts would need a BAA and zero retention with the model provider, proper de-identification, encryption and access control.

## Evaluation results

I asked 18 questions, two times, on the final code. **35 of 36 passed.**

| Live test | Run 1 | Run 2 |
|---|---|---|
| Ten main questions | 10/10 | 9/10 |
| Five extra questions | 5/5 | 5/5 |
| Three harder questions | 3/3 | 3/3 |

The answers came from nemotron-3-ultra, and the second check from nemotron-3.5-super.

**The one miss:** I asked for a dose that is not in the note. The tool correctly said it is not there, but used the label "answered" and not "insufficient_context".

**Older runs:** four of them lost a point. One was a real mistake, where gpt-oss-120b left out the COPD code. In the other three the answer was right and my scoring script was wrong. I fixed the script and ran everything again.

I also tested both checks on 88 tricky claims. Each one has a real quote, but 48 of them are wrong.

| Check | Wrong claims caught | Correct claims kept |
|---|---|---|
| Code rules only | 17 of 48 | 39 of 40 |
| Second check | 47 of 48 | 40 of 40 |

There are also 364 offline tests. **But these scores look better than the tool really is.** An older version also got 10/10, and then gave a confident wrong answer to "List every HCC supported for PT-1001". That question is now in the harder set. Still, 18 questions that I wrote myself are too few.

## Cost and speed

On the main questions, one answer took about 22 seconds and used about 5,900 input and 1,550 output tokens, with the second check included. The harder questions took 47 seconds on average, and the slowest took 115. 8 of 32 answers needed a retry, which is too many. At $0.33 and $0.71 per million tokens (gpt-oss-120b, the higher of two listed prices), 1,000 questions a day would cost about $91 a month. For thousands of documents a day, I would add a queue, because the provider's token limit would come first.

## Known limits

- The second check is also a model, so it can be wrong. Both models are from NVIDIA, so they may make the same mistakes.
- My code table has only ten codes. If the better code is not there, a close but wrong code can pass.
- A list can miss something. The filter for hidden instructions only knows obvious wording, and it also removes the text after it in that section.
- The HCC numbers need checking against CMS. MEAT is an industry habit, not a CMS rule.

## How I would take this to production at RAAPID

1. **Test first.** Get about 200 de-identified charts labelled by coders, and agree on how many wrong codes are acceptable.
2. **Make it safe.** Sign a BAA, and add company login, access control per patient, encryption and audit logs.
3. **Make it scale.** Add embeddings, the current CMS-HCC tables, and a queue for large volumes.
4. **Keep the coder in control.** Build a review screen where the coder accepts or rejects each code. Each decision becomes new test data.
5. **Watch it.** Track speed, cost, retries and how often coders reject an answer. Run the tests again after every change.
