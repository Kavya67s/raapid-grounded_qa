# Task 2: Written answers

**Walkthrough video (watch Part 1 before Part 2):** [Part 1: the live app](https://www.loom.com/share/d2837612e27449709cb6cd1e3dbc9ce5), then [Part 2: how it works and results](https://www.loom.com/share/921edddb19574f21a0e58839d9bfe227)

## 1. Debug it

This really happened in my Task 1 build. In my first live runs, every answer came back as an error, even though the search and the codes were right.

**How I found it.** My service does not show an answer that fails the format check, so I saw an error and not a wrong answer. I printed the raw replies. The JSON was valid, but the field names were wrong. The model wrote `"claim"` where I needed `"text"`, and it wrote citations as plain text. Both retries made the same mistake.

**The bug.** Pydantic puts nested parts of a schema in a separate `$defs` section and points to them with `$ref`. The model acted as if it never saw that section, so it guessed the names. I put everything in one place, added a short example, and wrote a test that no `$ref` is left.

**The bigger mistake.** I thought that if I send a schema, the model will follow it. My offline tests could not catch this, because I wrote the fake replies myself, in the right format. Now I always check the format on my side, and I would run a small live test after every model or schema change. I would also watch the retry rate, because it goes up before users see errors.

Half-finished JSON is handled the same way. I do not try to repair it by hand, because a "not supported" line could be lost and nobody would notice.

## 2. RAG vs. long-context vs. fine-tuning

**I would start with RAG.** A coder needs to see the sentence behind each code. The rules change every year, and a document is easy to update. I can also limit each search to one patient.

**I would use long context** when the question is about a whole visit, such as "list every supported condition". If the search misses one part there, we miss a diagnosis. It costs more, and I would still ask for exact quotes.

**I would use fine-tuning** for one small job only, such as "does this text show MEAT evidence, yes or no?" It needs a few thousand examples checked by coders. I would not train coding rules into a model. They get old, as we saw when CMS-HCC moved from V24 to V28, and the model cannot cite them.

**What would change my mind:**

- If the search misses too much, I would send the whole visit.
- If volume grows and cost becomes the problem, I would fine-tune a small model for that one job and keep RAG for the rules.
- If accuracy must be higher, I would add a second check and more human review before paying for a bigger model.

## 3. Cost and latency estimate

**What I assumed:** 50,000 summaries a month. Each one has 2,000 tokens of context, about 700 tokens of instructions and tool definitions, and 300 tokens of output. The small model costs $0.33 in and $0.71 out per million tokens (gpt-oss-120b on Groq). Some lists still show $0.15 and $0.60, so I used the higher price. For a large model I assumed $3 and $15.

| Design | Input | Output | Small model | Large model |
|---|---|---|---|---|
| One model call, code runs the tool | 135M | 15M | **about $55/month** | about $630/month |
| Two model calls, the tool result goes back to the model | 278M | 17.5M | about $104/month | about $1,095/month |
| One model call plus a second check | 270M | 30M | about $110/month | about $1,260/month |

**Speed.** A simple call takes about 2 to 3 seconds. I measured 2.7 seconds with qwen3.8-27b. At 3 seconds each, 1,700 documents a day take about 1.5 hours for one worker. My Task 1 setup is slower, about 22 seconds, because that model thinks more and there is a second check. With its token use, 50,000 a month would cost about $150.

**The one change I would make:** use the batch API, which is listed at 50% off. Nobody is waiting on screen for these summaries. The model and the prompt stay the same, so accuracy should too. It works with the one-call design, where code runs the tool.

## 4. Failure-mode audit

My Task 1 flow is: pick the patient, search, let the model call tools, check every claim, retry at most twice, then answer or refuse.

| What can go wrong | How I know | What I have now | What I would add |
|---|---|---|---|
| The quote is real, but it does not prove the claim | My code rules caught only 17 of 48 such claims | A second model checks each claim, and a coder reviews it | Test the second check on charts labelled by coders |
| The search misses something, and the tool says it is not in the chart | It happened. One answer wrongly said that diabetes was not supported | Code questions now get the assessment from every visit, and the second check sees the patient's whole chart, up to 900 words | Embeddings, and a search test on labelled charts before each release |
| The model or a tool is slow or blocked by a rate limit | It happened many times on free plans | Timeouts, retries, a time limit for each question, and low confidence when a tool fails | A queue with a limit on parallel calls |

## 5. Evaluating suggested HCC codes

Two good coders can disagree, so there is no perfect answer key. I would do this:

1. **Build a reference set.** Two certified coders label each chart on their own: supported, not supported, or ask the doctor. A third coder settles the differences. How often the first two agree shows what we can expect from the model.
2. **Measure correctness.** I would check precision and recall for each HCC, so that rare conditions are not hidden in an average. A wrong suggestion is worse than a missed one, because it can lead to overpayment, and RADV audits look for that.
3. **Measure two kinds of hallucination.** *Made up*: the quote or the code does not exist. Code can check this every time. *Not supported*: the quote is real but does not prove the code. Coders must judge this on a sample.
4. **Keep checking after launch.** I would track what coders accept, edit and reject. I would also review a random sample, so that people do not start trusting the tool blindly. After every prompt or model change, I would run the reference set again.

## 6. Deployment call

**I would not use it with real patient data yet.** If RAAPID's team needs it tomorrow, I would give them a demo with made-up documents only. A public version of this is already live on Railway: [raapid-grounded-qa-production.up.railway.app](https://raapid-grounded-qa-production.up.railway.app). For the team, I would set it up like this:

- **Hosting:** one container on a private network, with the model key in a secrets manager.
- **Access:** company login for a small group, with a request limit for each person.
- **Monitoring:** the tool already logs status, retries and speed, without any question or answer text. I would add charts and alerts.
- **Rollback:** the code, prompt, model and documents would share one version number, so going back is one step. I have not built this yet.

**Before real users or real charts, I would want:**

- a BAA and zero retention with the model provider
- access control for each patient, encryption and audit logs
- de-identification that also catches names
- a test on charts labelled by coders, with an agreed pass mark

A certified coder must accept or reject every code. Nothing should go to a payer automatically.
