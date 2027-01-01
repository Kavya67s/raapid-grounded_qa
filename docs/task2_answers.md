# Task 2: Written answers

## 1. Debug it

This happened in my own build. In my first live runs, every answer came back as `error`, even though the search and the codes were right.

**How I found it.** The service does not show an answer that fails validation, so I saw an error and not a wrong answer. I printed the raw replies. The JSON was valid but had the wrong shape: `"claim"` instead of `"text"`, and citations as plain strings instead of `{chunk_id, quote}`. Both repair attempts made the same mistake.

**The bug.** Pydantic writes nested schemas as `$ref` pointers to a `$defs` section. The model acted as if it never saw that section, and it guessed the field names. I put the nested parts inline, added a one-line example, and wrote a test that no `$ref` is left.

**The real mistake.** I thought that if I send a schema, the model knows the schema. My offline tests used replies that I wrote myself in the right shape, so they could never catch it. What I learned: always validate on my side, run a small live test when the model or schema changes, and watch the repair rate, because it goes up before users see errors.

Cut-off JSON takes the same path. I do not auto-close it, because a shorter list of claims could lose a "not supported" finding and nobody would notice.

## 2. RAG vs. long-context vs. fine-tuning for HCC coding

**RAG is where I would start.** A coder needs to see the sentence behind a code, the guidelines change every year, and each search can be limited to one patient.

**Long context** fits when the question is about everything in one chart, such as "list every supported condition in this encounter". There, a chunk that retrieval misses is a missed diagnosis. It costs more per call, and I would still require exact quotes.

**Fine-tuning** I would use for one small step only: does this passage show MEAT evidence, yes or no? That needs a few thousand coder-reviewed examples. I would not put coding rules into a model's weights: they go out of date, as the move from CMS-HCC V24 to V28 showed, and they cannot be cited.

**What would change my mind:** if missed retrieval is what limits accuracy, move to whole-encounter context. If volume makes cost the problem and labels exist, fine-tune a small model for that one step and keep RAG for the rules. If the accuracy bar rises, add an independent second check and more human review before paying for a bigger model.

## 3. Cost and latency estimate

**Assumptions:** 50,000 summaries a month, 2,000 tokens of context plus about 700 for instructions and tool definitions, 300 tokens out. Small tier: $0.33 in and $0.71 out per million tokens for gpt-oss-120b on Groq. Other price lists still show $0.15 and $0.60, which would nearly halve these figures, so I used the higher price and would confirm it before budgeting. Large tier: $3 and $15, assumed.

| | Input | Output | Small tier | Large tier |
|---|---|---|---|---|
| One model pass, code runs the tool | 135M | 15M | **about $55/month** | about $630/month |
| Two passes, tool result goes back to the model | 278M | 17.5M | about $104/month | about $1,095/month |
| One pass plus a second reader (about double) | 270M | 30M | about $110/month | about $1,260/month |

**Latency:** about 2 to 3 seconds per document, based on the 2.7 seconds I measured with qwen3.8-27b and no second check. With a reasoning model and the second check it was about 22 seconds. At my measured Task 1 token counts, 50,000 a month would cost about $150 on the small tier, because that model thinks a lot. 50,000 a month is about 1,700 a day, and 1,700 x 3 seconds is about 1.5 hours for one worker. Token-per-minute limits will matter before compute does.

**The one change I would make:** use the batch API, listed at 50% off. Nobody is waiting for a summary on screen, and the model and prompt stay the same, so accuracy should too. It needs the one-pass design, with code running the tool. At the small tier, a coder's time will cost far more than the tokens, so I would not trade accuracy for a cheaper model.

## 4. Failure-mode audit

My Task 1 flow: limit to one patient, retrieve, let the model call tools, check every claim, repair at most twice, then answer or refuse.

| What goes wrong | Why I expect it | In place now | What I would add |
|---|---|---|---|
| A real quote is used for a conclusion it does not prove | Code rules alone caught only 17 of 48 such claims in my tests | A second, different model reads each claim against its quote; a coder reviews every patient answer | Measure the second reader on coder-labelled charts |
| The search misses evidence, and "not found" is read as "not in the chart" | It happened: a question with the word "list" matched only the problem list, and the answer wrongly denied diabetes | Code questions now get every visit's assessment, and the second reader sees the question and the patient's whole chart, up to 900 words | Embeddings, and recall measured on labelled charts for each release |
| The model or a tool is slow or rate limited | It happened throughout my free-tier testing | Timeouts, retries with backoff, a request deadline, low confidence when a tool fails | A queue with a concurrency limit |

## 5. Evaluating suggested HCC codes

There is no single answer key, so I would measure against experts and measure the experts too.

1. **Build the reference.** Two certified coders label each chart separately as supported, unsupported or needs a provider query, and a third settles disagreements. How often the first two agree is a useful benchmark for the model.
2. **Measure correctness** as precision and recall for each HCC, so rare conditions are not hidden in an average. I would treat an unsupported suggestion as the worse error, because it creates overpayment and is what a RADV audit looks for.
3. **Split hallucination in two.** *Fabricated*: the quote or code does not exist. Code can check that on every output. *Unsupported*: the quote is real but does not justify the code. Coders have to judge that on a sample. An LLM judge could help choose the sample once its agreement with coders has been measured.
4. **Keep measuring in use.** Track what coders accept, edit and reject, audit a random sample so people do not simply start trusting the tool, and rerun the reference set on every prompt or model change.

## 6. Deployment call

**I would not put this on real data as it is.** Tomorrow, I would give RAAPID's team an internal demo that holds only synthetic documents.

- **Hosting:** one container on a private network, with the model key in a secrets manager.
- **Access:** company sign-on for a small named group, with a request limit per person.
- **Monitoring:** the service already logs status, repairs and latency without any question or answer text. I would chart those and alert on changes.
- **Rollback:** I would give the image, prompt, model and documents one shared version number, which I have not built yet, so that going back is one switch.

**Before real users or real charts:** a BAA and zero retention with the model provider, per-patient access control, encryption and audit logs, de-identification that also catches names, and a coder-labelled evaluation with an agreed pass mark. A certified coder must accept or reject every code, and nothing goes to a payer automatically.
