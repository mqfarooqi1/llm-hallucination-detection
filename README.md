# llm-hallucination-detection

A weekend poke at two practical questions about LLM outputs: *can you tell when a
model is making something up*, and *can you check whether an answer is actually
supported by the source it was given*. Neither is solved here — this is me
implementing the standard approaches end to end, on a tiny dataset, to get a feel
for how they behave and where they break.

Two angles, because they cover different situations:

- **Reference-free (consistency / semantic entropy).** You don't have a known
  answer. Sample the model a few times and see if it agrees with itself. Useful
  when there's nothing to check against; only catches hallucinations that show up
  as disagreement.
- **Reference-based (LLM-as-judge faithfulness).** You *do* have a source — e.g.
  retrieved passages in a RAG system — and want to know if the answer follows from
  it. More direct, but the judge is itself a model.

## Files

| File | What it does | Needs an API key? |
|---|---|---|
| `detectors.py` | consistency score + semantic entropy from repeated samples | no |
| `evaluate.py` | runs the detectors on the toy set, reports AUC, saves a figure | no |
| `judge.py` | asks Claude whether an answer is supported by its context | yes |
| `data/samples.json` | small hand-written labelled dataset | — |

## The honest caveat, up front

`data/samples.json` is hand-written. Grounded questions have answers that agree;
hallucinated (mostly made-up / unanswerable) questions have answers that disagree
on specifics. Because I wrote the samples to be consistent or divergent, a good
score here mostly confirms the detectors **compute what I intended** and cleanly
separate consistent from divergent answer sets. It is **not** evidence they catch
real model hallucinations. For that you'd run them on actual sampled outputs from
a model on something like TruthfulQA, with human labels. Think of this as the
scaffolding and a sanity check, not a result.

## Reference-free detection

The idea (this is the SelfCheckGPT / semantic-entropy line of work): ask the same
question several times; if the answers disagree on specifics, the model probably
doesn't know and is improvising. `detectors.py` turns that into two numbers, both
from sentence embeddings:

- **consistency score** — mean pairwise cosine similarity across the samples
  (high = they agree).
- **semantic entropy** — cluster the samples by meaning, then entropy over the
  cluster sizes (0 = one cluster, higher = spread across several answers).

On the toy set:

```
(1 - consistency)  AUC : 0.90
semantic entropy   AUC : 0.93
accuracy @ midpoint threshold : 92%
```

![scores](figures/scores.png)

The distributions overlap — a few made-up *numeric* answers ("about 1,200" vs
"around 2,800") embed as fairly similar even though they contradict each other,
which is exactly the failure mode you'd expect from an embedding-based check.

Two limitations worth being clear about:

- Proper semantic entropy clusters by **bidirectional NLI entailment**, not an
  embedding-similarity threshold. The threshold is a cheap stand-in and the cutoff
  (0.8) is arbitrary; swapping in a small NLI model would be the obvious upgrade.
- This only finds hallucinations that surface as **inconsistency**. A model that's
  confidently and *consistently* wrong passes straight through. That's the main
  blind spot of every sampling-based method.

## Reference-based faithfulness (LLM-as-judge)

When you have a source, the more direct question is whether the answer follows
from it. `judge.py` sends Claude a `(question, context, answer)` triple and gets
back a structured verdict — `supported` / `partially_supported` / `unsupported` —
plus the specific answer claims that aren't backed by the context. Structured
output keeps the verdict to a fixed set instead of free text.

Standard caveats for LLM-as-judge: the judge is a model and can be wrong; it tends
to favour longer, more confident answers; and you should calibrate it against
human ratings on a sample before trusting it for anything that matters. It needs
`ANTHROPIC_API_KEY`; without one the script just prints what it would check.

## Running it

```bash
pip install -r requirements.txt

python evaluate.py        # offline: detectors + AUC + figures/scores.png

# optional, needs a key:
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
python judge.py
```

First run downloads the ~90 MB embedding model; after that the offline parts run
without a network.

Requirements: Python 3.9+, numpy, scikit-learn, matplotlib, sentence-transformers,
and (for the judge) anthropic + pydantic.

## What I'd do next if this were more than a weekend

- Run the detectors on real sampled outputs (TruthfulQA / a RAG log) with human
  labels, and report AUC on *that* instead of the toy set.
- Swap the embedding-threshold clustering for a small NLI model (proper semantic
  entropy).
- Add a token-logprob / perplexity signal where logprobs are available, and see if
  it adds anything over consistency.
- Calibrate the LLM judge against human faithfulness ratings and measure agreement.

---

Muhammad Farooqi · https://github.com/mqfarooqi1
