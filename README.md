# llm-hallucination-detection

[![CI](https://github.com/mqfarooqi1/llm-hallucination-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/mqfarooqi1/llm-hallucination-detection/actions/workflows/ci.yml)
![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)
![MIT licence](https://img.shields.io/badge/License-MIT-blue.svg)

**Website:** [mqfarooqi1.github.io/llm-hallucination-detection](https://mqfarooqi1.github.io/llm-hallucination-detection/)

A weekend poke at two practical questions about LLM outputs: *can you tell when a
model is making something up*, and *can you check whether an answer is actually
supported by the source it was given*. Neither is solved here — this is me
implementing the standard approaches end to end to get a feel for how they behave
and where they break.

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
| `evaluate.py` | reports AUC and saves a toy-set figure, with an opt-in WikiBio benchmark | no |
| `judge.py` | asks Claude whether an answer is supported by its context | yes |
| `data/samples.json` | small hand-written labelled dataset | — |
| `embeddings.py` | the sentence-embedding model the detectors use | no |

## The honest caveat, up front

`data/samples.json` is hand-written. Grounded questions have answers that agree;
hallucinated (mostly made-up / unanswerable) questions have answers that disagree
on specifics. Because I wrote the samples to be consistent or divergent, a good
score here mostly confirms the detectors **compute what I intended** and cleanly
separate consistent from divergent answer sets. It is **not** evidence they catch
real model hallucinations. The separate WikiBio benchmark below uses sampled
GPT-3 outputs and human labels.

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

### Real model outputs: SelfCheckGPT WikiBio

Download the authors' [v3 JSON](https://drive.google.com/file/d/1AyQ7u9nYlZgUZLm5JBDx6cFFWB__EsNv/view?usp=share_link)
and pass its local path to the evaluator. The default run uses the bundled toy data.

```bash
python evaluate.py --wikibio dataset_v3.json
```

Each of the 238 biographies has a main GPT-3 (`text-davinci-003`) generation
with human sentence annotations and 20 passages sampled from the same prompt
at temperature 1.0. The two detectors score the 20 alternatives. The target
is whether the main generation contains any sentence marked minor or major
inaccurate. The command reports passage-level ROC AUC without fitting a
classification threshold. This tests whether variation across samples predicts
errors in the main passage. The SelfCheckGPT paper reports precision-recall AUC
for sentence detection and correlation with mean annotation severity for passage
ranking.

Dataset by Potsawee Manakul, Adian Liusie, and Mark J. F. Gales. The
[dataset card](https://huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination)
lists the data under CC BY-SA 3.0. See the
[SelfCheckGPT paper](https://aclanthology.org/2023.emnlp-main.557/) for collection
and annotation details.

On the released v3 data, `1 - consistency` scored **0.825 ROC AUC** and
semantic entropy scored **0.793**, against **0.500** for a constant score.
The positive class accounts for 226 of 238 passages (95%), leaving only 12
fully accurate examples. A few of those biographies can have a large effect on
the ranking score. The evaluation covers one model and one type of task.

SHA-256 of the JSON used:
`9fea0263501d74b192b6f75dae5c25a67db7938e096df4aab18c65c42e83189c`.

## Reference-based faithfulness (LLM-as-judge)

When you have a source, the more direct question is whether the answer follows
from it. `judge.py` sends Claude a `(question, context, answer)` triple and gets
back a structured verdict — `supported` / `partially_supported` / `unsupported` —
plus the specific answer claims that aren't backed by the context. Structured
output keeps the verdict to a fixed set instead of free text.

Standard caveats for LLM-as-judge: the judge is a model and can be wrong; it tends
to favour longer, more confident answers; and you should calibrate it against
human ratings on a sample before trusting it for anything that matters.

It uses Claude Opus 5.5 with adaptive thinking, and leaves room for both: the
token limit is 16,000, because thinking counts against it, and an earlier limit
of 1,500 could be used up by reasoning before the verdict was written. If the
model declines or is cut off, `judge()` raises `JudgeError` rather than quietly
returning nothing. It needs Anthropic credentials - `ANTHROPIC_API_KEY`, or a
profile from `ant auth login`; without them the script prints what it would
check.

## Running it

Python 3.11 to 3.14. Python 3.15 is waiting on ONNX Runtime; see Future scope.

```bash
pip install -r requirements.txt

python evaluate.py        # offline: detectors + AUC + figures/scores.png

# optional, needs a key:
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY="..."
python judge.py
```

First run downloads the all-MiniLM-L6-v2 embedding model (about 90 MB, once);
after that the offline parts run without a network. It runs through
[fastembed](https://github.com/qdrant/fastembed) on ONNX Runtime, so there is no
PyTorch to install; the vectors are the same as sentence-transformers gives.

### Tests

```bash
pip install -r requirements-dev.txt
pytest                      # everything
pytest -m "not model"       # skip the ones that load the embedding model
```

The tests marked `model` re-run the numbers above - both AUCs, the 92%, the
closest calls - with the real model, and CI runs them on Linux, Windows and
macOS. The judge's tests drive the real Anthropic SDK against scripted
responses, so they check the request it sends and its handling of refusals and
truncated answers without a key or any cost.

## Future scope

- **Proper semantic entropy.** Cluster the samples by bidirectional NLI
  entailment with a small NLI model, instead of the 0.8 embedding-similarity
  threshold.
- **Catch contradicting numbers.** Answers like "about 1,200" and "around 2,800"
  embed as fairly similar, which is where the two score distributions overlap.
  Pulling out numbers, dates and names and comparing them directly would target
  that failure.
- **Add a log-probability signal** where a model exposes token probabilities, and
  see whether it adds anything over consistency.
- **Validate the judge.** Calibrate it against human faithfulness ratings, measure
  how often it agrees with itself across repeated runs, and check the
  unsupported claims it lists against claims a person marked.
- **Python 3.15.** Add it to CI once ONNX Runtime, which the embedding model runs
  on, publishes wheels for it. As of November 2026 it hasn't.

---

Muhammad Farooqi · https://github.com/mqfarooqi1
