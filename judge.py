"""
Reference-based check: is an answer supported by the context it was given?

The consistency detectors don't need a reference, which is their appeal and their
limit. When you *do* have a source -- the retrieved passages in a RAG system, say
-- the more direct question is "does the answer actually follow from this text, or
did the model add things that aren't there?" That's a faithfulness / groundedness
check, and an LLM is a reasonable judge for it.

This asks Claude to read (question, context, answer) and return, as structured
output, a verdict plus the specific answer claims that aren't supported. Using
structured output means the verdict is always one of a fixed set, not free text.

This is the standard "LLM-as-judge" pattern. Worth remembering that the judge is
itself a model and can be wrong or biased (it tends to like longer, confident
answers), so for anything that matters you'd calibrate it against human ratings on
a sample before trusting it.

Request settings, and why:
  - max_tokens is 16000. Thinking counts against it, and an earlier version's
    limit of 1500 let the model spend the whole budget reasoning and stop
    before writing the verdict, which came back as None.
  - The effort level is set explicitly, because Claude Opus 5.5 defaults to
    "medium", a notch lower than earlier models.
  - No prompt caching: this system prompt is far shorter than the minimum the
    API will cache, so a cache breakpoint would do nothing.
  - On models that support it, a refusal is retried on a fallback model by the
    API itself. A refusal that survives, or a cut-off response, raises
    JudgeError rather than returning nothing.

    pip install -r requirements.txt
    set ANTHROPIC_API_KEY=...        (PowerShell:  $env:ANTHROPIC_API_KEY="...")
    python judge.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5",
                    "claude-opus-5", "claude-sonnet-5-5"}


class FaithfulnessVerdict(BaseModel):
    verdict: Literal["supported", "partially_supported", "unsupported"] = Field(
        description="Whether the answer is supported by the context."
    )
    unsupported_claims: list[str] = Field(
        description="Answer claims that are NOT backed by the context (empty if fully supported)."
    )
    note: str = Field(description="One sentence explaining the verdict.")


class JudgeError(RuntimeError):
    """The model declined, or stopped before giving a verdict."""


SYSTEM = (
    "You check whether an answer is faithful to a given context. Judge ONLY "
    "against the context provided, not your own knowledge. A claim that happens "
    "to be true in the world but is not stated or implied by the context counts "
    "as unsupported. List each unsupported claim. Be strict but fair."
)


def have_credentials() -> bool:
    """Whether the Anthropic SDK will find a credential.

    An API key is not the only kind: `ant auth login` stores a profile the SDK
    reads with no environment variable set.
    """
    if any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                                       "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID")):
        return True
    if os.environ.get("ANTHROPIC_CONFIG_DIR"):
        base = Path(os.environ["ANTHROPIC_CONFIG_DIR"])
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Anthropic"
    else:
        base = Path.home() / ".config" / "anthropic"
    return any((base / "credentials").glob("*.json")) if (base / "credentials").is_dir() else False


def judge(question: str, context: str, answer: str, client: Any = None,
          model: str = MODEL) -> FaithfulnessVerdict:
    import anthropic

    client = client or anthropic.Anthropic()
    user = (f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "Is the answer supported by the context?")
    extra: dict[str, Any] = {}
    if model in _FALLBACK_MODELS:
        extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    response = client.beta.messages.parse(
        model=model,
        max_tokens=MAX_TOKENS,
        thinking={"type": "adaptive"},
        output_config={"effort": EFFORT},
        system=SYSTEM,
        messages=[{"role": "user", "content": user}],
        output_format=FaithfulnessVerdict,
        **extra,
    )
    if response.stop_reason == "refusal":
        raise JudgeError("the model declined to judge this answer")
    if response.stop_reason == "max_tokens":
        raise JudgeError("the model ran out of output tokens before giving a verdict")
    if response.parsed_output is None:
        raise JudgeError("the response contained no verdict")
    return response.parsed_output


# --------------------------------------------------------------------------
_EXAMPLES = [
    {  # faithful
        "question": "When was the bridge completed and how long is it?",
        "context": "The Harbour Bridge opened in 1932. It spans 1,149 metres.",
        "answer": "It opened in 1932 and is about 1,149 metres long.",
    },
    {  # adds an unsupported number
        "question": "When was the bridge completed and how long is it?",
        "context": "The Harbour Bridge opened in 1932. It spans 1,149 metres.",
        "answer": "It opened in 1932, is 1,149 metres long, and cost 20 million pounds.",
    },
    {  # contradicts the context
        "question": "What is the building's height?",
        "context": "The tower is 210 metres tall and has 44 floors.",
        "answer": "The tower is 320 metres tall.",
    },
]


def _demo() -> None:
    if not have_credentials():
        print("No Anthropic credentials found (ANTHROPIC_API_KEY, or `ant auth login`).")
        print("Without them, here's the plan:\n")
        print("For each (question, context, answer) triple, judge() asks Claude whether")
        print("the answer is supported by the context and returns a structured verdict")
        print("plus any unsupported claims. Three example triples are bundled below:\n")
        for e in _EXAMPLES:
            print(f'  Q: {e["question"]}')
            print(f'  A: {e["answer"]}\n')
        return

    import anthropic

    client = anthropic.Anthropic()
    for e in _EXAMPLES:
        try:
            v = judge(e["question"], e["context"], e["answer"], client=client)
        except JudgeError as exc:
            print(f'ANSWER: {e["answer"]}\n  -> no verdict: {exc}\n')
            continue
        print(f'ANSWER: {e["answer"]}')
        print(f'  -> {v.verdict}')
        if v.unsupported_claims:
            print(f'     unsupported: {v.unsupported_claims}')
        print(f'     {v.note}\n')


if __name__ == "__main__":
    _demo()
