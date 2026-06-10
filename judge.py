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

    pip install anthropic pydantic
    set ANTHROPIC_API_KEY=...        (PowerShell:  $env:ANTHROPIC_API_KEY="...")
    python judge.py
"""

from __future__ import annotations

from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

MODEL = "claude-opus-4-8"


class FaithfulnessVerdict(BaseModel):
    verdict: Literal["supported", "partially_supported", "unsupported"] = Field(
        description="Whether the answer is supported by the context."
    )
    unsupported_claims: list[str] = Field(
        description="Answer claims that are NOT backed by the context (empty if fully supported)."
    )
    note: str = Field(description="One sentence explaining the verdict.")


SYSTEM = (
    "You check whether an answer is faithful to a given context. Judge ONLY "
    "against the context provided, not your own knowledge. A claim that happens "
    "to be true in the world but is not stated or implied by the context counts "
    "as unsupported. List each unsupported claim. Be strict but fair."
)


def judge(question: str, context: str, answer: str,
          client: Optional[anthropic.Anthropic] = None) -> FaithfulnessVerdict:
    client = client or anthropic.Anthropic()
    user = (f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "Is the answer supported by the context?")
    response = client.messages.parse(
        model=MODEL,
        max_tokens=1500,
        thinking={"type": "adaptive"},
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_format=FaithfulnessVerdict,
    )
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
    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY to run the live demo. Without it, here's the plan:\n")
        print("For each (question, context, answer) triple, judge() asks Claude whether")
        print("the answer is supported by the context and returns a structured verdict")
        print("plus any unsupported claims. Three example triples are bundled below:\n")
        for e in _EXAMPLES:
            print(f'  Q: {e["question"]}')
            print(f'  A: {e["answer"]}\n')
        return

    client = anthropic.Anthropic()
    for e in _EXAMPLES:
        v = judge(e["question"], e["context"], e["answer"], client=client)
        print(f'ANSWER: {e["answer"]}')
        print(f'  -> {v.verdict}')
        if v.unsupported_claims:
            print(f'     unsupported: {v.unsupported_claims}')
        print(f'     {v.note}\n')


if __name__ == "__main__":
    _demo()
