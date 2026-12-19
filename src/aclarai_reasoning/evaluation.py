"""Claim evaluation protocol, independent of the host model and retry policy."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from .prompts import load_prompt_template

EvaluationKind = Literal["coverage", "entailment", "decontextualization"]


@dataclass(frozen=True)
class Evaluation:
    score: float | None
    status: str
    omitted_elements: list[dict[str, str]] | None = None


def _coverage(claim_id: str, response: str) -> Evaluation:
    try:
        data = json.loads(response)
        if not isinstance(data, dict):
            raise ValueError("Response is not a JSON object")
        raw = data.get("coverage_score")
        if type(raw) not in (int, float):
            raise ValueError("Missing or invalid coverage_score in response")
        score = float(raw)
        if not 0 <= score <= 1:
            return Evaluation(
                None,
                f"LLM returned an out-of-range coverage score for claim_id {claim_id}. "
                f"Score: {score}, Response: '{response}'",
            )
        omitted = data.get("omitted_elements", [])
        if not isinstance(omitted, list):
            raise ValueError("omitted_elements must be a list")
        return Evaluation(
            score,
            "success",
            [
                {
                    "text": str(item["text"]),
                    "significance": str(item.get("significance", "")),
                }
                for item in omitted
                if isinstance(item, dict) and "text" in item
            ],
        )
    except (ValueError, OverflowError) as exc:
        return Evaluation(
            None,
            f"LLM returned an invalid JSON response for claim_id {claim_id}. "
            f"Error: {exc}, Response: '{response}'",
        )


def _score(kind: EvaluationKind, claim_id: str, response: str) -> Evaluation:
    if kind == "coverage":
        return _coverage(claim_id, response)
    try:
        score = float(response)
    except ValueError:
        failure = (
            f"LLM returned an invalid score format for claim_id {claim_id}. "
            f"Expected a float, got: '{response}'"
        )
    else:
        if 0 <= score <= 1:
            return Evaluation(score, "success")
        failure = (
            f"LLM returned an out-of-range score for claim_id {claim_id}. "
            f"Score: {score}, Response: '{response}'"
        )
    if kind == "decontextualization":
        failure = (
            f"LLM returned an invalid score format or out-of-range value for claim_id {claim_id}. "
            f"Response: '{response}'"
        )
    return Evaluation(None, failure)


def evaluate_claim(
    kind: EvaluationKind,
    claim_id: str,
    claim_text: str,
    source_text: str,
    *,
    complete: Callable[[str, str | None], str],
    load_prompt: Callable[..., Any] = load_prompt_template,
    max_attempts: int = 1,
) -> Evaluation:
    """Render once, ask the supplied completion capability and validate once.

    The host owns transport retries. max_attempts describes that policy for
    legacy status messages. Invalid model output never schedules another call.
    """
    if kind not in ("coverage", "entailment", "decontextualization"):
        raise ValueError("Unknown evaluation kind")
    name = f"{kind}_evaluation"
    values = {"source_text": source_text, "claim_text": claim_text}
    try:
        if kind == "decontextualization":
            prompt = load_prompt(name, **values)
            system = None
        else:
            data = load_prompt(name, return_dict=True, **values)
            if not isinstance(data, dict) or "template" not in data:
                raise ValueError(
                    f"Prompt template for {name} is not a dictionary or is missing 'template' key."
                )
            prompt, system = data["template"], data.get("system_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing text in {name} template")
        if system is not None and not isinstance(system, str):
            raise ValueError(f"Invalid system prompt in {name} template")
    except (FileNotFoundError, ValueError) as exc:
        return Evaluation(None, f"Failed to load {kind} prompt template: {exc}")
    try:
        response = complete(prompt, system)
        if not isinstance(response, str):
            raise ValueError("LLM did not return a string response.")
    except Exception as exc:
        return Evaluation(
            None,
            f"Error during {kind} evaluation for claim_id {claim_id} "
            f"after {max_attempts} retries. Root cause: {exc!r}",
        )
    return _score(kind, claim_id, response.strip())
