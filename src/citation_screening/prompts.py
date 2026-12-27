"""Prompt construction for LLM-based citation screening.

Supports four prompting strategies:
- Zero-shot (ZS): criteria only
- Few-shot (FS-k): criteria + k labeled examples
- Chain-of-thought (CoT): criteria + step-by-step reasoning instruction
- CoT + Few-shot (CoT-FS): combined
"""

from pathlib import Path

import yaml


CRITERIA_DIR = Path(__file__).parent.parent.parent / "criteria"


def load_criteria(dataset_name: str) -> dict:
    """Load inclusion/exclusion criteria for a dataset from YAML file."""
    # Normalize dataset name to filename format
    filename = dataset_name.lower().replace("/", "_").replace(" ", "_")

    # Try multiple naming conventions
    candidates = [
        CRITERIA_DIR / f"{filename}.yaml",
        CRITERIA_DIR / f"cohen_{filename}.yaml",
        CRITERIA_DIR / f"howard_{filename}.yaml",
    ]

    for path in candidates:
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f)

    raise FileNotFoundError(
        f"No criteria file found for dataset '{dataset_name}'. "
        f"Tried: {[str(p) for p in candidates]}"
    )


def _format_criteria(criteria: dict) -> str:
    """Format criteria dict into prompt text."""
    parts = []

    if "topic" in criteria:
        parts.append(f"Review topic: {criteria['topic']}")

    if "inclusion" in criteria:
        parts.append("\nInclusion criteria (paper should be INCLUDED if it):")
        for item in criteria["inclusion"]:
            parts.append(f"  - {item}")

    if "exclusion" in criteria:
        parts.append("\nExclusion criteria (paper should be EXCLUDED if it):")
        for item in criteria["exclusion"]:
            parts.append(f"  - {item}")

    return "\n".join(parts)


def _format_examples(examples: list[dict]) -> str:
    """Format few-shot examples into prompt text."""
    parts = []
    for i, ex in enumerate(examples, 1):
        label = "INCLUDE" if ex["label"] == 1 else "EXCLUDE"
        parts.append(f"Example {i}:")
        parts.append(f"Text: {ex['text']}")
        parts.append(f"Decision: {label}")
        parts.append("")
    return "\n".join(parts)


# --- Prompts for models WITH logprobs (binary decision, score from logprobs) ---

SYSTEM_PROMPT = (
    "You are an expert systematic review screener. Your task is to determine "
    "whether a scientific publication should be INCLUDED or EXCLUDED from a "
    "systematic literature review based on its {feature}.\n\n"
    "You must respond with exactly one word: INCLUDE or EXCLUDE.\n"
    "Do not provide any explanation unless specifically asked."
)

SYSTEM_PROMPT_COT = (
    "You are an expert systematic review screener. Your task is to determine "
    "whether a scientific publication should be INCLUDED or EXCLUDED from a "
    "systematic literature review based on its {feature}.\n\n"
    "Think step by step:\n"
    "1. Identify the main topic and findings of the publication\n"
    "2. Compare against the inclusion and exclusion criteria\n"
    "3. Make your decision\n\n"
    "After your reasoning, state your final decision on a new line as exactly: "
    "DECISION: INCLUDE or DECISION: EXCLUDE"
)

# --- Prompts for models WITHOUT logprobs (self-reported score as fallback) ---

SYSTEM_PROMPT_SCORE = (
    "You are an expert systematic review screener. Your task is to assess "
    "whether a scientific publication should be INCLUDED or EXCLUDED from a "
    "systematic literature review based on its {feature}.\n\n"
    "You must respond in exactly this format (two lines, nothing else):\n"
    "DECISION: INCLUDE or EXCLUDE\n"
    "SCORE: <integer from 0 to 100>\n\n"
    "The SCORE indicates your confidence that the paper should be included, "
    "where 0 = certainly exclude and 100 = certainly include."
)

SYSTEM_PROMPT_COT_SCORE = (
    "You are an expert systematic review screener. Your task is to assess "
    "whether a scientific publication should be INCLUDED or EXCLUDED from a "
    "systematic literature review based on its {feature}.\n\n"
    "Think step by step:\n"
    "1. Identify the main topic and findings of the publication\n"
    "2. Compare against the inclusion and exclusion criteria\n"
    "3. Make your decision and assess your confidence\n\n"
    "After your reasoning, state your final assessment in exactly this format:\n"
    "DECISION: INCLUDE or EXCLUDE\n"
    "SCORE: <integer from 0 to 100>\n\n"
    "The SCORE indicates your confidence that the paper should be included, "
    "where 0 = certainly exclude and 100 = certainly include."
)


def build_prompt(
    text: str,
    dataset_name: str,
    feature: str,
    strategy: str,
    examples: list[dict] | None = None,
    needs_score: bool = False,
) -> dict:
    """Build a complete prompt for LLM inference.

    Args:
        text: The title or abstract to classify.
        dataset_name: Name of the benchmark dataset (for loading criteria).
        feature: Input feature type ("title" or "abstract").
        strategy: Prompting strategy ("zero_shot", "few_shot", "cot", "cot_few_shot").
        examples: Few-shot examples (required for few_shot and cot_few_shot strategies).
        needs_score: If True, use score-requesting prompts (for models without logprobs).

    Returns:
        Dict with 'system' and 'user' message content.
    """
    criteria = load_criteria(dataset_name)
    criteria_text = _format_criteria(criteria)

    is_cot = strategy in ("cot", "cot_few_shot")
    has_examples = strategy in ("few_shot", "cot_few_shot")

    # System message — choose score variant for models without logprobs
    if needs_score:
        system_template = SYSTEM_PROMPT_COT_SCORE if is_cot else SYSTEM_PROMPT_SCORE
    else:
        system_template = SYSTEM_PROMPT_COT if is_cot else SYSTEM_PROMPT
    system_msg = system_template.format(feature=feature)

    # User message
    user_parts = [criteria_text, ""]

    if has_examples:
        if not examples:
            raise ValueError(f"Strategy '{strategy}' requires examples")
        user_parts.append("Here are some examples of screening decisions:\n")
        user_parts.append(_format_examples(examples))

    user_parts.append(f"Now screen the following publication based on its {feature}:\n")
    user_parts.append(f"Text: {text}")

    if is_cot:
        user_parts.append(
            "\nProvide your step-by-step reasoning, then state your final decision."
        )
    else:
        user_parts.append("\nDecision:")

    user_msg = "\n".join(user_parts)

    return {
        "system": system_msg,
        "user": user_msg,
    }


def parse_decision(response_text: str) -> int | None:
    """Parse the LLM response to extract INCLUDE (1) or EXCLUDE (0).

    Handles various response formats:
    - Plain "INCLUDE" or "EXCLUDE"
    - "DECISION: INCLUDE" (CoT format)
    - Responses with reasoning followed by decision

    Returns 1 for INCLUDE, 0 for EXCLUDE, None if unparseable.
    """
    text = response_text.strip().upper()

    # Check for CoT-style "DECISION: ..." pattern
    if "DECISION:" in text:
        after_decision = text.split("DECISION:")[-1].strip()
        if "INCLUDE" in after_decision.split("\n")[0]:
            return 1
        if "EXCLUDE" in after_decision.split("\n")[0]:
            return 0

    # Check last line (common pattern: reasoning then decision on last line)
    last_line = text.strip().split("\n")[-1].strip()
    if last_line in ("INCLUDE", "EXCLUDE"):
        return 1 if last_line == "INCLUDE" else 0

    # Check if the entire response is just the decision
    if text in ("INCLUDE", "EXCLUDE"):
        return 1 if text == "INCLUDE" else 0

    # Fallback: look for the words anywhere, prefer the last occurrence
    include_pos = text.rfind("INCLUDE")
    exclude_pos = text.rfind("EXCLUDE")

    if include_pos == -1 and exclude_pos == -1:
        return None

    if include_pos > exclude_pos:
        return 1
    return 0
