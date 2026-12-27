"""Unified LLM inference for Bedrock and OpenAI.

Provider-agnostic interface with:
- Label-token scoring from first-token log-probabilities (GLM-5, Kimi K2.5, Mistral Large 3)
- Self-reported 0-100 relevance score for models without log-probabilities (Claude Sonnet 4.6)
- Rate limiting, retry logic, and cost tracking

Scoring approach:
  Models with logprobs: P(INCLUDE) and P(EXCLUDE) from the first-token candidates,
  normalised: P(INCLUDE) / (P(INCLUDE) + P(EXCLUDE))
  Models without logprobs: the model reports a 0-100 relevance score, scaled to 0.0-1.0
"""

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import yaml
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

MODELS_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "models.yaml"


# --- Scoring ------------------------------------------------------------------
# Label-token score: aggregates leading-space / sub-word / case variants of the
# label tokens and sums their probability mass over the top-20 first-token
# candidates (see _extract_relevance_tokenizer_aware).
SCORING_MODE = "tokenizer_aware"
TOP_LOGPROBS = int(os.environ.get("TOP_LOGPROBS", "20"))
# Bedrock service tier for native invoke_model calls ("default" = Standard; "flex" =
# discounted lower-priority tier). Recorded cost always uses the Standard list price.
SERVICE_TIER = os.environ.get("SERVICE_TIER", "default")

# Sub-word / leading-space markers to strip when canonicalising a candidate token
_SUBWORD_MARKERS = "▁ĠĊĉ \t\n\r"  # ▁ (SentencePiece), Ġ Ċ ĉ (GPT-2 byte-BPE), whitespace


def _canon_label(token: str) -> str | None:
    """Map a raw candidate token to 'INC'/'EXC'/None, ignoring case, leading
    whitespace, and sub-word markers."""
    t = token.strip(_SUBWORD_MARKERS).lower()
    if not t:
        return None
    if t in {"include", "includ", "inclu", "incl", "inc", "in"} or t.startswith("incl"):
        return "INC"
    if t in {"exclude", "exclud", "exclu", "excl", "exc", "ex"} or t.startswith("excl"):
        return "EXC"
    return None

# AWS credential/auth errors that should stop execution immediately
CREDENTIAL_ERROR_PATTERNS = [
    "InvalidSignatureException",
    "ExpiredTokenException",
    "Signature expired",
    "credentials",
    "UnrecognizedClientException",
    "Security token",
]


class EmptyResponseError(Exception):
    """Provider returned a well-formed response with no content blocks.

    Raised (rather than silently converted to a null-score result) so the caller can
    tell WHY a record has no score. Two distinct causes, distinguished by stop_reason:

    * stop_reason == "content_filtered": Bedrock's input filter refused the request
      before generation. DETERMINISTIC — the same abstract is refused on every attempt
      and at every temperature, under both zero-shot and CoT prompts. Retrying is
      pointless, so these are not retried (see is_deterministic).
    * anything else (throttling, a malformed provider reply): transient, worth a retry.
    """

    def __init__(self, message: str, stop_reason: str | None = None):
        super().__init__(message)
        self.stop_reason = stop_reason

    @property
    def is_deterministic(self) -> bool:
        """True when a retry cannot change the outcome."""
        return self.stop_reason == "content_filtered"


def _worth_retrying(exc: BaseException) -> bool:
    """Retry predicate: only retry an empty response that a retry could actually fix."""
    return isinstance(exc, EmptyResponseError) and not exc.is_deterministic


class CredentialError(Exception):
    """Raised when AWS credentials are expired or invalid. Stop execution immediately."""
    pass


@dataclass
class InferenceResult:
    """Result of a single LLM inference call."""

    raw_response: str
    decision: int | None  # 1=INCLUDE, 0=EXCLUDE, None=unparseable
    relevance_score: float | None  # 0.0-1.0 continuous score for thresholding
    score_method: str | None  # label-token method (e.g. "normalized_ta") or "self_reported"
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cost_usd: float
    model_id: str
    logprobs_raw: dict | None = None  # Raw logprob data for debugging
    error: str | None = None
    # Provider stop reason (Converse API). "content_filtered" marks a refusal that no
    # retry can fix, which must be reported separately from parse failures.
    stop_reason: str | None = None


@dataclass
class CostTracker:
    """Accumulates cost and usage across multiple inference calls."""

    total_cost_usd: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_calls: int = 0
    total_latency_ms: float = 0.0
    errors: int = 0

    def record(self, result: InferenceResult):
        self.total_cost_usd += result.cost_usd
        self.total_tokens_in += result.tokens_in
        self.total_tokens_out += result.tokens_out
        self.total_calls += 1
        self.total_latency_ms += result.latency_ms
        if result.error:
            self.errors += 1

    def record_from_dict(self, d: dict):
        """Record from a raw_response dict (used in concurrent execution)."""
        self.total_cost_usd += d.get("cost_usd", 0)
        self.total_tokens_in += d.get("tokens_in", 0)
        self.total_tokens_out += d.get("tokens_out", 0)
        self.total_calls += 1
        self.total_latency_ms += d.get("latency_ms", 0)
        if d.get("error"):
            self.errors += 1

    def summary(self) -> dict:
        return {
            "total_cost_usd": round(self.total_cost_usd, 4),
            "total_tokens_in": self.total_tokens_in,
            "total_tokens_out": self.total_tokens_out,
            "total_calls": self.total_calls,
            "avg_latency_ms": (
                round(self.total_latency_ms / self.total_calls, 1)
                if self.total_calls > 0
                else 0
            ),
            "errors": self.errors,
        }


def load_model_config(model_key: str) -> dict:
    """Load model configuration from models.yaml."""
    with open(MODELS_CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    if model_key not in config["models"]:
        raise ValueError(
            f"Unknown model: {model_key}. "
            f"Available: {list(config['models'].keys())}"
        )
    return config["models"][model_key]


def _compute_cost(tokens_in: int, tokens_out: int, model_config: dict) -> float:
    """Compute cost in USD for a single call."""
    price_in = model_config.get("price_per_m_input", 0) / 1_000_000
    price_out = model_config.get("price_per_m_output", 0) / 1_000_000
    return tokens_in * price_in + tokens_out * price_out


def _extract_relevance_tokenizer_aware(
    logprobs_content: list[dict],
) -> tuple[float | None, dict]:
    """Label-token relevance score from the first output token's top-k candidates.

    Each candidate token is canonicalised with ``_canon_label`` so leading-space /
    sub-word / case variants of INCLUDE and EXCLUDE all count, and the probability
    mass of all matching variants is summed. Both labels present: two-label
    normalisation; one label present: one-vs-rest score; neither: None.
    """
    if not logprobs_content:
        return None, {"reason": "empty logprobs"}

    first_token = logprobs_content[0]
    top_logprobs = first_token.get("top_logprobs", [])

    if not top_logprobs:
        token = first_token.get("token", "")
        logprob = first_token.get("logprob", 0)
        lab = _canon_label(token)
        if lab == "INC":
            return math.exp(logprob), {"method": "single_token_ta", "token": token}
        if lab == "EXC":
            return 1.0 - math.exp(logprob), {"method": "single_token_ta", "token": token}
        return None, {"reason": f"unrecognized token: {token}"}

    p_include = 0.0
    p_exclude = 0.0
    n_inc = 0
    n_exc = 0
    debug_tokens = []
    for entry in top_logprobs:
        token = entry.get("token", "")
        logprob = entry.get("logprob", -100)
        prob = math.exp(logprob)
        lab = _canon_label(token)
        debug_tokens.append({"token": token, "logprob": logprob, "prob": prob, "label": lab})
        if lab == "INC":
            p_include += prob
            n_inc += 1
        elif lab == "EXC":
            p_exclude += prob
            n_exc += 1

    debug = {
        "tokens": debug_tokens,
        "p_include_raw": p_include,
        "p_exclude_raw": p_exclude,
        "n_include_variants": n_inc,
        "n_exclude_variants": n_exc,
        "top_k": len(top_logprobs),
    }

    if n_inc > 0 and n_exc > 0:
        total = p_include + p_exclude
        if total > 0:
            score = p_include / total
            debug["method"] = "normalized_ta"
            debug["score"] = score
            return score, debug
    if n_inc > 0:
        debug["method"] = "include_only_ta"
        return min(p_include, 1.0), debug
    if n_exc > 0:
        debug["method"] = "exclude_only_ta"
        return max(1.0 - p_exclude, 0.0), debug

    return None, {"reason": "no INCLUDE/EXCLUDE tokens in top_logprobs", **debug}


def _score_logprobs(logprobs_content: list[dict]) -> tuple[float | None, dict]:
    """Label-token relevance score (see ``_extract_relevance_tokenizer_aware``)."""
    return _extract_relevance_tokenizer_aware(logprobs_content)


def _parse_relevance_score(response_text: str) -> float | None:
    """Parse a 0-100 relevance score from model response (fallback for no-logprob models)."""
    import re

    # Look for patterns like "Score: 75", "SCORE: 42", "Relevance: 85"
    patterns = [
        r"(?:SCORE|Score|score|RELEVANCE|Relevance|relevance)\s*[:\-=]\s*(\d+)",
        r"^(\d+)$",  # Just a number
        r"(\d+)\s*/\s*100",  # "75/100"
        r"(\d+)\s*(?:out of|of)\s*100",  # "75 out of 100"
    ]
    for pattern in patterns:
        match = re.search(pattern, response_text.strip())
        if match:
            score = int(match.group(1))
            if 0 <= score <= 100:
                return score / 100.0
    return None


class BedrockProvider:
    """Amazon Bedrock inference using native invoke_model API for logprobs support."""

    def __init__(self, region: str = "us-east-1"):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region)

    def invoke(
        self,
        model_id: str,
        system_msg: str,
        user_msg: str,
        model_config: dict,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> InferenceResult:
        """Invoke with retries; an exhausted empty-response retry is recorded, not raised.

        _invoke_with_retry raises EmptyResponseError so @retry can re-attempt. If every
        attempt comes back empty we fall back to a null-score record so one bad record
        cannot abort an entire dataset — but we log it loudly, because it silently
        becomes a neutral 0.5 in the metrics.
        """
        try:
            return self._invoke_with_retry(
                model_id, system_msg, user_msg, model_config, max_tokens, temperature,
            )
        except EmptyResponseError as e:
            if e.is_deterministic:
                # A provider refusal, not a failure of ours; logged at INFO.
                logger.info(f"CONTENT FILTERED by {model_id} (not retried): {e}")
            else:
                logger.error(f"EMPTY RESPONSE after retries for {model_id}: {e}")
            return InferenceResult(
                raw_response="",
                decision=None,
                relevance_score=None,
                score_method=None,
                tokens_in=0,
                tokens_out=0,
                latency_ms=0.0,
                cost_usd=0.0,
                model_id=model_id,
                error=f"empty response ({e})",
                stop_reason=e.stop_reason,
            )

    @retry(
        retry=retry_if_exception(_worth_retrying),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def _invoke_with_retry(
        self,
        model_id: str,
        system_msg: str,
        user_msg: str,
        model_config: dict,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> InferenceResult:
        supports_logprobs = model_config.get("supports_logprobs", False)
        start = time.perf_counter()

        try:
            if supports_logprobs:
                return self._invoke_native(
                    model_id, system_msg, user_msg, model_config,
                    max_tokens, temperature, start,
                )
            else:
                return self._invoke_converse(
                    model_id, system_msg, user_msg, model_config,
                    max_tokens, temperature, start,
                )
        except EmptyResponseError:
            # Let @retry see this: it is transient and a retry usually succeeds.
            raise

        except Exception as e:
            error_str = str(e)
            # Check if this is a credential error — stop immediately
            if any(pattern.lower() in error_str.lower() for pattern in CREDENTIAL_ERROR_PATTERNS):
                logger.error(
                    f"CREDENTIAL ERROR for {model_id}: {error_str}\n"
                    f"Stopping execution. Please refresh AWS credentials and restart."
                )
                raise CredentialError(error_str) from e

            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(f"Bedrock error for {model_id}: {e}")
            return InferenceResult(
                raw_response="",
                decision=None,
                relevance_score=None,
                score_method=None,
                tokens_in=0,
                tokens_out=0,
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                model_id=model_id,
                error=str(e),
            )

    def _invoke_native(
        self, model_id, system_msg, user_msg, model_config,
        max_tokens, temperature, start,
    ) -> InferenceResult:
        """Invoke via native invoke_model API with logprobs."""
        body = {
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
        }

        response = self.client.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
            serviceTier=SERVICE_TIER,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = json.loads(response["body"].read())

        # Extract text and usage from OpenAI-compatible response format
        choices = result.get("choices", [{}])
        choice = choices[0] if choices else {}
        output_text = choice.get("message", {}).get("content", "") or ""
        usage = result.get("usage", {})
        tokens_in = usage.get("prompt_tokens", 0)
        tokens_out = usage.get("completion_tokens", 0)
        cost = _compute_cost(tokens_in, tokens_out, model_config)

        # Extract logprobs
        logprobs_data = choice.get("logprobs", {})
        logprobs_content = logprobs_data.get("content", []) if logprobs_data else []

        from .prompts import parse_decision
        decision = parse_decision(output_text)

        # Extract relevance score from logprobs
        relevance_score, logprobs_debug = _score_logprobs(logprobs_content)
        if SERVICE_TIER != "default" and isinstance(logprobs_debug, dict):
            # Record the tier Bedrock actually served (response header), per record.
            headers = response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
            logprobs_debug["service_tier"] = headers.get("x-amzn-bedrock-service-tier")

        return InferenceResult(
            raw_response=output_text,
            decision=decision,
            relevance_score=relevance_score,
            score_method="logprobs" if relevance_score is not None else None,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=elapsed_ms,
            cost_usd=cost,
            model_id=model_id,
            logprobs_raw=logprobs_debug,
        )

    def _invoke_converse(
        self, model_id, system_msg, user_msg, model_config,
        max_tokens, temperature, start,
    ) -> InferenceResult:
        """Invoke via Converse API (no logprobs — for Claude)."""
        response = self.client.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": user_msg}]}],
            system=[{"text": system_msg}],
            inferenceConfig={
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        # Bedrock occasionally returns a well-formed response whose content list is
        # empty (no text, zero usage). Raise so the @retry wrapper can re-attempt.
        stop_reason = response.get("stopReason")
        content = response.get("output", {}).get("message", {}).get("content", [])
        if not content:
            raise EmptyResponseError(
                f"{model_id} returned no content blocks (stopReason={stop_reason!r})",
                stop_reason=stop_reason,
            )

        # Handle different response formats (some models return reasoningContent)
        content_block = content[0]
        if "text" in content_block:
            output_text = content_block["text"]
        elif "reasoningContent" in content_block:
            reasoning = content_block["reasoningContent"]
            output_text = reasoning.get("reasoningText", {}).get("text", "")
            content_blocks = content
            for block in content_blocks[1:]:
                if "text" in block:
                    output_text = block["text"]
                    break
        else:
            output_text = str(content_block)

        usage = response.get("usage", {})
        tokens_in = usage.get("inputTokens", 0)
        tokens_out = usage.get("outputTokens", 0)
        cost = _compute_cost(tokens_in, tokens_out, model_config)

        from .prompts import parse_decision
        decision = parse_decision(output_text)

        # For no-logprob models, try to parse a self-reported relevance score
        relevance_score = _parse_relevance_score(output_text)
        score_method = "self_reported" if relevance_score is not None else None

        return InferenceResult(
            raw_response=output_text,
            decision=decision,
            relevance_score=relevance_score,
            score_method=score_method,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=elapsed_ms,
            cost_usd=cost,
            model_id=model_id,
            # Non-empty but filtered mid-generation: the reasoning is cut off before the
            # SCORE line, so the record is unscorable for a provider-side reason.
            stop_reason=stop_reason,
        )


class OpenAIProvider:
    """OpenAI API inference with logprobs support."""

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    def invoke(
        self,
        model_id: str,
        system_msg: str,
        user_msg: str,
        model_config: dict,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> InferenceResult:
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                logprobs=True,
                top_logprobs=TOP_LOGPROBS,
            )

            elapsed_ms = (time.perf_counter() - start) * 1000

            output_text = response.choices[0].message.content or ""
            tokens_in = response.usage.prompt_tokens if response.usage else 0
            tokens_out = response.usage.completion_tokens if response.usage else 0
            cost = _compute_cost(tokens_in, tokens_out, model_config)

            from .prompts import parse_decision
            decision = parse_decision(output_text)

            # Extract logprobs from OpenAI response
            relevance_score = None
            logprobs_debug = None
            lp = response.choices[0].logprobs
            if lp and lp.content:
                # Convert OpenAI logprobs format to our standard format
                logprobs_content = []
                for token_lp in lp.content:
                    entry = {
                        "token": token_lp.token,
                        "logprob": token_lp.logprob,
                        "top_logprobs": [
                            {"token": t.token, "logprob": t.logprob}
                            for t in (token_lp.top_logprobs or [])
                        ],
                    }
                    logprobs_content.append(entry)
                relevance_score, logprobs_debug = _score_logprobs(logprobs_content)

            return InferenceResult(
                raw_response=output_text,
                decision=decision,
                relevance_score=relevance_score,
                score_method="logprobs" if relevance_score is not None else None,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=elapsed_ms,
                cost_usd=cost,
                model_id=model_id,
                logprobs_raw=logprobs_debug,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(f"OpenAI error for {model_id}: {e}")
            return InferenceResult(
                raw_response="",
                decision=None,
                relevance_score=None,
                score_method=None,
                tokens_in=0,
                tokens_out=0,
                latency_ms=elapsed_ms,
                cost_usd=0.0,
                model_id=model_id,
                error=str(e),
            )


def get_provider(model_config: dict) -> BedrockProvider | OpenAIProvider:
    """Get the appropriate provider for a model."""
    provider = model_config["provider"]
    if provider == "bedrock":
        region = model_config.get("region", "us-east-1")
        return BedrockProvider(region=region)
    elif provider == "openai":
        return OpenAIProvider()
    else:
        raise ValueError(f"Unknown provider: {provider}")


def predict(
    model_key: str,
    system_msg: str,
    user_msg: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> InferenceResult:
    """Run a single prediction using the specified model.

    This is the main entry point for inference. It loads the model config,
    selects the appropriate provider, and runs inference.
    """
    model_config = load_model_config(model_key)
    provider = get_provider(model_config)
    model_id = model_config["model_id"]

    return provider.invoke(
        model_id=model_id,
        system_msg=system_msg,
        user_msg=user_msg,
        model_config=model_config,
        max_tokens=max_tokens,
        temperature=temperature,
    )
