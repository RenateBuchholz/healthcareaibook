import json
import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional for tests
    OpenAI = None


logger = logging.getLogger(__name__)


@dataclass
class ClaimVerification:
    claim: str
    verdict: str
    evidence: List[str]
    sources: List[str]


@dataclass
class CoVResult:
    prompt: str
    initial_response: str
    claims: List[str]
    verifications: List[ClaimVerification]
    revised_response: str


class CoVPipeline:
    def __init__(
        self,
        client=None,
        model: str = "gpt-5",
        verifier_model: Optional[str] = None,
    ) -> None:
        if client is None:
            if OpenAI is None:
                raise RuntimeError("OpenAI SDK not available")
            client = OpenAI()
        self.client = client
        self.model = model
        self.verifier_model = verifier_model or model

    def run(self, prompt: str) -> CoVResult:
        logger.info("Step 1: generate initial response")
        initial = self.generate_initial_response(prompt)

        logger.info("Step 2: extract atomic claims")
        claims = self.extract_claims(initial)

        logger.info("Step 3: verify claims")
        verifications = [self.verify_claim(c) for c in claims]

        logger.info("Step 4: revise final response")
        revised = self.revise_response(prompt, initial, verifications)

        return CoVResult(
            prompt=prompt,
            initial_response=initial,
            claims=claims,
            verifications=verifications,
            revised_response=revised,
        )

    def generate_initial_response(self, prompt: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=prompt,
        )
        return response.output_text.strip()

    def extract_claims(self, response_text: str) -> List[str]:
        instruction = (
            "Extract atomic, verifiable claims from the response. "
            "Return ONLY a JSON array of strings. "
            "If there are no claims, return []."
        )
        response = self.client.responses.create(
            model=self.model,
            input=f"{instruction}\n\nResponse:\n{response_text}",
        )
        raw = response.output_text.strip()
        claims = _parse_json_list(raw)
        if claims is not None:
            return [c for c in claims if isinstance(c, str) and c.strip()]
        return _fallback_claims(response_text)

    def verify_claim(self, claim: str) -> ClaimVerification:
        prompt = (
            "Verify the following claim using web search. "
            "Return ONLY a JSON object with keys: claim, verdict, evidence, sources. "
            "verdict must be one of supported, unsupported, uncertain. "
            "evidence must be a short list of bullet-like strings. "
            "sources must be a list of URLs.\n\n"
            f"Claim: {claim}"
        )
        response = self.client.responses.create(
            model=self.verifier_model,
            input=prompt,
            tools=[{"type": "web_search"}],
        )
        data = _parse_json_obj(response.output_text.strip()) or {}
        return ClaimVerification(
            claim=data.get("claim") or claim,
            verdict=(data.get("verdict") or "uncertain").lower(),
            evidence=[e for e in (data.get("evidence") or []) if isinstance(e, str)],
            sources=[s for s in (data.get("sources") or []) if isinstance(s, str)],
        )

    def revise_response(
        self,
        prompt: str,
        initial_response: str,
        verifications: Iterable[ClaimVerification],
    ) -> str:
        supported = [v.claim for v in verifications if v.verdict == "supported"]
        unsupported = [v.claim for v in verifications if v.verdict != "supported"]

        instruction = (
            "Revise the response to the original prompt. "
            "Use ONLY the supported claims listed. "
            "Do not introduce new factual claims. "
            "If important details are unsupported, say that you could not verify them."
        )
        response = self.client.responses.create(
            model=self.model,
            input=(
                f"{instruction}\n\n"
                f"Prompt:\n{prompt}\n\n"
                f"Initial response:\n{initial_response}\n\n"
                f"Supported claims (use these):\n{json.dumps(supported, ensure_ascii=True)}\n\n"
                f"Unsupported or uncertain claims (do not use as facts):\n"
                f"{json.dumps(unsupported, ensure_ascii=True)}"
            ),
        )
        return response.output_text.strip()


def _parse_json_list(raw: str) -> Optional[List[str]]:
    try:
        data = json.loads(raw)
    except Exception:
        return None
    if isinstance(data, list):
        return data
    return None


def _parse_json_obj(raw: str) -> Optional[dict]:
    try:
        data = json.loads(raw)
    except Exception:
        return None
    if isinstance(data, dict):
        return data
    return None


def _fallback_claims(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims = [s.strip() for s in sentences if s.strip()]
    return claims
