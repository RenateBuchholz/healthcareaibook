import unittest
from types import SimpleNamespace

from cov_pipeline import CoVPipeline


class FakeResponses:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outputs:
            raise AssertionError("No more fake outputs")
        return SimpleNamespace(output_text=self.outputs.pop(0))


class FakeClient:
    def __init__(self, outputs):
        self.responses = FakeResponses(outputs)


class CoVPipelineTests(unittest.TestCase):
    def test_extract_claims_json(self):
        client = FakeClient([
            "[\"Claim A\", \"Claim B\"]",
        ])
        pipeline = CoVPipeline(client=client)
        claims = pipeline.extract_claims("Anything")
        self.assertEqual(claims, ["Claim A", "Claim B"])

    def test_extract_claims_fallback(self):
        client = FakeClient(["not json"])
        pipeline = CoVPipeline(client=client)
        claims = pipeline.extract_claims("A. B!")
        self.assertEqual(claims, ["A.", "B!"])

    def test_verify_claim_parsing(self):
        client = FakeClient([
            '{"claim": "X", "verdict": "supported", "evidence": ["e1"], "sources": ["https://example.com"]}'
        ])
        pipeline = CoVPipeline(client=client)
        v = pipeline.verify_claim("X")
        self.assertEqual(v.claim, "X")
        self.assertEqual(v.verdict, "supported")
        self.assertEqual(v.evidence, ["e1"])
        self.assertEqual(v.sources, ["https://example.com"])


if __name__ == "__main__":
    unittest.main()
