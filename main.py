import argparse
import logging
import sys

from cov_pipeline import CoVPipeline


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Chain-of-Verification demo")
    parser.add_argument("prompt", nargs="*", help="Prompt text")
    parser.add_argument("--model", default="gpt-5", help="Model for generation")
    parser.add_argument(
        "--verifier-model",
        default=None,
        help="Model for verification (defaults to --model)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING)",
    )
    args = parser.parse_args()

    _configure_logging(args.log_level)

    if args.prompt:
        prompt = " ".join(args.prompt)
    else:
        prompt = sys.stdin.read().strip()

    if not prompt:
        print("Error: prompt is required", file=sys.stderr)
        return 2

    pipeline = CoVPipeline(model=args.model, verifier_model=args.verifier_model)
    result = pipeline.run(prompt)

    print(result.revised_response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
