import argparse
import sys
from typing import Any, Mapping, Optional, Sequence

from models.base import CHEAP_MODEL, MODEL_NAMES, ModelError
from models.config import MODE_MOCK, load_config
from models.anthropic_provider import AnthropicProvider

DEFAULT_PROMPT = "What is the capital of France?"


def main(argv: Optional[Sequence[str]] = None, env: Optional[Mapping[str, str]] = None,
         client: Optional[Any] = None, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(
        prog="python -m models.smoke_test",
        description="Make ONE real API call to check the provider setup (uses your API credit).",
    )
    parser.add_argument("--run", action="store_true", help="required: confirm a real API call")
    parser.add_argument("--model", choices=MODEL_NAMES, default=CHEAP_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args(argv)

    if not args.run:
        print("No API call made. Add --run to make one real request.", file=out)
        return 0

    if env is None:
        from dotenv import load_dotenv
        load_dotenv()
    try:
        config = load_config(env)
        if config.mode == MODE_MOCK:
            print("LLM_MODE is 'mock'; set LLM_MODE=anthropic to run the real provider.", file=out)
            return 2
        resp = AnthropicProvider(config, client=client).generate(args.prompt, args.model)
    except ModelError as exc:
        print("Smoke test failed: %s" % exc, file=out)
        return 2

    print("model: %s" % resp.model_name, file=out)
    print("answer: %s" % resp.answer, file=out)
    print("input_tokens: %d  output_tokens: %d" % (
        resp.estimated_input_tokens, resp.estimated_output_tokens), file=out)
    print("latency_ms: %.1f  estimated_cost_usd: %.6f" % (resp.latency_ms, resp.estimated_cost), file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
