"""Terminal interface for the existing classifier."""

import argparse
import json
import sys
from pathlib import Path

from logging_config import configure_logging
from predictor import GreetingClassifier, MODEL_PATH
from schemas import PredictionResult


def display(results: list[PredictionResult], batch: bool, as_json: bool) -> None:
    if as_json:
        print(serialize(results, batch))
        return
    for i, r in enumerate(results, 1):
        print(
            f"[{i}] {r.text!r}  |  {r.intent} ({r.predicted_label}) → {r.recommended_route} ({r.routing_reason})"
        )
        print(
            f"    Confidence {r.confidence:.2%} · Greeting {r.greeting_probability:.2%} · Non-greeting {r.non_greeting_probability:.2%} · Threshold {r.greeting_threshold:.2%}"
        )
        print(
            f"    Coverage {r.vocabulary_coverage:.2%} · Unknown {r.is_out_of_vocabulary} · Low confidence {r.is_low_confidence} · {r.inference_latency_ms:.4f} ms{' amortized' if batch else ''}"
        )


def serialize(results: list[PredictionResult], batch: bool) -> str:
    return json.dumps(
        [r.to_dict() for r in results] if batch else results[0].to_dict(),
        allow_nan=False,
    )


def interactive(classifier: GreetingClassifier, as_json: bool) -> None:
    help_text = f"Threshold {classifier.greeting_threshold:.2%}. Enter a message, /help, /quit or /exit."
    print(help_text, file=sys.stderr)
    while True:
        if sys.stdin.isatty():
            print("> ", end="", file=sys.stderr, flush=True)
        try:
            text = input()
        except EOFError:
            return
        command = text.strip().casefold()
        if command in ("/exit", "/quit"):
            return
        if command == "/help":
            print(help_text, file=sys.stderr)
            continue
        try:
            display([classifier.predict(text)], False, as_json)
        except (ValueError, TypeError) as exc:
            print(f"Invalid message: {exc}", file=sys.stderr)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="One message")
    mode.add_argument(
        "--batch", nargs="+", metavar="TEXT", help="Messages in input order"
    )
    mode.add_argument(
        "--interactive", action="store_true", help="Read messages until /quit or EOF"
    )
    parser.add_argument(
        "--threshold", type=float, help="Greeting routing threshold (0.5 to 1)"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="Trusted local Joblib pipeline only",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="JSON on stdout (one object per interactive message)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Create a new JSON file for a single or batch prediction",
    )
    args = parser.parse_args()
    if args.interactive and args.output:
        parser.error(
            "Use --interactive --json with stdout redirection for streaming exports"
        )
    try:
        options = (
            {} if args.threshold is None else {"greeting_threshold": args.threshold}
        )
        classifier = GreetingClassifier(model_path=args.model_path, **options)
        if args.interactive:
            interactive(classifier, args.json)
        else:
            batch = args.batch is not None
            results = (
                classifier.predict_batch(args.batch)
                if batch
                else [classifier.predict(args.text)]
            )
            if args.output:
                try:
                    with args.output.open("x", encoding="utf-8") as out:
                        out.write(serialize(results, batch) + "\n")
                except FileExistsError:
                    print(
                        "Output already exists. Choose a new filename.", file=sys.stderr
                    )
                    return 1
                except OSError:
                    print(
                        "Cannot write output. Check the directory and permissions.",
                        file=sys.stderr,
                    )
                    return 1
            display(results, batch, args.json)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError):
        print(
            "Check the trusted model file, permissions and locked environment.",
            file=sys.stderr,
        )
        return 1
    except (ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
