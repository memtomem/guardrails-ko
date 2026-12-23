"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .guard import KoreanGuard


def _guard(args: argparse.Namespace) -> KoreanGuard:
    if args.config:
        return KoreanGuard.from_config(args.config)
    return KoreanGuard.for_input(mask_style="label") if args.direction == "input" else KoreanGuard.for_output()


def _check(args: argparse.Namespace) -> int:
    if args.text is not None and args.file:
        raise ValueError("give either TEXT or --file, not both")
    if args.text is not None and args.lines:
        raise ValueError("--lines reads --file or standard input; it cannot be combined with TEXT")
    guard = _guard(args)
    if args.lines:
        blocked = False
        source = args.file.open(encoding="utf-8") if args.file else sys.stdin
        with source:
            for line in source:
                result = guard.check(line.rstrip("\r\n"))
                blocked |= result.blocked
                print(json.dumps({"text": result.text, **result.to_dict()}, ensure_ascii=False))
        return int(blocked)
    if args.text is not None:
        text = args.text
    else:
        text = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
    result = guard.check(text)
    if args.json:
        print(json.dumps({"text": result.text, **result.to_dict()}, ensure_ascii=False, indent=2))
    else:
        print(result.action.name)
        for f in result.findings:
            print(f"  {f.start}-{f.end}  {f.detector}/{f.type}  {f.score:.2f}  {f.message} ({f.rule})")
        if result.allowed:
            print(result.text)
    return int(result.blocked)


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from .server import create_app
    except ModuleNotFoundError as exc:
        print(f"{exc.name} is missing; install guardrails-ko[server]", file=sys.stderr)
        return 2
    guards = {}
    if args.input_config:
        guards["input"] = KoreanGuard.from_config(args.input_config)
    if args.output_config:
        guards["output"] = KoreanGuard.from_config(args.output_config)
    uvicorn.run(create_app(guards), host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="guardrails-ko", description="Guardrails for Korean LLM applications.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="check text; exits 1 when blocked")
    check.add_argument("text", nargs="?", help="text to check; standard input when omitted")
    check.add_argument("-f", "--file", type=Path)
    check.add_argument("-d", "--direction", choices=["input", "output"], default="input")
    check.add_argument("-c", "--config", type=Path, help="TOML or JSON guard configuration")
    check.add_argument("--json", action="store_true", help="print the full result as JSON")
    check.add_argument("--lines", action="store_true", help="treat each line as one text; print JSON lines")
    check.set_defaults(run=_check)

    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--input-config", type=Path)
    serve.add_argument("--output-config", type=Path)
    serve.set_defaults(run=_serve)

    args = parser.parse_args(argv)
    try:
        return int(args.run(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
