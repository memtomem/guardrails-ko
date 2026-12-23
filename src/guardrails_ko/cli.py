"""Command line interface."""

from __future__ import annotations

import argparse
import codecs
import contextlib
import io
import ipaddress
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .guard import KoreanGuard
from .types import Result

_BOM = "\ufeff"  # Windows editors put it first; "utf-8-sig" would also swallow half of one


def _utf8_stdio() -> None:
    """Make redirected input and output UTF-8, whatever the locale says.

    A pipe on Windows gets the ANSI code page, which lacks most characters.
    Printing would then fail once the decision was made, and the exit code would
    report an error in its place. ``PYTHONIOENCODING`` still overrides this.
    """
    chosen = "PYTHONIOENCODING" in os.environ
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if not isinstance(stream, io.TextIOWrapper):
            continue
        errors = None if stream is sys.stdin else "backslashreplace"
        if (chosen and codecs.lookup(stream.encoding).name != "utf-8-sig") or stream.isatty():
            stream.reconfigure(errors=errors)
        else:
            stream.reconfigure(encoding="utf-8", errors=errors)


def _json(result: Result, indent: int | None = None) -> str:
    # What "backslashreplace" writes for a missing character is not valid JSON,
    # so output that cannot hold every character is escaped the JSON way.
    encoding = codecs.lookup(getattr(sys.stdout, "encoding", None) or "utf-8").name
    data = {"text": result.text, **result.to_dict()}
    return json.dumps(data, ensure_ascii=encoding != "utf-8", indent=indent)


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
        # Standard input belongs to the caller and stays open.
        with args.file.open(encoding="utf-8") if args.file else contextlib.nullcontext(sys.stdin) as source:
            for number, line in enumerate(source):
                if number == 0 and line == _BOM:
                    continue  # an empty file, but for the mark
                result = guard.check((line if number else line.removeprefix(_BOM)).rstrip("\r\n"))
                blocked |= result.blocked
                print(_json(result))
        return int(blocked)
    if args.text is not None:
        text = args.text
    else:
        text = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
        text = text.removeprefix(_BOM)
    result = guard.check(text)
    if args.json:
        print(_json(result, indent=2))
    else:
        print(result.action.name)
        for f in result.findings:
            print(f"  {f.start}-{f.end}  {f.detector}/{f.type}  {f.score:.2f}  {f.message} ({f.rule})")
        if result.allowed:
            print(result.text)
    return int(result.blocked)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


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
    if not os.environ.get("GUARDRAILS_KO_API_KEY") and not _is_loopback(args.host):
        print(
            f"warning: serving on {args.host} without GUARDRAILS_KO_API_KEY; anyone who can reach it can use it",
            file=sys.stderr,
        )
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

    if argv is None:  # run as a program: the standard streams are ours to set up
        _utf8_stdio()
    args = parser.parse_args(argv)
    try:
        return int(args.run(args))
    except UnicodeDecodeError as exc:
        print(f"error: cannot read the input as {exc.encoding} (byte {exc.start})", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
