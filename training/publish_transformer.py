"""Publish the transformer's weights: exactly the files that were measured.

    python -m training.publish_transformer models/injection-ko                      # show, send nothing
    python -m training.publish_transformer models/injection-ko --upload --repo OWNER/NAME
    python -m training.publish_transformer --verify OWNER/NAME@COMMIT

The files must match the hashes that ``benchmarks.run --transformer`` recorded.
Anything else in the directory is left behind; the model card becomes README.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from benchmarks.report import CARD, RESULTS, ROOT
from benchmarks.run import sha256
from guardrails_ko.integrations.transformer import FILES, is_commit


def measured() -> dict[str, str]:
    artifact: dict[str, str] = json.loads(RESULTS.read_text(encoding="utf-8"))["transformer"].get("artifact", {})
    if artifact.keys() != set(FILES):
        raise SystemExit("results.json does not say which files were measured; run benchmarks.run --transformer")
    return artifact


def compare(folder: Path) -> None:
    """Stop unless ``folder`` holds the measured files."""
    want = measured()
    wrong = [n for n in FILES if not (folder / n).is_file() or sha256(folder / n) != want[n]]
    if wrong:
        raise SystemExit(f"not the files that were measured: {', '.join(wrong)}")


def stage(model: Path, out: Path) -> list[str]:
    """Copy what is to be published into ``out``; return the names left behind."""
    compare(model)
    for name in FILES:
        shutil.copyfile(model / name, out / name)
    shutil.copyfile(ROOT / CARD, out / "README.md")
    return sorted(p.name for p in model.iterdir() if p.name not in FILES)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("--upload", action="store_true", help="send the files; without this nothing leaves the machine")
    parser.add_argument("--repo", help="OWNER/NAME on the Hugging Face Hub")
    parser.add_argument("--verify", metavar="REPO@COMMIT", help="download a published commit and compare it")
    args = parser.parse_args(argv)
    if args.verify:
        repo, _, revision = args.verify.partition("@")
        if not is_commit(revision):
            parser.error("--verify needs REPO@COMMIT with a full commit hash")
        from huggingface_hub import snapshot_download

        compare(Path(snapshot_download(repo, revision=revision, allow_patterns=list(FILES))))
        print(f"{args.verify} holds the measured files")
        return
    if args.model is None or args.upload != bool(args.repo):
        parser.error("give a model directory, and --upload together with --repo")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        left = stage(args.model, out)
        for p in sorted(out.iterdir()):
            print(f"{sha256(p)}  {p.stat().st_size:>11,}  {p.name}")
        if left:
            print("left behind:", ", ".join(left))
        if not args.upload:
            print("dry run: nothing was sent")
            return
        from huggingface_hub import HfApi

        commit = HfApi().upload_folder(
            repo_id=args.repo, folder_path=out, commit_message="Publish guardrails-ko weights"
        )
        print(f"commit {commit.oid}\nnow run: python -m training.publish_transformer --verify {args.repo}@{commit.oid}")


if __name__ == "__main__":
    main()
