import json

import pytest

from benchmarks.run import sha256
from training import publish_transformer as publish


@pytest.fixture
def model(tmp_path, monkeypatch):
    folder = tmp_path / "model"
    folder.mkdir()
    for name in publish.FILES:
        (folder / name).write_text(name, encoding="utf-8")
    results = tmp_path / "results.json"
    artifact = {name: sha256(folder / name) for name in publish.FILES}
    results.write_text(json.dumps({"transformer": {"artifact": artifact}}), encoding="utf-8")
    monkeypatch.setattr(publish, "RESULTS", results)
    return folder


def test_only_the_measured_files_and_the_card_are_published(model, tmp_path, capsys):
    (model / "README.md").write_text("local notes", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    assert publish.stage(model, out) == ["README.md"]
    assert sorted(p.name for p in out.iterdir()) == sorted([*publish.FILES, "README.md"])
    assert (out / "README.md").read_text(encoding="utf-8").startswith("---\nlicense: apache-2.0")
    publish.main([str(model)])
    assert "nothing was sent" in capsys.readouterr().out


def test_other_weights_are_refused(model, tmp_path):
    (model / "model.safetensors").write_text("retrained", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"model\.safetensors"):
        publish.stage(model, tmp_path)
    publish.RESULTS.write_text('{"transformer": {}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="which files"):
        publish.stage(model, tmp_path)


def test_upload_needs_both_options(model):
    for args in (
        [],
        [str(model), "--upload"],
        [str(model), "--repo", "a/b"],
        ["--verify", "a/b@main"],
        ["--verify", "a/b@" + "release-" * 5],
    ):
        with pytest.raises(SystemExit):
            publish.main(args)
