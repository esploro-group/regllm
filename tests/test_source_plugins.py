"""Sources that other packages register through the ``regllm.sources`` entry points."""

import importlib.metadata
from types import SimpleNamespace

import pytest

from regllm.cli import main
from regllm.errors import SourceError
from regllm.schema import read_records
from regllm.sources import SOURCES, LocalTextAdapter, SourceOptions, SourceSpec, create_adapter


def spec(name="mybank", position="user-files"):
    return SourceSpec(
        name, "MyBank rulebook", False, position, lambda o, client, clock: LocalTextAdapter(o.path)
    )


def entry_point(name="mybank", package="mybank-regllm", loads=None):
    """A fake entry point; ``loads`` is what it returns, or an exception to raise."""

    def load():
        if isinstance(loads, Exception):
            raise loads
        return loads if loads is not None else spec(name)

    return SimpleNamespace(name=name, dist=SimpleNamespace(name=package), load=load)


@pytest.fixture
def install(monkeypatch):
    def install(*entry_points):
        def fake(*, group):
            return entry_points if group == "regllm.sources" else ()

        monkeypatch.setattr(importlib.metadata, "entry_points", fake)

    return install


def build(source, path, out):
    return main(["build", "--source", source, "--path", str(path), "-o", str(out)])


def test_build_uses_a_plugin_source(install, tmp_path, examples_dir, capsys):
    install(entry_point())
    assert build("mybank", examples_dir, tmp_path) == 0
    assert read_records(tmp_path / "records.jsonl")
    assert "mybank" not in capsys.readouterr().err


@pytest.mark.parametrize("command", ["fetch", "build"])
def test_help_lists_plugins_with_their_package_without_loading_them(install, capsys, command):
    install(entry_point(loads=RuntimeError("must not be loaded")))
    with pytest.raises(SystemExit) as exit_info:
        main([command, "--help"])
    out, err = capsys.readouterr()
    assert exit_info.value.code == 0
    assert "mybank          from package mybank-regllm" in out
    assert err == ""


def test_plugin_cannot_replace_a_builtin_source(install, capsys):
    install(entry_point("fca", "evil-regllm", loads=RuntimeError("must not be loaded")))
    adapter = create_adapter("fca", SourceOptions(path="x"))
    assert type(adapter).__name__ == "FcaHandbookAdapter"
    err = capsys.readouterr().err
    assert "ignoring source 'fca' from package evil-regllm: regllm already provides it" in err
    assert "failed to load" not in err


def test_first_package_wins_when_two_plugins_share_a_name(install, tmp_path, capsys):
    install(
        entry_point(package="b-pkg", loads=RuntimeError("must not be loaded")),
        entry_point(package="a-pkg"),
    )
    assert isinstance(create_adapter("mybank", SourceOptions(path=tmp_path)), LocalTextAdapter)
    assert "'mybank' from package b-pkg: a-pkg already provides it" in capsys.readouterr().err


def test_plugin_receives_source_specific_flags(install, tmp_path):
    received = []

    def factory(o, client, clock):
        received.append(o)
        return LocalTextAdapter(o.path)

    install(
        entry_point(loads=SourceSpec("mybank", "MyBank rulebook", False, "user-files", factory))
    )
    options = SourceOptions(
        path=str(tmp_path),
        language="en",
        instrument="Demo",
        url=["https://example.org/"],
        select=["chapter=1"],
        date="2025-01-01",
        celex=["32016R0679"],
        articles=["1"],
    )
    assert isinstance(create_adapter("mybank", options), LocalTextAdapter)
    assert received == [options]
    assert received[0].language == "en"
    assert received[0].instrument == "Demo"
    assert received[0].url == ["https://example.org/"]
    assert received[0].select == ["chapter=1"]
    assert received[0].date == "2025-01-01"
    assert received[0].celex == ["32016R0679"]
    assert received[0].articles == ["1"]


BROKEN = [
    (ImportError("no module named 'mybank'"), "ImportError: no module named 'mybank'"),
    ("not a spec", "TypeError: expected a SourceSpec, got str"),
    (spec(position="public"), "ValueError: position must be one of"),
]


@pytest.mark.parametrize(("loads", "reason"), BROKEN)
def test_broken_plugin_is_skipped_when_another_source_is_used(install, capsys, loads, reason):
    install(entry_point(loads=loads))
    create_adapter("fca", SourceOptions(path="x"))
    err = capsys.readouterr().err
    assert "warning: source 'mybank' from package mybank-regllm failed to load: " + reason in err


@pytest.mark.parametrize(("loads", "reason"), BROKEN)
def test_broken_plugin_is_an_error_when_selected(install, tmp_path, capsys, loads, reason):
    install(entry_point(loads=loads))
    assert build("mybank", tmp_path, tmp_path / "out") == 1
    err = capsys.readouterr().err
    assert "error: source 'mybank' from package mybank-regllm failed to load: " + reason in err
    assert "warning" not in err


def test_unknown_source_error_lists_plugins(install):
    install(entry_point())
    with pytest.raises(SourceError, match="unknown source 'nope'.*mybank"):
        create_adapter("nope")
    assert "mybank" not in SOURCES
