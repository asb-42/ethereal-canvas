"""Model store: discovery, adoption by symlink, and resolution."""

from pathlib import Path

import pytest

from modules.runtime import model_store


@pytest.fixture()
def env(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    state = tmp_path / "model_sources.json"
    monkeypatch.setattr(model_store, "STORE_ROOT", store)
    monkeypatch.setattr(model_store, "SOURCES_FILE", state)
    return tmp_path, store


def _weights(path: Path, size: int = 1024 ** 3 + 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)


def _hf_repo(root: Path, org: str, name: str, digest: str = "abc123") -> Path:
    repo = root / f"models--{org}--{name}"
    snap = repo / "snapshots" / digest
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model_index.json").write_text("{}")
    _weights(snap / "transformer" / "diffusion_pytorch_model.safetensors")
    return repo


def test_scan_finds_huggingface_repos(env):
    root, _store = env
    _hf_repo(root / "hub", "Acme", "Widget")

    result = model_store.scan([str(root / "hub")])

    assert [m["id"] for m in result["models"]] == ["Acme/Widget"]
    model = result["models"][0]
    assert model["layout"] == "hf"
    assert model["size"] >= 1024 ** 3
    assert model["adopted"] is False


def test_adopt_links_without_copying_and_resolves(env):
    root, store = env
    repo = _hf_repo(root / "hub", "Acme", "Widget")

    entry = model_store.adopt("Acme/Widget", str(repo))

    link = Path(entry["link"])
    assert link.is_symlink()
    assert link.resolve() == repo.resolve()
    # nothing was copied: the store holds only the symlink
    assert [p.name for p in (store / "Widget").iterdir()] == [link.name]

    resolved = model_store.resolve("Acme/Widget")
    assert resolved is not None
    assert resolved.path.name == "abc123"
    assert (resolved.path / "model_index.json").is_file()
    assert model_store.model_present("Acme/Widget") is True


def test_adopt_plain_diffusers_directory(env):
    root, store = env
    plain = root / "studio" / "SomeModel"
    (plain).mkdir(parents=True)
    (plain / "model_index.json").write_text("{}")
    _weights(plain / "vae" / "diffusion_pytorch_model.safetensors")

    entry = model_store.adopt("local/SomeModel", str(plain))

    assert Path(entry["link"]).is_symlink()
    resolved = model_store.resolve("local/SomeModel")
    assert resolved is not None and resolved.path == plain.resolve()
    assert (store / "SomeModel" / "source").is_symlink()


def test_unadopt_removes_only_the_link(env):
    root, _store = env
    repo = _hf_repo(root / "hub", "Acme", "Widget")
    model_store.adopt("Acme/Widget", str(repo))

    assert model_store.unadopt("Acme/Widget") is True

    assert repo.is_dir()
    assert model_store.resolve("Acme/Widget") is None
    assert model_store.adopted() == {}


def test_scan_reports_duplicate_ids_across_roots(env):
    root, _store = env
    _hf_repo(root / "a", "Acme", "Widget")
    _hf_repo(root / "b", "Acme", "Widget", digest="def456")

    result = model_store.scan([str(root / "a"), str(root / "b")])

    assert len(result["models"]) == 2
    assert {d["id"] for d in result["duplicates"]} == {"Acme/Widget"}
    assert sum(1 for m in result["models"] if m["duplicate_of"]) == 1


def test_scan_lists_standalone_checkpoint_files(env):
    root, _store = env
    weights = root / "comfy" / "models" / "checkpoints" / "flux-dev.safetensors"
    _weights(weights, 128 * 1024 ** 2)

    result = model_store.scan([str(root / "comfy")])

    assert [(m["id"], m["layout"], m["kind"]) for m in result["models"]] == [
        ("local/checkpoints/flux-dev", "file", "model")]
    assert result["models"][0]["size"] == 128 * 1024 ** 2


def test_local_snapshot_sees_an_adopted_tree(env):
    from modules.backends.prompt_rewriter import _local_snapshot

    root, _store = env
    repo = _hf_repo(root / "hub", "Acme", "Widget")
    model_store.adopt("Acme/Widget", str(repo))

    snap = _local_snapshot("Acme/Widget", require_weights=True)
    assert snap is not None and snap.name == "abc123"


def test_scan_maps_nested_pipeline_folder_to_registry_id(env):
    # H3 keeps the pipeline one level down (MiniMax-H3/FL2VA); the link must
    # land under the registry id, not a meaningless "local/FL2VA".
    root, _store = env
    nested = root / "studio" / "MiniMax-H3" / "FL2VA"
    nested.mkdir(parents=True)
    (nested / "model_index.json").write_text("{}")
    _weights(nested / "transformer" / "model.safetensors")

    result = model_store.scan([str(root / "studio")])

    assert [m["id"] for m in result["models"]] == ["MiniMaxAI/MiniMax-H3"]


def test_pretrained_target_prefers_adopted_tree(env):
    root, _store = env
    repo = _hf_repo(root / "hub", "Acme", "Widget")
    model_store.adopt("Acme/Widget", str(repo))

    source, extra = model_store.pretrained_target("Acme/Widget", "/tmp/cache")

    assert source.endswith("abc123")
    assert extra == {}


def test_pretrained_target_falls_back_to_repo_id(env):
    root, _store = env

    source, extra = model_store.pretrained_target("Acme/Missing", root / "cache")

    assert source == "Acme/Missing"
    assert extra == {"cache_dir": str(root / "cache")}
