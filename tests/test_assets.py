"""Tests for the asset library (store, index, lineage, gc, rebuild)."""

from io import BytesIO
from pathlib import Path

import pytest

from modules.assets.store import AssetStore


def _png(color: str = "white", size: tuple[int, int] = (8, 8)) -> bytes:
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def store(tmp_path: Path) -> AssetStore:
    return AssetStore(root=tmp_path / "assets")


def test_ingest_metadata_and_sharding(store: AssetStore):
    record = store.ingest_bytes(
        _png(), kind="image", mime="image/png",
        parameters={"prompt": "a red fox", "model_id": "m", "seed": 42},
        source="job:test")
    assert record.id.startswith("sha256:")
    assert record.width == 8 and record.height == 8
    # two-level hash fan-out keeps directories bounded
    parts = Path(record.path).parts
    assert len(parts) == 3 and len(parts[0]) == 2 and len(parts[1]) == 2
    assert store.abs_path(record).is_file()
    assert (store.root / store.sidecar_relpath(record.id)).is_file()
    assert store.stats()["count"] == 1


def test_dedupe_and_aliases(store: AssetStore):
    data = _png("red")
    a = store.ingest_bytes(data, kind="image", mime="image/png", filename="first.png")
    b = store.ingest_bytes(data, kind="image", mime="image/png", filename="second.png")
    assert a.id == b.id
    assert store.stats()["count"] == 1
    assert store.find_by_filename("first.png")["id"] == a.id
    assert store.find_by_filename("second.png")["id"] == a.id


def test_search_sort_and_keyset_paging(store: AssetStore):
    for i in range(5):
        store.ingest_bytes(
            _png("red", (8 + i, 8)), kind="image", mime="image/png",
            filename=f"n{i}.png",
            parameters={"prompt": f"scene {i}", "seed": i, "model_id": "m"})
    page1, cursor = store.list(limit=2, sort="bytes:asc")
    assert len(page1) == 2 and cursor
    page2, cursor2 = store.list(limit=2, sort="bytes:asc", cursor=cursor)
    assert len(page2) == 2
    ids = {r["id"] for r in page1} | {r["id"] for r in page2}
    assert len(ids) == 4
    # filters
    found, _ = store.list(q="scene 3")
    assert len(found) == 1 and found[0]["parameters"]["seed"] == 3
    seeded, _ = store.list(seed=4)
    assert len(seeded) == 1
    models, _ = store.list(model_id="m")
    assert len(models) == 5


def test_tags_and_filter(store: AssetStore):
    record = store.ingest_bytes(_png(), kind="image", mime="image/png")
    store.add_tag(record.id, "landscape")
    store.add_tag(record.id, "draft")
    tagged, _ = store.list(tag="landscape")
    assert [r["id"] for r in tagged] == [record.id]
    store.remove_tag(record.id, "draft")
    assert store.get(record.id)["tags"] == ["landscape"]


def test_search_matches_tags_and_substrings(store: AssetStore):
    record = store.ingest_bytes(_png(), kind="image", mime="image/png",
                                parameters={"prompt": "portrait"})
    store.add_tag(record.id, "Redhead")
    # the free-text query matches tag substrings, not only prompts
    assert [r["id"] for r in store.list(q="Red")[0]] == [record.id]
    assert [r["id"] for r in store.list(q="head")[0]] == [record.id]
    # the dedicated tag filter is substring too
    assert [r["id"] for r in store.list(tag="Red")[0]] == [record.id]
    assert store.distinct_tags(q="red") == ["Redhead"]


def test_lineage(store: AssetStore):
    base = store.ingest_bytes(_png("white"), kind="image", mime="image/png")
    edited = store.ingest_bytes(
        _png("blue"), kind="image", mime="image/png", lineage=[base.id])
    graph = store.lineage(edited.id)
    assert graph["ancestors"] == [[base.id]]
    reverse = store.lineage(base.id)
    assert reverse["descendants"] == [[edited.id]]


def test_soft_delete_and_gc(store: AssetStore):
    keep = store.ingest_bytes(_png("green"), kind="image", mime="image/png")
    drop = store.ingest_bytes(_png("black"), kind="image", mime="image/png")
    store.set_pinned(keep.id, True)
    store.soft_delete(drop.id)

    # excluded from normal listing, visible when asked
    ids = [r["id"] for r in store.list()[0]]
    assert drop.id not in ids
    assert drop.id in [r["id"] for r in store.list(include_deleted=True)[0]]

    assert store.gc(dry_run=True) == [drop.id]
    assert store.abs_path(drop).is_file()  # dry run deletes nothing
    assert store.gc(dry_run=False) == [drop.id]
    assert not store.abs_path(drop).exists()
    assert store.get(drop.id) is None
    assert store.get(keep.id) is not None


def test_rebuild_from_sidecars(store: AssetStore):
    for i in range(3):
        store.ingest_bytes(_png("red", (8 + i, 8)), kind="image",
                           mime="image/png", filename=f"r{i}.png")
    assert store.rebuild() == 3
    assert store.stats()["count"] == 3
    assert store.find_by_filename("r0.png") is not None


def test_prefix_search(store: AssetStore):
    store.ingest_bytes(_png(), kind="image", mime="image/png",
                       parameters={"prompt": "a lighthouse in fog"})
    assert len(store.list(q="light")[0]) == 1
    assert len(store.list(q="lighthouse")[0]) == 1
    assert store.list(q="absent")[0] == []


def test_thumbnail_is_generated_and_cached(store: AssetStore):
    record = store.ingest_bytes(_png("red", (64, 64)), kind="image", mime="image/png")
    thumb = store.ensure_thumbnail(record)
    assert thumb is not None and thumb.is_file()
    assert thumb.suffix == ".webp"
    assert store.ensure_thumbnail(record) == thumb  # cached
    # non-image assets have no thumbnail
    video = store.ingest_bytes(b"x", kind="video", mime="video/mp4")
    assert store.ensure_thumbnail(video) is None


def test_gc_retention_window(store: AssetStore, monkeypatch):
    record = store.ingest_bytes(_png("red"), kind="image", mime="image/png")
    monkeypatch.setattr(store.index, "expired", lambda cutoff: [store.get(record.id)])
    assert store.gc(dry_run=True, older_than_days=7) == [record.id]
    assert store.abs_path(record).is_file()  # dry run
    assert store.gc(dry_run=False, older_than_days=7) == [record.id]
    assert store.get(record.id) is None


def test_export_import_zip(store: AssetStore, tmp_path: Path):
    store.ingest_bytes(_png("red"), kind="image", mime="image/png",
                       filename="a.png", parameters={"prompt": "exported"})
    bundle = tmp_path / "bundle.zip"
    assert store.export_zip(bundle) == 1 and bundle.is_file()

    other = AssetStore(root=tmp_path / "assets2")
    assert other.import_zip(bundle) == 1
    assert other.stats()["count"] == 1
    found, _ = other.list(q="exported")
    assert len(found) == 1


def test_import_dir(store: AssetStore, tmp_path: Path):
    legacy = tmp_path / "outputs"
    legacy.mkdir()
    (legacy / "a.png").write_bytes(_png("red"))
    (legacy / "b.png").write_bytes(_png("blue"))
    (legacy / "notes.txt").write_text("ignored")
    assert store.import_dir(legacy) == 2
    assert store.stats()["count"] == 2
