"""Images stored in Git LFS arrive as small text pointers when LFS objects were not pulled."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.data.bdd100k_parser import is_downloaded, is_image_file
from src.workspace.catalog import has_local_images

POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 131072\n"


def test_lfs_pointer_is_not_an_image(tmp_path: Path) -> None:
    pointer = tmp_path / "a.jpg"
    pointer.write_bytes(POINTER)
    real = tmp_path / "b.jpg"
    Image.new("RGB", (8, 8)).save(real)

    assert not is_image_file(pointer)
    assert is_image_file(real)
    assert not is_image_file(tmp_path / "missing.jpg")


def test_dataset_with_only_pointers_has_no_local_images(tmp_path: Path) -> None:
    (tmp_path / "x.jpg").write_bytes(POINTER)
    assert not has_local_images(tmp_path)
    Image.new("RGB", (8, 8)).save(tmp_path / "y.jpg")
    assert not has_local_images(tmp_path / "nope")


def test_pointer_parquet_is_not_downloaded(tmp_path: Path) -> None:
    pq = tmp_path / "p.parquet"
    pq.write_bytes(POINTER)
    assert not is_downloaded(pq)
