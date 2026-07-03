"""Tests for utils.file_io — MD5 hashing, safe copy, path safety, image filtering."""

import os
from utils.file_io import (
    ensure_dir,
    get_md5,
    get_fast_md5,
    is_image_file,
    filter_image_files,
    relative_path,
    validate_path_safety,
    safe_copy,
)


# ── ensure_dir ────────────────────────────────────────────────────────────────


def test_ensure_dir_creates_directory(tmp_path):
    target = str(tmp_path / "a" / "b" / "c")
    assert not os.path.exists(target)
    ensure_dir(target)
    assert os.path.isdir(target)


# ── get_md5 ───────────────────────────────────────────────────────────────────


def test_get_md5_consistent(tmp_path):
    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world" * 500)
    hash1 = get_md5(str(f))
    hash2 = get_md5(str(f))
    assert hash1 == hash2
    assert len(hash1) == 32
    assert all(c in "0123456789abcdef" for c in hash1)


def test_get_md5_different_files(tmp_path):
    f1 = tmp_path / "a.bin"
    f2 = tmp_path / "b.bin"
    f1.write_bytes(b"alpha")
    f2.write_bytes(b"bravo")
    assert get_md5(str(f1)) != get_md5(str(f2))


# ── get_fast_md5 ──────────────────────────────────────────────────────────────


def test_get_fast_md5_returns_hash(tmp_path):
    f = tmp_path / "fast.bin"
    f.write_bytes(b"quick hash test content" * 200)
    result = get_fast_md5(str(f))
    assert len(result) == 32
    assert all(c in "0123456789abcdef" for c in result)


# ── is_image_file ─────────────────────────────────────────────────────────────


def test_is_image_file_jpg():
    assert is_image_file("photo.jpg") is True


def test_is_image_file_png():
    assert is_image_file("image.png") is True


def test_is_image_file_not_image():
    assert is_image_file("readme.txt") is False


def test_is_image_file_case_insensitive():
    assert is_image_file("PHOTO.JPG") is True
    assert is_image_file("image.PNG") is True
    assert is_image_file("scan.TIFF") is True


# ── filter_image_files ────────────────────────────────────────────────────────


def test_filter_image_files(tmp_path):
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.png"
    txt = tmp_path / "notes.txt"
    missing = tmp_path / "nope.jpg"

    img1.write_bytes(b"\xff\xd8")  # minimal JPEG-like bytes
    img2.write_bytes(b"\x89PNG")
    txt.write_bytes(b"text")

    paths = [str(img1), str(img2), str(txt), str(missing)]
    result = filter_image_files(paths)

    assert str(img1) in result
    assert str(img2) in result
    assert str(txt) not in result
    assert str(missing) not in result


# ── relative_path ─────────────────────────────────────────────────────────────


def test_relative_path_basic():
    assert relative_path("/a/b/c.txt", "/a/b") == "c.txt"


def test_relative_path_nested():
    assert relative_path("/a/b/c/d.txt", "/a/b") == os.path.normpath("c/d.txt")


# ── validate_path_safety ─────────────────────────────────────────────────────


def test_validate_path_safety_valid():
    assert validate_path_safety("my_project") is True


def test_validate_path_safety_cjk():
    assert validate_path_safety("项目") is False


def test_validate_path_safety_reserved_chars():
    assert validate_path_safety("my<project") is False
    assert validate_path_safety("a:b") is False
    assert validate_path_safety("x?y") is False


def test_validate_path_safety_windows_reserved():
    assert validate_path_safety("CON") is False
    assert validate_path_safety("com1") is False
    assert validate_path_safety("LPT3.txt") is False


def test_validate_path_safety_empty():
    assert validate_path_safety("") is False


# ── safe_copy ─────────────────────────────────────────────────────────────────


def test_safe_copy_basic(tmp_path):
    src = tmp_path / "original.txt"
    src.write_bytes(b"copy me")
    dst_dir = tmp_path / "output"

    result = safe_copy(str(src), str(dst_dir), md5_name=False)

    assert os.path.isfile(result)
    assert os.path.basename(result) == "original.txt"
    with open(result, "rb") as f:
        assert f.read() == b"copy me"


def test_safe_copy_md5_name(tmp_path):
    src = tmp_path / "中文文件.jpg"
    src.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
    dst_dir = tmp_path / "images"

    result = safe_copy(str(src), str(dst_dir), md5_name=True)

    assert os.path.isfile(result)
    basename = os.path.basename(result)
    name_part, ext = os.path.splitext(basename)
    assert ext == ".jpg"
    assert len(name_part) == 32
    assert all(c in "0123456789abcdef" for c in name_part)
