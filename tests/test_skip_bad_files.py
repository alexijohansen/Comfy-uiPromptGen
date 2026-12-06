"""Loaders skip files they can't read (bad disk sectors, cloud placeholders, broken files) with a clear log line."""

import errno
import logging

import pytest
from PIL import Image

from promptgen import comfy
from promptgen.core.images import load_image_arrays
from promptgen.core.textfiles import explain_error, list_files
from promptgen.nodes import batch
from promptgen.nodes.batch import NoLoadableFileError, PromptGenBatchImage, PromptGenBatchText
from promptgen.nodes.load_file import PromptGenLoadImageFile, PromptGenLoadTextFile, UnreadableFileError


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    for module in ("promptgen.nodes.common", "promptgen.nodes.batch", "promptgen.nodes.load_file"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    return tmp_path


def _images(folder, names):
    folder.mkdir()
    for n in names:
        Image.new("RGB", (2, 2), (255, 0, 0)).save(folder / n)


def _load_failing_on(*bad_names):
    """A load() that raises OSError 22 (what Windows gives for an unreadable file) for the named files."""
    def load(self, path):
        if path.replace("\\", "/").rsplit("/", 1)[-1] in bad_names:
            raise OSError(errno.EINVAL, "Invalid argument")
        return load_image_arrays(path)
    return load


def test_unreadable_image_is_skipped_and_logged(out, monkeypatch, caplog):
    _images(out / "imgs", ["a.png", "b.png", "c.png"])
    monkeypatch.setattr(PromptGenBatchImage, "load", _load_failing_on("b.png"))
    node = PromptGenBatchImage()
    first = node.run("imgs", 0, True, "stop", unique_id="s")
    with caplog.at_level(logging.ERROR, logger="promptgen"):
        second = node.run("imgs", 0, True, "stop", unique_id="s")
    assert first["result"][2:] == ("a", 0, 3)
    assert second["result"][2:] == ("c", 2, 3)          # b was skipped
    assert second["ui"]["next_number"] == [3]           # and the counter moved past it
    assert "b.png" in second["ui"]["loaded"][1] and "Skipped 1" in second["ui"]["loaded"][1]
    assert "b.png" in caplog.text and "Invalid argument" in caplog.text and "Skipping" in caplog.text
    with pytest.raises(RuntimeError, match="are done"):  # c was not loaded twice
        node.run("imgs", 0, True, "stop", unique_id="s")


def test_fixed_index_moves_on_to_the_next_file(out, monkeypatch):
    _images(out / "imgs", ["a.png", "b.png", "c.png"])
    monkeypatch.setattr(PromptGenBatchImage, "load", _load_failing_on("a.png"))
    result = PromptGenBatchImage().run("imgs", 0, False, "stop")
    assert result["result"][2:] == ("b", 1, 3) and result["ui"]["next_number"] == [0]


def test_bad_last_file_with_stop_is_a_clear_error(out, monkeypatch):
    _images(out / "imgs", ["a.png", "b.png"])
    monkeypatch.setattr(PromptGenBatchImage, "load", _load_failing_on("b.png"))
    with pytest.raises(NoLoadableFileError, match="b.png.*Invalid argument"):
        PromptGenBatchImage().run("imgs", 1, False, "stop")
    # start over wraps around to the first file instead
    assert PromptGenBatchImage().run("imgs", 1, False, "start over")["result"][2] == "a"


def test_all_files_failing_stops_with_a_summary(out, monkeypatch):
    _images(out / "imgs", ["a.png", "b.png"])
    monkeypatch.setattr(PromptGenBatchImage, "load", _load_failing_on("a.png", "b.png"))
    with pytest.raises(NoLoadableFileError, match="every file in the folder failed.*a.png.*b.png"):
        PromptGenBatchImage().run("imgs", 0, True, "start over", unique_id="x")


def test_gives_up_after_many_failures_in_a_row(out, monkeypatch):
    names = [f"{i:02}.png" for i in range(6)]
    _images(out / "imgs", names)
    monkeypatch.setattr(batch, "MAX_SKIPPED", 3)
    calls = []

    def load(self, path):
        calls.append(path)
        raise OSError(errno.EIO, "Input/output error")
    monkeypatch.setattr(PromptGenBatchImage, "load", load)
    with pytest.raises(NoLoadableFileError, match="3 files in a row failed"):
        PromptGenBatchImage().run("imgs", 0, True, "start over", unique_id="y")
    assert len(calls) == 3


def test_cancel_is_not_swallowed(out, monkeypatch):
    class InterruptProcessingException(Exception):
        pass

    _images(out / "imgs", ["a.png", "b.png"])

    def load(self, path):
        raise InterruptProcessingException()
    monkeypatch.setattr(PromptGenBatchImage, "load", load)
    with pytest.raises(InterruptProcessingException):
        PromptGenBatchImage().run("imgs", 0, True, "stop", unique_id="z")


def test_broken_and_empty_images_are_skipped(out, monkeypatch):
    folder = out / "imgs"
    _images(folder, ["c.png"])
    (folder / "a.png").write_bytes(b"")                  # zero bytes
    (folder / "b.png").write_bytes(b"not really a png")  # broken
    monkeypatch.setattr(PromptGenBatchImage, "load", lambda self, path: load_image_arrays(path))
    result = PromptGenBatchImage().run("imgs", 0, True, "stop", unique_id="e")
    assert result["result"][2] == "c"
    assert "a.png" in result["ui"]["loaded"][1] and "empty" in result["ui"]["loaded"][1]


def test_unreadable_text_file_is_skipped(out, monkeypatch):
    folder = out / "prompts"
    folder.mkdir()
    (folder / "a.txt").write_bytes(b"\xff\xfe\xfa not utf-8")
    (folder / "b.txt").write_text("good", encoding="utf-8")
    assert PromptGenBatchText().run("prompts", 0, True, "stop", unique_id="t")["result"][:2] == ("good", "b")


def test_listing_leaves_out_junk_and_folders(tmp_path):
    for name in ("a.png", "._a.png", "~$b.png"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "dir.png").mkdir()
    assert list_files(str(tmp_path), (".png",)) == ["a.png"]


def test_missing_folder_says_check_the_drive(out):
    with pytest.raises(FileNotFoundError, match="not reachable.*drive"):
        PromptGenBatchImage().run(str(out / "gone"), 0, True, "stop")


def test_explain_error_hints_at_the_drive():
    assert "drive may be failing" in explain_error(OSError(errno.EINVAL, "Invalid argument"))
    assert "drive" not in explain_error(OSError(errno.ENOENT, "No such file"))
    assert explain_error(ValueError("bad")) == "ValueError: bad"


def test_load_text_file_unreadable(out, monkeypatch):
    (out / "x.txt").write_text("hi", encoding="utf-8")

    def broken(path):
        raise OSError(errno.EINVAL, "Invalid argument")
    monkeypatch.setattr("promptgen.nodes.load_file.read_text_file", broken)
    with pytest.raises(UnreadableFileError, match="x.txt.*Invalid argument"):
        PromptGenLoadTextFile().run("", "x.txt")
    result = PromptGenLoadTextFile().run("", "x.txt", if_missing="empty text")
    assert result["result"][:2] == ("", "x") and result["ui"]["loaded"][0].startswith("unreadable")


def test_load_image_file_unreadable_names_the_file(out, monkeypatch):
    monkeypatch.setattr(PromptGenLoadImageFile, "load", lambda self, path: load_image_arrays(path))
    (out / "x.png").write_bytes(b"broken")
    with pytest.raises(UnreadableFileError, match="x.png"):
        PromptGenLoadImageFile().run("", "x.png")
