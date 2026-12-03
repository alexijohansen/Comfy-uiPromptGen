"""Paired Filenames, Load Text File and Load Image File."""

import os

import pytest

from promptgen.core.filenames import normalize_extension, numbered_filename
from promptgen.core.textfiles import resolve_file
from promptgen.nodes.load_file import PromptGenLoadImageFile, PromptGenLoadTextFile
from promptgen.nodes.paired import PromptGenPairedFilenames


@pytest.fixture
def out(tmp_path, monkeypatch):
    for module in ("promptgen.nodes.paired", "promptgen.nodes.load_file"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    return tmp_path


def run_paired(node, number=1, auto=True, uid="p", **kw):
    args = dict(digits=4, folder_a="prompts", prefix_a="prompt", extension_a=".txt",
                folder_b="images", prefix_b="image", extension_b="png")
    args.update(kw)
    return node.run(number, auto, unique_id=uid, **args)


@pytest.mark.parametrize("ext, expected", [("png", ".png"), (".png", ".png"), (" .jpg ", ".jpg"), ("", "")])
def test_normalize_extension(ext, expected):
    assert normalize_extension(ext) == expected


def test_numbered_filename():
    assert numbered_filename("image", 7, 4, "png") == "image_0007.png"
    assert numbered_filename("", 7, 3, ".txt") == "007.txt"
    assert numbered_filename("a/b__", 12345, 2, ".txt") == "a_b_12345.txt"


def test_paired_names_share_one_counter(out):
    node = PromptGenPairedFilenames()
    runs = [run_paired(node)["result"] for _ in range(3)]
    assert [r[0] for r in runs] == [1, 2, 3]
    n, folder_a, name_a, path_a, folder_b, name_b, path_b = runs[1]
    assert (name_a, name_b) == ("prompt_0002.txt", "image_0002.png")
    assert folder_a == os.path.join(str(out), "prompts") and folder_b == os.path.join(str(out), "images")
    assert path_a == os.path.join(folder_a, name_a) and path_b == os.path.join(folder_b, name_b)


def test_paired_names_fixed_number_and_absolute_folder(out, tmp_path_factory):
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    node = PromptGenPairedFilenames()
    for _ in range(2):  # auto_increment off: the same number every run (what the Queue range button sends)
        result = run_paired(node, number=42, auto=False, folder_b=str(elsewhere))
        assert result["result"][0] == 42 and result["ui"]["next_number"] == [42]
    assert result["result"][4] == str(elsewhere) and result["result"][5] == "image_0042.png"
    assert PromptGenPairedFilenames.IS_CHANGED(auto_increment=False) == ""


def test_paired_into_loaders(out):
    from PIL import Image

    (out / "prompts").mkdir()
    (out / "images").mkdir()
    (out / "prompts" / "prompt_0005.txt").write_text("﻿a red cat\n", encoding="utf-8")
    Image.new("RGB", (3, 2), (0, 255, 0)).save(out / "images" / "image_0005.png")

    _, folder_a, name_a, _, folder_b, name_b, path_b = run_paired(PromptGenPairedFilenames(), 5, False)["result"]
    text = PromptGenLoadTextFile().run(folder_a, name_a)
    assert text["result"][:2] == ("a red cat", "prompt_0005")

    loader = PromptGenLoadImageFile()
    loader.load = lambda path: __import__("promptgen.core.images", fromlist=["x"]).load_image_arrays(path)
    rgb, mask, name, path = loader.run(folder_b, name_b)["result"]
    assert rgb.shape == (2, 3, 3) and name == "image_0005" and path == path_b


def test_load_text_finds_missing_extension_and_full_path(out):
    (out / "p").mkdir()
    (out / "p" / "x.txt").write_text("hello", encoding="utf-8")
    assert PromptGenLoadTextFile().run("p", "x")["result"][0] == "hello"
    full = str(out / "p" / "x.txt")
    assert PromptGenLoadTextFile().run("ignored/folder", full)["result"] == ("hello", "x", full)


def test_load_text_missing_file(out):
    with pytest.raises(FileNotFoundError, match="nope.txt"):
        PromptGenLoadTextFile().run("", "nope.txt")
    text, name, path = PromptGenLoadTextFile().run("", "nope.txt", "empty text")["result"]
    assert (text, name) == ("", "nope") and path.endswith("nope.txt")
    with pytest.raises(ValueError, match="No filename"):
        resolve_file("", "  ", str(out))


def test_load_image_missing_is_an_error(out):
    with pytest.raises(FileNotFoundError, match="gone"):
        PromptGenLoadImageFile().run("", "gone.png")


def test_loader_cache_key_follows_the_file(out):
    path = out / "c.txt"
    path.write_text("one", encoding="utf-8")
    first = PromptGenLoadTextFile.IS_CHANGED(folder="", filename="c.txt")
    assert first == PromptGenLoadTextFile.IS_CHANGED(folder="", filename="c.txt")
    path.write_text("two, longer", encoding="utf-8")
    assert first != PromptGenLoadTextFile.IS_CHANGED(folder="", filename="c.txt")
    assert "not found" in PromptGenLoadTextFile.IS_CHANGED(folder="", filename="none.txt")


def test_load_image_with_torch(out):
    pytest.importorskip("torch")
    from PIL import Image

    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(out / "t.png")
    image, mask, name, _ = PromptGenLoadImageFile().run("", "t")["result"]
    assert tuple(image.shape) == (1, 4, 4, 3) and float(mask.min()) == 1.0 and name == "t"
