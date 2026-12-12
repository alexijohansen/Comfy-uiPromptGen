"""PromptGen Random Image Loader: a random image from a folder, picked by the seed."""

import os

import pytest
from PIL import Image

from promptgen import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, comfy
from promptgen.core.images import load_image_arrays
from promptgen.nodes.batch import NoLoadableFileError, PromptGenRandomImage


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    monkeypatch.setattr("promptgen.nodes.batch.output_dir", lambda: str(tmp_path))
    return tmp_path


@pytest.fixture
def arrays(monkeypatch):
    """Load numpy arrays instead of torch tensors, so the tests run without torch."""
    monkeypatch.setattr(PromptGenRandomImage, "load", lambda self, path: load_image_arrays(path))


def _images(folder, count=10):
    folder.mkdir(parents=True, exist_ok=True)
    names = [f"img_{i:02}" for i in range(count)]
    for i, n in enumerate(names):
        Image.new("RGB", (4 + i, 3), (i * 20, 0, 0)).save(folder / f"{n}.png")
    return names


def test_registered_with_display_name():
    assert NODE_CLASS_MAPPINGS["PromptGenRandomImage"] is PromptGenRandomImage
    assert NODE_DISPLAY_NAME_MAPPINGS["PromptGenRandomImage"] == "PromptGen Random Image Loader"


def test_inputs_have_folder_and_randomizable_seed():
    required = PromptGenRandomImage.INPUT_TYPES()["required"]
    assert list(required) == ["folder", "seed", "no_repeats"]  # new input last: old workflows keep their values
    assert required["no_repeats"][1]["default"] is True
    assert required["seed"][0] == "INT" and required["seed"][1]["control_after_generate"] is True
    assert PromptGenRandomImage.RETURN_NAMES == ("image", "mask", "name", "index", "total")


def test_loads_the_picked_image_with_its_outputs(out, arrays):
    names = _images(out / "imgs")
    result = PromptGenRandomImage().run("imgs", 123, False)
    rgb, mask, name, index, total = result["result"]
    assert total == 10 and name == names[index]
    assert rgb.shape == (3, 4 + index, 3)            # the image that belongs to that name
    assert mask.shape == (64, 64) and mask.max() == 0  # no transparency
    assert result["ui"]["loaded"] == [f"{index + 1}/10: {name}.png"]


def test_same_seed_same_image_different_seeds_spread_out(out, arrays):
    _images(out / "imgs")
    node = PromptGenRandomImage()
    assert node.run("imgs", 42, False)["result"][2] == node.run("imgs", 42, False)["result"][2]
    picked = {node.run("imgs", seed, False)["result"][2] for seed in range(200)}
    assert len(picked) == 10  # every image gets picked by some seed


def test_huge_seed_from_the_widget_works(out, arrays):
    _images(out / "imgs", 3)
    assert PromptGenRandomImage().run("imgs", 0xFFFFFFFFFFFFFFFF)["result"][4] == 3


def test_full_path_and_transparency(tmp_path, out, arrays):
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    Image.new("RGBA", (5, 5), (0, 0, 0, 0)).save(folder / "clear.png")
    (folder / "notes.txt").write_text("not an image", encoding="utf-8")
    rgb, mask, name, index, total = PromptGenRandomImage().run(str(folder), 7)["result"]
    assert (name, index, total) == ("clear", 0, 1) and mask.min() == 1.0


def test_unreadable_file_is_skipped(out, arrays):
    _images(out / "imgs", 3)
    node = PromptGenRandomImage()
    seed = next(s for s in range(100) if node.run("imgs", s, False)["result"][2] == "img_01")
    (out / "imgs" / "img_01.png").write_bytes(b"")  # broken now
    result = node.run("imgs", seed, False)
    assert result["result"][2] in ("img_00", "img_02")
    assert "img_01.png" in result["ui"]["loaded"][1] and "Skipped 1" in result["ui"]["loaded"][1]


def test_every_file_broken_gives_a_clear_error(out, arrays):
    folder = out / "bad"
    folder.mkdir()
    for n in ("a.png", "b.png"):
        (folder / n).write_bytes(b"")
    with pytest.raises(NoLoadableFileError, match="every file in the folder failed"):
        PromptGenRandomImage().run("bad", 1)


def test_empty_folder_raises(out, arrays):
    (out / "none").mkdir()
    with pytest.raises(FileNotFoundError, match="No .png"):
        PromptGenRandomImage().run("none", 1)


def test_is_changed_follows_seed_and_folder(out):
    _images(out / "imgs", 2)
    key = PromptGenRandomImage.IS_CHANGED(folder="imgs", seed=1, no_repeats=False)
    assert key == PromptGenRandomImage.IS_CHANGED(folder="imgs", seed=1, no_repeats=False)  # fixed seed: cached
    assert key != PromptGenRandomImage.IS_CHANGED(folder="imgs", seed=2, no_repeats=False)  # new seed: runs again
    Image.new("RGB", (2, 2)).save(out / "imgs" / "new.png")
    assert key != PromptGenRandomImage.IS_CHANGED(folder="imgs", seed=1, no_repeats=False)  # folder changed


def test_no_repeats_always_runs():
    key = PromptGenRandomImage.IS_CHANGED(folder="imgs", seed=1, no_repeats=True)
    assert key != key  # NaN: ComfyUI never caches it, even with a fixed seed


def test_real_tensors_like_load_image(out):
    torch = pytest.importorskip("torch")
    _images(out / "imgs", 2)
    image, mask, *_ = PromptGenRandomImage().run("imgs", 5)["result"]
    assert isinstance(image, torch.Tensor) and image.shape[0] == 1 and image.shape[3] == 3
    assert image.dtype == torch.float32 and mask.shape == (1, 64, 64)
    assert os.path.isdir(out / "imgs")


# ---- no_repeats ------------------------------------------------------------------------------

def _names(node, runs, seed=None, uid="n", folder="imgs"):
    """The names loaded in `runs` runs. seed=None: a new seed every run, like 'randomize'."""
    return [node.run(folder, i * 7919 if seed is None else seed, True, unique_id=uid)["result"][2]
            for i in range(runs)]


def test_no_repeats_uses_every_image_once_per_round(out, arrays):
    names = _images(out / "imgs", 10)
    node = PromptGenRandomImage()
    picked = _names(node, 30)
    for start in (0, 10, 20):
        assert sorted(picked[start:start + 10]) == names  # each round: every image exactly once
    assert picked[:10] != names                           # and not simply in name order


def test_no_repeats_works_with_a_fixed_seed_too(out, arrays):
    names = _images(out / "imgs", 6)
    picked = _names(PromptGenRandomImage(), 12, seed=5)
    assert sorted(picked[:6]) == names and sorted(picked[6:]) == names


def test_no_repeats_shows_progress(out, arrays):
    _images(out / "imgs", 3)
    node = PromptGenRandomImage()
    shown = [node.run("imgs", i, True, unique_id="p")["ui"]["loaded"][0] for i in range(4)]
    assert [s.split("(")[1] for s in shown] == ["1 of 3 used this round)", "2 of 3 used this round)",
                                                 "3 of 3 used this round)", "1 of 3 used this round)"]


def test_no_repeats_is_reproducible_from_a_fresh_start(out, arrays):
    from promptgen.core import counting
    _images(out / "imgs", 8)
    first = _names(PromptGenRandomImage(), 8)
    counting.reset_all()  # like restarting ComfyUI
    assert _names(PromptGenRandomImage(), 8) == first


def test_no_repeats_each_node_and_folder_has_its_own_round(out, arrays):
    names = _images(out / "imgs", 4)
    other = _images(out / "other", 3)
    node = PromptGenRandomImage()
    a = _names(node, 2, uid="a")
    b = _names(node, 4, uid="b")                            # another node starts its own round
    assert sorted(b) == names
    assert sorted(a + _names(node, 2, uid="a")) == names    # node a carries on where it was
    assert sorted(_names(node, 3, uid="a", folder="other")) == other  # new folder: new round
    assert len(set(_names(node, 4, uid="a"))) == 4          # back to the first folder: a fresh round


def test_no_repeats_picks_up_added_and_removed_images(out, arrays):
    _images(out / "imgs", 4)
    node = PromptGenRandomImage()
    first = _names(node, 2)
    for name in first:
        (out / "imgs" / f"{name}.png").unlink()            # remove the two used ones
    Image.new("RGB", (2, 2)).save(out / "imgs" / "zz_new.png")
    rest = _names(node, 3)
    assert sorted(rest) == sorted({"img_00", "img_01", "img_02", "img_03", "zz_new"} - set(first))


def test_no_repeats_skips_unreadable_files_for_the_round(out, arrays):
    _images(out / "imgs", 4)
    (out / "imgs" / "img_02.png").write_bytes(b"")         # broken
    node = PromptGenRandomImage()
    picked = _names(node, 3)
    assert sorted(picked) == ["img_00", "img_01", "img_03"]  # a full round of the readable ones
    assert _names(node, 1)[0] in ("img_00", "img_01", "img_03")


def test_no_repeats_when_all_unused_are_broken_starts_new_round(out, arrays):
    _images(out / "imgs", 3)
    node = PromptGenRandomImage()
    picked = _names(node, 2)
    (unused,) = {"img_00", "img_01", "img_02"} - set(picked)
    (out / "imgs" / f"{unused}.png").write_bytes(b"")      # the last unused one breaks
    result = node.run("imgs", 99, True, unique_id="n")
    assert result["result"][2] in picked and "Skipped 1" in result["ui"]["loaded"][1]
    assert "(2 of 3 used this round)" in result["ui"]["loaded"][0]  # the new pick + the broken one
