"""Trapezium Warp (fake perspective): the warp itself, edge filling and the node."""

import pytest

torch = pytest.importorskip("torch")

from promptgen import NODE_CLASS_MAPPINGS  # noqa: E402
from promptgen.core import perspective as pv  # noqa: E402

H, W = 40, 64


def _gradient(b=1, h=H, w=W):
    """Red goes 0 -> 1 left to right, green 0 -> 1 top to bottom, blue is 0.5."""
    x = torch.linspace(0, 1, w)[None, :].expand(h, w)
    y = torch.linspace(0, 1, h)[:, None].expand(h, w)
    return torch.stack([x, y, torch.full((h, w), 0.5)], -1)[None].repeat(b, 1, 1, 1)


def test_100_percent_leaves_the_picture_alone():
    img = _gradient()
    for persp in (False, True):
        out = pv.warp_trapezium(img, 100, 100, persp)
        assert out.shape == img.shape
        assert torch.allclose(out, img, atol=1e-5)


def test_same_width_top_and_bottom_is_a_horizontal_zoom():
    out = pv.warp_trapezium(_gradient(), 200, 200)
    # 200% shows only the middle half, so red covers 0.25..0.75 instead of 0..1
    assert float(out[0, :, 0, 0].mean()) == pytest.approx(0.25, abs=0.02)
    assert float(out[0, :, -1, 0].mean()) == pytest.approx(0.75, abs=0.02)


def test_narrow_bottom_is_filled_with_edge_pixels():
    img = _gradient()
    out = pv.warp_trapezium(img, 100, 50)
    bottom = out[0, -1]
    # the outer quarter on each side of the bottom row repeats the edge colour of that row
    assert torch.allclose(bottom[: W // 4 - 1], img[0, -1, 0].expand(W // 4 - 1, 3), atol=1e-5)
    assert torch.allclose(bottom[-(W // 4 - 1):], img[0, -1, -1].expand(W // 4 - 1, 3), atol=1e-5)
    # the middle half holds the whole row, squeezed
    assert float(bottom[W // 4 + 1, 0]) < 0.1 and float(bottom[3 * W // 4 - 2, 0]) > 0.9
    # the top row is untouched
    assert torch.allclose(out[0, 0], img[0, 0], atol=1e-5)


def test_wide_top_fakes_a_view_from_above():
    img = _gradient()
    out = pv.warp_trapezium(img, 120, 100)
    # the top row is zoomed in (its sides are cropped), the bottom row is unchanged
    assert float(out[0, 0, 0, 0]) > 0.05 and float(out[0, 0, -1, 0]) < 0.95
    assert torch.allclose(out[0, -1], img[0, -1], atol=1e-5)
    # nothing is filled: no row repeats an edge pixel
    assert float((out[0, :, 1, 0] - out[0, :, 0, 0]).abs().min()) > 0


def test_rows_keep_their_height_without_true_perspective():
    out = pv.warp_trapezium(_gradient(), 60, 140)
    assert torch.allclose(out[0, :, W // 2, 1], _gradient()[0, :, W // 2, 1], atol=1e-5)


def test_true_perspective_bunches_rows_towards_the_narrow_edge():
    img = _gradient()
    out = pv.warp_trapezium(img, 50, 100, true_perspective=True)
    # corners stay where they are
    assert torch.allclose(out[0, -1], img[0, -1], atol=1e-4)
    # the middle output row shows a row from below the middle of the input (the narrow top is farther away)
    assert float(out[0, H // 2, W // 2, 1]) > float(img[0, H // 2, W // 2, 1]) + 0.05


def test_homography_maps_corners():
    import numpy as np

    m = pv.trapezium_homography(1.2, 0.7)
    for (x, y), (u, v) in zip([(-1.2, -1), (1.2, -1), (0.7, 1), (-0.7, 1)], [(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        p = m @ np.array([x, y, 1.0])
        assert p[:2] / p[2] == pytest.approx([u, v])


def test_batches_and_interpolations():
    img = _gradient(b=3)
    for mode in pv.INTERPOLATIONS:
        out = pv.warp_trapezium(img, 120, 80, interpolation=mode)
        assert out.shape == img.shape and float(out.min()) >= 0 and float(out.max()) <= 1
        assert torch.allclose(out[0], out[2])


def test_bad_values_are_clear_errors():
    with pytest.raises(ValueError, match="more than 0%"):
        pv.warp_trapezium(_gradient(), 0, 100)
    with pytest.raises(ValueError, match="interpolation"):
        pv.warp_trapezium(_gradient(), 100, 90, interpolation="lanczos")


def test_node(monkeypatch):
    from promptgen.nodes import perspective as node_mod

    monkeypatch.setattr(node_mod, "CHUNK", 2)
    node = NODE_CLASS_MAPPINGS["PromptGenTrapeziumWarp"]()
    img = _gradient(b=5)
    (out,) = node.run(img, 120, 100, False, "bilinear")
    assert out.shape == img.shape and out.device.type == "cpu"
    assert torch.allclose(out, pv.warp_trapezium(img, 120, 100), atol=1e-6)
    inputs = node.INPUT_TYPES()["required"]
    assert list(inputs) == ["image", "top_width_percent", "bottom_width_percent", "true_perspective",
                            "interpolation"]
