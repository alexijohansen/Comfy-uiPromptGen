"""Crop for Video and the composite nodes: box fitting, feathering, colour matching, saving."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from promptgen import comfy  # noqa: E402
from promptgen.core.crop_composite import (Compositor, CropBox, box_from_mask, feather_mask,  # noqa: E402
                                           fit_crop, generation_size)
from promptgen.nodes.crop_composite import (PromptGenCompositeFrames, PromptGenCompositeSaveVideo,  # noqa: E402
                                            PromptGenCropForVideo, output_size)


def _picture(w=400, h=300):
    """Smooth colour gradients (noise would not survive video compression in the save test)."""
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    return torch.stack([xs, ys, (xs + ys) / 2], dim=-1)[None] * 0.8 + 0.1


# ---- box fitting -----------------------------------------------------------------------------

def test_generation_size_is_multiple_and_keeps_shape():
    assert generation_size(1000, 1000, 1344, 32) == (1344, 1344)
    w, h = generation_size(1600, 900, 1344, 32)
    assert w == 1344 and h % 32 == 0 and abs(w / h - 16 / 9) < 0.05
    w, h = generation_size(300, 1000, 1344, 32)  # portrait
    assert h == 1344 and w % 32 == 0
    assert generation_size(5000, 100, 1344, 32)[0] / generation_size(5000, 100, 1344, 32)[1] <= 2.5


@pytest.mark.parametrize("x,y,w,h", [(100, 100, 500, 200), (0, 0, 300, 700), (3500, 2500, 900, 900),
                                     (10, 10, 3990, 50), (0, 0, 0, 0)])
def test_fit_crop_matches_generation_shape_and_stays_inside(x, y, w, h):
    box = fit_crop(4000, 3000, x, y, w, h, 1344, 32)
    assert 0 <= box.x and box.x + box.width <= 4000
    assert 0 <= box.y and box.y + box.height <= 3000
    assert box.gen_width % 32 == 0 and box.gen_height % 32 == 0
    # shape matches to within a pixel of rounding
    assert abs(box.width / box.height - box.gen_width / box.gen_height) < 2 / min(box.width, box.height)


def test_fit_crop_widens_around_centre():
    box = fit_crop(4000, 3000, 1000, 1000, 500, 500, 1344, 32)
    assert (box.width, box.height) == (500, 500)
    for w, h in ((900, 500), (700, 900), (1234, 567)):
        box = fit_crop(4000, 3000, 1000, 1000, w, h, 1344, 32)
        assert box.width >= w and box.height >= h and (box.width, box.height) != (w, h)
        assert abs(box.x + box.width / 2 - (1000 + w / 2)) <= 1
        assert abs(box.y + box.height / 2 - (1000 + h / 2)) <= 1


def test_fixed_aspect_ratio():
    box = fit_crop(4000, 3000, 500, 500, 600, 600, 1280, 16, aspect=16 / 9)
    assert (box.gen_width, box.gen_height) == (1280, 720)
    assert box.width / box.height == pytest.approx(16 / 9, abs=0.01)
    _, info, w, h, _ = _crop(_picture(), aspect_ratio="9:16", long_side=320, multiple=16)
    assert (w, h) == (176, 320) and info.box.height > info.box.width


def test_box_from_mask():
    mask = torch.zeros((1, 100, 200))
    assert box_from_mask(mask) is None
    mask[0, 20:40, 50:90] = 1
    assert box_from_mask(mask) == (50, 20, 40, 20)
    assert box_from_mask(mask, padding=30) == (20, 0, 100, 70)


# ---- feather and composite -------------------------------------------------------------------

def test_feather_fades_inner_sides_only():
    box = CropBox(0, 50, 100, 80, 400, 300, 128, 96)  # on the left border only
    m = feather_mask(box, 16)
    assert m.shape == (80, 100)
    assert m[40, 0] == 1  # left side lies on the picture's border: no fade
    assert m[40, -1] < 0.05 and m[0, 50] < 0.05 and m[-1, 50] < 0.05
    assert m[40, 50] == 1


def test_composite_leaves_rest_of_picture_untouched_and_pastes_centre():
    pic = _picture()
    box = fit_crop(400, 300, 100, 80, 160, 96, 0, 32)
    comp = Compositor(pic[0], box, feather=8, color_mode="off")
    gen = torch.full((3, box.gen_height, box.gen_width, 3), 0.5)
    out = comp.full_frames(gen)
    assert out.shape == (3, 300, 400, 3)
    outside = torch.ones((300, 400), dtype=torch.bool)
    outside[box.y:box.y + box.height, box.x:box.x + box.width] = False
    assert torch.equal(out[:, outside], pic[0][outside].expand(3, -1, -1))
    cy, cx = box.y + box.height // 2, box.x + box.width // 2
    assert torch.allclose(out[:, cy, cx], torch.tensor(0.5))
    assert torch.allclose(gen, torch.tensor(0.5))  # input not changed


def test_color_match_removes_brightness_drift():
    pic = torch.full((1, 200, 200, 3), 0.4) + torch.rand((1, 200, 200, 3)) * 0.1
    box = fit_crop(200, 200, 50, 50, 96, 96, 0, 32)
    crop = pic[:, box.y:box.y + box.height, box.x:box.x + box.width]
    drifted = (crop + 0.15).repeat(4, 1, 1, 1)
    matched = Compositor(pic[0], box, 8, "per frame (smoothed)").crop_frames(drifted)
    plain = Compositor(pic[0], box, 8, "off").crop_frames(drifted)
    centre = (slice(None), slice(40, 56), slice(40, 56))
    target = crop[0, 40:56, 40:56].mean()
    assert abs(matched[centre].mean() - target) < 0.02
    assert abs(plain[centre].mean() - target) > 0.1


def test_aspect_warning():
    box = fit_crop(400, 300, 0, 0, 320, 160, 0, 32)
    comp = Compositor(_picture()[0], box, 8, "off")
    assert comp.aspect_warning(torch.zeros((1, box.gen_height, box.gen_width, 3))) is None
    assert "stretched" in comp.aspect_warning(torch.zeros((1, 100, 100, 3)))


# ---- nodes -----------------------------------------------------------------------------------

def _crop(pic, **kw):
    args = dict(x=100, y=80, width=160, height=96, long_side=0, multiple=32)
    args.update(kw)
    return PromptGenCropForVideo().run(pic, **args)["result"]


def test_crop_node_outputs_model_size():
    crop, info, w, h, text = _crop(_picture(), long_side=256)
    assert crop.shape == (1, h, w, 3) and w == 256 and w % 32 == 0 and h % 32 == 0
    assert info.box.width / info.box.height == pytest.approx(w / h, abs=0.02)
    assert "Crop" in text


def test_crop_node_uses_mask():
    pic = _picture()
    mask = torch.zeros((1, 300, 400))
    mask[0, 100:150, 200:260] = 1
    _, info, _, _, _ = _crop(pic, mask=mask, padding=0)
    b = info.box
    assert b.x <= 200 and b.x + b.width >= 260 and b.y <= 100 and b.y + b.height >= 150


def test_composite_frames_node_with_video_input():
    pic = _picture()
    crop, info, w, h, _ = _crop(pic)
    frames = crop.repeat(5, 1, 1, 1)
    video = SimpleNamespace(get_components=lambda: SimpleNamespace(images=frames, frame_rate=24, audio=None))
    out, text = PromptGenCompositeFrames().run(info, 16, "first frame only", video=video)["result"]
    assert out.shape == (5, 300, 400, 3)
    # the crop pasted back onto itself leaves the picture (nearly) unchanged
    assert (out - pic).abs().max() < 0.05
    with pytest.raises(ValueError):
        PromptGenCompositeFrames().run(info, 16, "off")


def test_output_size():
    assert output_size(4001, 3001, 0) == (4000, 3000)
    assert output_size(8000, 6000, 4000) == (4000, 3000)


@pytest.mark.parametrize("long_side,pixel_format", [(0, "yuv420p"), (200, "yuv420p10le")])
def test_composite_save_video(tmp_path, monkeypatch, long_side, pixel_format):
    pytest.importorskip("av")
    from promptgen.core.video import read_video

    monkeypatch.setattr(comfy, "output_dir", lambda: str(tmp_path))
    for module in ("promptgen.nodes.common", "promptgen.nodes.crop_composite"):
        monkeypatch.setattr(f"{module}.output_dir", lambda: str(tmp_path))
    pic = _picture(402, 302)
    crop, info, _, _, _ = _crop(pic)
    frames = crop.repeat(10, 1, 1, 1)
    result = PromptGenCompositeSaveVideo().run(
        info, 16, "per frame (smoothed)", 24.0, long_side, "test/out", frames=frames,
        container="mp4", codec="h264 (libx264)", crf=10, preset="ultrafast", pixel_format=pixel_format,
        audio_codec="aac", audio_bitrate_kbps=128)
    files = list((tmp_path / "test").glob("*.mp4"))
    assert len(files) == 1 and "Saved" in result["result"][0]
    video = read_video(str(files[0]))
    assert len(video.frames) == 10
    expected = (302, 402) if long_side == 0 else (150, 200)
    assert video.frames[0].shape[:2] == expected
    if long_side == 0:
        reference = (pic[0].numpy() * 255).astype(np.int16)
        assert np.abs(video.frames[5].astype(np.int16) - reference).mean() < 12
