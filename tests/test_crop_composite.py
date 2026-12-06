"""Crop for Video and Composite Video Frames: crop box, feathering, colour matching, encoding."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from promptgen.core.crop_composite import Compositor, CropBox, box_from_mask, clamp_box, feather_mask  # noqa: E402
from promptgen.core.crop_composite import resize  # noqa: E402
from promptgen.nodes.crop_composite import PromptGenCompositeFrames, PromptGenCropForVideo, output_size  # noqa: E402


def _picture(w=400, h=300):
    """Smooth colour gradients (noise would not survive video compression in the save test)."""
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    return torch.stack([xs, ys, (xs + ys) / 2], dim=-1)[None] * 0.8 + 0.1


# ---- box ------------------------------------------------------------------------------------

def test_clamp_box_stays_inside():
    assert clamp_box(400, 300, 100, 80, 160, 96) == CropBox(100, 80, 160, 96, 400, 300)
    assert clamp_box(400, 300, 350, 250, 160, 96) == CropBox(350, 250, 50, 50, 400, 300)
    assert clamp_box(400, 300, 0, 0, 0, 0) == CropBox(0, 0, 400, 300, 400, 300)


def test_box_from_mask():
    mask = torch.zeros((1, 100, 200))
    assert box_from_mask(mask) is None
    mask[0, 20:40, 50:90] = 1
    assert box_from_mask(mask) == (50, 20, 40, 20)


# ---- feather and composite -------------------------------------------------------------------

def test_feather_fades_inner_sides_only():
    box = CropBox(0, 50, 100, 80, 400, 300)  # on the left border only
    m = feather_mask(box, 16)
    assert m.shape == (80, 100)
    assert m[40, 0] == 1  # left side lies on the picture's border: no fade
    assert m[40, -1] < 0.05 and m[0, 50] < 0.05 and m[-1, 50] < 0.05
    assert m[40, 50] == 1


def test_composite_leaves_rest_of_picture_untouched_and_pastes_centre():
    pic = _picture()
    box = clamp_box(400, 300, 100, 80, 160, 96)
    comp = Compositor(pic[0], box, feather=8, color_mode="off")
    gen = torch.full((3, 64, 112, 3), 0.5)  # the model's own size: scaled back to the crop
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
    box = clamp_box(200, 200, 50, 50, 96, 96)
    crop = pic[:, box.y:box.y + box.height, box.x:box.x + box.width]
    drifted = (crop + 0.15).repeat(4, 1, 1, 1)
    matched = Compositor(pic[0], box, 8, "per frame (smoothed)").crop_frames(drifted)
    plain = Compositor(pic[0], box, 8, "off").crop_frames(drifted)
    centre = (slice(None), slice(40, 56), slice(40, 56))
    target = crop[0, 40:56, 40:56].mean()
    assert abs(matched[centre].mean() - target) < 0.02
    assert abs(plain[centre].mean() - target) > 0.1


# ---- nodes -----------------------------------------------------------------------------------

def _crop(pic, **kw):
    args = dict(x=100, y=80, width=160, height=96)
    args.update(kw)
    return PromptGenCropForVideo().run(pic, **args)["result"]


def test_crop_node_keeps_pixels():
    pic = _picture()
    crop, info, w, h, text = _crop(pic)
    assert (w, h) == (160, 96) and crop.shape == (1, 96, 160, 3)
    assert torch.equal(crop[0], pic[0, 80:176, 100:260])
    assert "Crop 160x96 at (100, 80)" in text


def test_crop_node_uses_mask():
    pic = _picture()
    mask = torch.zeros((1, 300, 400))
    mask[0, 100:150, 200:260] = 1
    _, info, w, h, _ = _crop(pic, mask=mask)
    assert (info.box.x, info.box.y, w, h) == (200, 100, 60, 50)


def test_composite_frames_node():
    pic = _picture()
    crop, info, w, h, _ = _crop(pic)
    frames = resize(crop, 128, 64).repeat(5, 1, 1, 1)  # the video model made another size
    out, text = PromptGenCompositeFrames().run(frames, info, 16, "first frame only", 0)["result"]
    assert out.shape == (5, 300, 400, 3)
    # the crop pasted back onto itself leaves the picture (nearly) unchanged
    assert (out - pic).abs().max() < 0.05
    assert "Pasted 5 frames" in text


def test_composite_frames_node_scales_output():
    pic = _picture(402, 302)
    crop, info, _, _, _ = _crop(pic)
    out, text = PromptGenCompositeFrames().run(crop.repeat(3, 1, 1, 1), info, 16, "off", 200)["result"]
    assert out.shape == (3, 150, 200, 3) and "Output 200x150" in text


def test_composite_frames_output_feeds_video_writer(tmp_path):
    """What Create Video + Save Video do with the frames: encode them, size must be even."""
    pytest.importorskip("av")
    from promptgen.core.video import EncoderSettings, VideoWriter, read_video

    pic = _picture(402, 302)
    crop, info, _, _, _ = _crop(pic)
    out, _ = PromptGenCompositeFrames().run(crop.repeat(6, 1, 1, 1), info, 16, "per frame (smoothed)", 0)["result"]
    path = str(tmp_path / "out.mp4")
    with VideoWriter(path, out.shape[2], out.shape[1], 24, EncoderSettings(preset="ultrafast", crf=10)) as w:
        w.write_float(out)
    video = read_video(path)
    assert len(video.frames) == 6
    reference = (pic[0, :out.shape[1], :out.shape[2]].numpy() * 255).astype(np.int16)
    assert np.abs(video.frames[3].astype(np.int16) - reference).mean() < 12


def test_output_size():
    assert output_size(4001, 3001, 0) == (4000, 3000)
    assert output_size(8000, 6000, 4000) == (4000, 3000)
