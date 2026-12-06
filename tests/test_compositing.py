"""Color Key and Composite Image."""

import pytest

torch = pytest.importorskip("torch")

from promptgen import NODE_CLASS_MAPPINGS  # noqa: E402
from promptgen.core import compositing as cp  # noqa: E402

WHITE = (1.0, 1.0, 1.0)


def _disc_on_white(h=40, w=40, r=10, color=(1.0, 0.0, 0.0)):
    """A red disc with a 1-pixel-ish antialiased edge on white."""
    y, x = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    cover = (r + 0.5 - ((x - w / 2) ** 2 + (y - h / 2) ** 2).sqrt()).clamp(0, 1)[..., None]
    img = cover * torch.tensor(color) + (1 - cover) * torch.tensor(WHITE)
    return img[None], cover[None, ..., 0]


@pytest.mark.parametrize("text,rgb", [("#ffffff", WHITE), ("FFF", WHITE), ("255, 0, 0", (1.0, 0.0, 0.0)),
                                      ("0.0, 0.5, 1.0", (0.0, 0.5, 1.0)), ("#00ff00", (0.0, 1.0, 0.0))])
def test_parse_color(text, rgb):
    assert cp.parse_color(text) == pytest.approx(rgb)


def test_parse_color_rejects_rubbish():
    with pytest.raises(ValueError, match="colour"):
        cp.parse_color("whiteish")


def test_key_removes_background_and_keeps_subject():
    img, cover = _disc_on_white()
    _, alpha = cp.color_key(img, WHITE, tolerance=0.04, softness=0.5, shrink_px=0, feather_px=0)
    assert alpha.shape == (1, 40, 40)
    assert float(alpha[0, 0, 0]) == 0 and float(alpha[0, 20, 20]) == 1
    # edge pixels get in-between alpha: antialiased, not a hard cut
    edge = alpha[(cover > 0.1) & (cover < 0.4)]
    assert len(edge) and float(edge.min()) > 0 and float(edge.max()) < 1


def test_unmixing_gives_the_true_coverage_at_edges():
    img, cover = _disc_on_white()
    assert torch.allclose(cp.unmix_alpha(img, WHITE), cover, atol=1e-5)
    assert torch.allclose(cp.key_alpha(img, WHITE, 0, 1), cover, atol=1e-5)
    # a light grey subject is only a little "not white", so softness decides when it is solid
    grey = torch.full((1, 2, 2, 3), 0.8)
    assert float(cp.key_alpha(grey, WHITE, 0.04, 0.5).min()) == pytest.approx(0.32, abs=1e-4)
    assert float(cp.key_alpha(grey, WHITE, 0.04, 0.15).min()) == 1


def test_softness_zero_is_a_hard_cut():
    img, _ = _disc_on_white()
    alpha = cp.key_alpha(img, WHITE, 0.1, 0.0)
    assert set(alpha.unique().tolist()) <= {0.0, 1.0}


def test_shrink_pulls_the_edge_in():
    img, _ = _disc_on_white()
    a0 = cp.color_key(img, WHITE, 0.05, 0.1, shrink_px=0, feather_px=0)[1]
    a2 = cp.color_key(img, WHITE, 0.05, 0.1, shrink_px=2, feather_px=0)[1]
    assert float(a2.sum()) < float(a0.sum())
    assert bool((a2 <= a0 + 1e-6).all())
    # about 2 px off a radius of ~10: the area drops roughly like (8/10)^2
    assert float(a2.sum() / a0.sum()) == pytest.approx(0.64, abs=0.12)


def test_feather_blurs_the_edge():
    a = torch.zeros(1, 20, 20)
    a[:, :, 10:] = 1
    b = cp.blur_alpha(a, 2.0)
    assert 0 < float(b[0, 5, 9]) < 0.5 < float(b[0, 5, 10]) < 1
    assert float(b[0, 5, 0]) == 0 and float(b[0, 5, 19]) == pytest.approx(1)


def test_despill_recovers_the_subject_colour_at_edges():
    img, cover = _disc_on_white()
    out, _ = cp.color_key(img, WHITE, tolerance=0.0, softness=1.0, shrink_px=0, feather_px=0, despill=True)
    edge = ((cover > 0.3) & (cover < 0.9))[0]
    # the blended edge pixels were pinkish; after despill they are pure red again
    assert float(img[0][edge][:, 1].min()) > 0.1
    assert torch.allclose(out[0][edge], torch.tensor([1.0, 0, 0]).expand(int(edge.sum()), 3), atol=1e-4)


def test_composite_centred_with_alpha():
    bg = torch.zeros(1, 30, 40, 3)
    fg = torch.ones(1, 10, 10, 3)
    alpha = torch.zeros(1, 10, 10)
    alpha[:, 2:8, 2:8] = 1
    out = cp.composite(bg, fg, alpha)
    assert out.shape == bg.shape
    ys, xs = torch.nonzero(out[0, ..., 0] > 0.5, as_tuple=True)
    assert (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())) == (12, 17, 17, 22)


def test_composite_offset_scale_and_clipping():
    bg = torch.zeros(1, 30, 40, 3)
    fg = torch.ones(1, 10, 10, 3)
    out = cp.composite(bg, fg, None, x_offset=-20, y_offset=5, scale=2.0)
    ys, xs = torch.nonzero(out[0, ..., 0] > 0.5, as_tuple=True)
    # 20x20 centred at (20, 15) -> left -10 (clipped to 0), top 5 + 5 = 10
    assert (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())) == (10, 29, 0, 9)
    # entirely outside: background untouched
    assert float(cp.composite(bg, fg, None, x_offset=500).sum()) == 0


def test_composite_opacity_and_batches():
    bg = torch.zeros(3, 8, 8, 3)
    fg = torch.ones(1, 8, 8, 3)
    out = cp.composite(bg, fg, None, opacity=0.25)
    assert out.shape == (3, 8, 8, 3) and torch.allclose(out, torch.full_like(out, 0.25))


def test_composite_stretches_a_mismatched_alpha():
    out = cp.composite(torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8, 3), torch.ones(1, 4, 4))
    assert float(out.min()) == 1


def test_key_then_composite_nodes():
    img, _ = _disc_on_white()
    key = NODE_CLASS_MAPPINGS["PromptGenColorKey"]()
    fg, alpha, mask = key.run(img, "#ffffff", 0.04, 0.5, 1, 0.5, True)
    assert torch.allclose(alpha + mask, torch.ones_like(alpha))
    comp = NODE_CLASS_MAPPINGS["PromptGenCompositeImage"]()
    bg = torch.zeros(1, 60, 80, 3)
    out, mask_image, placed = comp.run(bg, fg, 0, 0, 1.0, 1.0, False, alpha)
    assert out.shape == bg.shape
    assert float(out[0, 30, 40, 0]) == pytest.approx(1, abs=1e-4)  # red disc in the middle
    assert float(out[0, 2, 2].sum()) == 0  # no white box around it
    # the inverted mask with invert_alpha gives the same picture
    out2 = comp.run(bg, fg, 0, 0, 1.0, 1.0, True, mask)[0]
    assert torch.allclose(out, out2, atol=1e-6)


def test_refine_mask_node():
    node = NODE_CLASS_MAPPINGS["PromptGenRefineMask"]()
    m = torch.zeros(1, 20, 20)
    m[:, 5:15, 5:15] = 1
    (hard,) = node.run(m, 2, 0.0)
    assert float(hard.sum()) == 36  # 10x10 -> 6x6
    (soft,) = node.run(m, 2, 1.0)
    assert 0 < float(soft[0, 10, 7]) < 1 and float(soft[0, 10, 10]) == pytest.approx(1, abs=1e-3)
    (inv,) = node.run(1 - m[0], 0, 0.0, True)  # 2-D mask, 1 = background
    assert inv.shape == (1, 20, 20) and torch.equal(inv, m)


def test_composite_mask_output_is_the_placed_alpha():
    bg = torch.zeros(1, 30, 40, 3)
    fg = torch.ones(1, 10, 10, 3)
    alpha = torch.zeros(1, 10, 10)
    alpha[:, 2:8, 2:8] = 1
    out, mask = cp.composite(bg, fg, alpha, x_offset=-20, y_offset=5, scale=2.0, opacity=0.5, return_mask=True)
    assert mask.shape == (1, 30, 40)
    # the alpha's square (4..16 of the 20x20 foreground) placed at left -10, top 10, then clipped
    ys, xs = torch.nonzero(mask[0] > 0.25, as_tuple=True)
    assert (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())) == (14, 25, 0, 5)
    assert float(mask.max()) == pytest.approx(0.5)
    assert torch.allclose(out[..., 0], mask)  # white over black: the picture is the mask
    assert float(cp.composite(bg, fg, None, x_offset=500, return_mask=True)[1].sum()) == 0


def test_composite_node_mask_outputs():
    comp = NODE_CLASS_MAPPINGS["PromptGenCompositeImage"]()
    assert comp.RETURN_NAMES == ("image", "mask_image", "mask")
    bg, fg = torch.rand(2, 16, 16, 3), torch.rand(1, 8, 8, 3)
    alpha = torch.zeros(1, 8, 8)
    alpha[:, :4] = 1
    out, mask_image, mask = comp.run(bg, fg, 0, 0, 1.0, 1.0, False, alpha)
    assert out.shape == (2, 16, 16, 3) and mask_image.shape == (2, 16, 16, 3) and mask.shape == (2, 16, 16)
    assert torch.equal(mask_image[..., 0], mask) and torch.equal(mask_image[..., 2], mask)
    assert float(mask.sum()) == 2 * 4 * 8
