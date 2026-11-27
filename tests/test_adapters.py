import math

import pytest
import timm
import torch
import torch.nn.functional as F
from timm.models._manipulate import adapt_input_conv

from channel_adapters.adapters import (
    ADAPTERS, adapt_model, kernel_inherited_by_band, repeat_rescale, first_layer_parameters,
)
from channel_adapters.models import build_model, first_layer_module, first_layer_name
from channel_adapters.data import SBD_BANDS, EUROSAT_BANDS, RGB_NAMES, Split, subsample, band_orders
from channel_adapters.diagnostics import linear_cka

MODELS = ["resnet50", "vit_small_patch16_224"]


def fake_calib(n, img_size=64, seed=0):
    """Correlated, positive 'reflectance' bands, z-scored as in train.prepare."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(64, 1, 16, 16, generator=g) * 2000 + 1500
    raw = base * (0.5 + torch.rand(1, n, 1, 1, generator=g)) + 100 * torch.randn(64, n, 16, 16, generator=g)
    mean, std = raw.mean((0, 2, 3)), raw.std((0, 2, 3))
    x = (raw - mean[None, :, None, None]) / std[None, :, None, None]
    return {"x": x, "mean": mean, "std": std, "offset": 0.0, "img_size": img_size}


@pytest.mark.parametrize("in_chans", [2, 4, 12, 13, 25])
def test_repeat_rescale_matches_timm(in_chans):
    w = torch.randn(64, 3, 7, 7)
    ours = repeat_rescale(w, in_chans)
    theirs = adapt_input_conv(in_chans, w.clone())
    assert torch.allclose(ours, theirs, atol=1e-6)
    # band i inherits kernel i % 3 ...
    for i in range(in_chans):
        assert torch.allclose(ours[:, i] * in_chans / 3, w[:, i % 3])
    # ... and the total input weight is preserved only when N is a multiple of 3
    if in_chans % 3 == 0:
        assert torch.allclose(ours.sum(1), w.sum(1), atol=1e-4)
    else:
        assert not torch.allclose(ours.sum(1), w.sum(1), atol=1e-4)


def test_band_to_kernel_table():
    assert kernel_inherited_by_band(0) == "R"
    # Similar-but-Different order: blue (index 1) gets the G kernel, green gets B, red gets R
    assert [kernel_inherited_by_band(SBD_BANDS.index(b)) for b in ("B02", "B03", "B04")] == ["G", "B", "R"]
    assert [kernel_inherited_by_band(SBD_BANDS.index(b)) for b in ("B11", "B12")] == ["G", "B"]
    assert [kernel_inherited_by_band(EUROSAT_BANDS.index(b)) for b in ("B11", "B12", "B8A")] == ["G", "B", "R"]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_adapters_forward(name, adapter):
    torch.manual_seed(0)
    model = build_model(name, num_classes=10, img_size=64, pretrained=False)
    n = 12
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    adapt_model(model, adapter, n_bands=n, rgb=rgb, bands=list(SBD_BANDS), calib=fake_calib(n))
    x = torch.randn(2, n, 64, 64)
    out = model(x)
    assert out.shape == (2, 10)
    assert len(first_layer_parameters(model)) >= 1


@pytest.mark.parametrize("name", MODELS)
def test_pseudo_rgb_and_split_stem_start_as_rgb_only(name):
    torch.manual_seed(0)
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    x = torch.randn(2, 12, 64, 64)
    outs = {}
    for adapter in ("rgb-only", "pseudo-rgb", "split-stem"):
        torch.manual_seed(1)  # identical random backbone each time
        model = build_model(name, num_classes=10, img_size=64, pretrained=False).eval()
        adapt_model(model, adapter, n_bands=12, rgb=rgb)
        with torch.no_grad():
            outs[adapter] = model(x)
    assert torch.allclose(outs["rgb-only"], outs["pseudo-rgb"], atol=1e-5)
    assert torch.allclose(outs["rgb-only"], outs["split-stem"], atol=1e-5)


@pytest.mark.parametrize("name", MODELS)
def test_timm_repeat_equals_create_model_in_chans(name):
    """Our timm-repeat adapter reproduces timm.create_model(..., in_chans=12) weights."""
    torch.manual_seed(0)
    model = build_model(name, num_classes=10, img_size=64, pretrained=False)
    w3 = first_layer_module(model).weight.detach().clone()
    adapt_model(model, "timm-repeat", n_bands=12, rgb=[3, 2, 1])
    assert torch.allclose(first_layer_module(model).weight, adapt_input_conv(12, w3), atol=1e-6)


def test_first_layer_names():
    assert first_layer_name(timm.create_model("resnet50", pretrained=False)) == "conv1"
    assert first_layer_name(timm.create_model("vit_small_patch16_224", pretrained=False)) == "patch_embed.proj"


def test_subsample_is_stratified():
    y = torch.arange(10).repeat_interleave(100)
    s = subsample(Split(torch.zeros(1000, 1, 2, 2), y), 0.1, seed=0)
    assert len(s.y) == 100 and (s.y.bincount() == 10).all()


def test_band_orders_are_permutations():
    for k, o in band_orders(SBD_BANDS).items():
        assert sorted(o) == list(range(12)), k
    assert band_orders(SBD_BANDS)["rgb-first"][:3] == [3, 2, 1]


def test_cka_bounds():
    x = torch.randn(200, 16)
    assert math.isclose(linear_cka(x, x), 1.0, abs_tol=1e-5)
    assert math.isclose(linear_cka(x, 3 * x @ torch.eye(16)), 1.0, abs_tol=1e-5)
    assert 0.0 <= linear_cka(x, torch.randn(200, 16)) < 0.5


def test_wavelength_assignment_and_order_invariance():
    from channel_adapters.adapters import kernel_by_wavelength
    assert [kernel_by_wavelength(b) for b in ("B01", "B02", "B03", "B04")] == ["B", "B", "G", "R"]
    assert all(kernel_by_wavelength(b) == "R" for b in ("B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"))
    torch.manual_seed(0)
    base = build_model("resnet50", num_classes=10, img_size=64, pretrained=False)
    w3 = first_layer_module(base).weight.detach().clone()
    for order in (list(range(12)), list(range(12))[::-1]):
        bands = [SBD_BANDS[i] for i in order]
        m = build_model("resnet50", num_classes=10, img_size=64, pretrained=False)
        first_layer_module(m).weight.data.copy_(w3)
        adapt_model(m, "wavelength-init", n_bands=12, rgb=[bands.index(b) for b in RGB_NAMES], bands=bands)
        w = first_layer_module(m).weight
        for j, b in enumerate(bands):  # each band's kernel depends on the band, not its position
            assert torch.allclose(w[:, j], w3[:, "RGB".index(kernel_by_wavelength(b))] * 3 / 12, atol=1e-6)


def test_stem_lr_param_groups():
    from channel_adapters.train import RunConfig
    from channel_adapters.adapters import FIRST_LAYER_LR_MULT
    assert FIRST_LAYER_LR_MULT["stem-lr10"] == 10.0
    assert RunConfig(adapter="stem-lr10").adapter in ADAPTERS


# ----------------------------------------------------------------------------
# second study
# ----------------------------------------------------------------------------
FUNCTION_PRESERVING = ["split-stem", "split-stem-1conv", "index-stem", "composite-stem"]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("adapter", FUNCTION_PRESERVING)
def test_function_preserving_options_start_as_rgb_only(name, adapter):
    torch.manual_seed(0)
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    x = calib["x"][:2]
    outs = {}
    for a in ("rgb-only", adapter):
        torch.manual_seed(1)
        model = build_model(name, num_classes=10, img_size=64, pretrained=False).eval()
        adapt_model(model, a, n_bands=12, rgb=rgb, bands=list(SBD_BANDS), calib=calib)
        with torch.no_grad():
            outs[a] = model(F.interpolate(x, size=64))
    assert torch.allclose(outs["rgb-only"], outs[adapter], atol=1e-4)


def test_split_stem_1conv_is_the_folded_split_stem():
    torch.manual_seed(0)
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    m1 = build_model("resnet50", num_classes=10, pretrained=False)
    m2 = build_model("resnet50", num_classes=10, pretrained=False)
    m2.load_state_dict(m1.state_dict())
    adapt_model(m1, "split-stem", 12, rgb)
    adapt_model(m2, "split-stem-1conv", 12, rgb)
    with torch.no_grad():
        first_layer_module(m1).extra.weight.normal_()
        s = first_layer_module(m1)
        folded = torch.zeros_like(first_layer_module(m2).weight)
        folded[:, s.rgb_idx] = s.original.weight
        folded[:, s.other_idx] = s.extra.weight
        x = torch.randn(2, 12, 32, 32)
        assert torch.allclose(s(x), F.conv2d(x, folded, None, 2, 3), atol=1e-4)


def test_split_stem_ablations_weights():
    torch.manual_seed(0)
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    base = build_model("resnet50", num_classes=10, pretrained=False)
    w3 = first_layer_module(base).weight.detach().clone()
    for adapter in ("rgb-exact-tiled", "rgb-scaled-zero", "wavelength-eps0.1"):
        m = build_model("resnet50", num_classes=10, pretrained=False)
        first_layer_module(m).weight.data.copy_(w3)
        adapt_model(m, adapter, 12, rgb, bands=list(SBD_BANDS))
        w = first_layer_module(m).weight
        scale = 3 / 12 if adapter == "rgb-scaled-zero" else 1.0
        for j, pos in enumerate(rgb):
            assert torch.allclose(w[:, pos], w3[:, j] * scale, atol=1e-6)
        others = [i for i in range(12) if i not in rgb]
        if adapter == "rgb-scaled-zero":
            assert (w[:, others] == 0).all()
        elif adapter == "rgb-exact-tiled":
            assert torch.allclose(w[:, others], repeat_rescale(w3, 12)[:, others], atol=1e-6)
        else:
            from channel_adapters.adapters import kernel_by_wavelength
            for i in others:
                assert torch.allclose(w[:, i], 0.1 * w3[:, "RGB".index(kernel_by_wavelength(SBD_BANDS[i]))], atol=1e-6)


def test_spectral_residual_decorrelates_extra_bands():
    from channel_adapters.adapters import SpectralResidual
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    m = build_model("resnet50", num_classes=10, pretrained=False)
    adapt_model(m, "spectral-residual", 12, rgb, bands=list(SBD_BANDS), calib=calib)
    stem = first_layer_module(m)
    assert isinstance(stem, SpectralResidual)
    seen = {}
    stem.module.register_forward_pre_hook(lambda mod, inp: seen.setdefault("x", inp[0]))
    with torch.no_grad():
        stem(calib["x"])
    x = seen["x"]
    px = x.permute(1, 0, 2, 3).reshape(12, -1)
    resid, colour = px[stem.other_idx], px[stem.rgb_idx]
    assert (resid @ colour.T).abs().max() / px.shape[1] < 1e-3          # residuals are orthogonal to R, G, B
    assert torch.allclose(x[:, stem.rgb_idx], calib["x"][:, stem.rgb_idx])  # R, G, B pass through


@pytest.mark.parametrize("name", MODELS)
def test_act_matched_matches_rgb_activation_scale(name):
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    torch.manual_seed(0)
    m = build_model(name, num_classes=10, img_size=64, pretrained=False)
    old = first_layer_module(m)
    x = F.interpolate(calib["x"][:64], size=64, mode="bilinear", align_corners=False)
    with torch.no_grad():
        ref = F.conv2d(x[:, rgb], old.weight, None, old.stride, old.padding).std((0, 2, 3))
    adapt_model(m, "act-matched-timm", 12, rgb, bands=list(SBD_BANDS), calib=calib)
    new = first_layer_module(m)
    with torch.no_grad():
        got = F.conv2d(x, new.weight, None, new.stride, new.padding).std((0, 2, 3))
    assert torch.allclose(got, ref, rtol=0.05)


def test_index_stem_computes_normalised_differences():
    from channel_adapters.adapters import IndexStem, SPECTRAL_INDICES
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    m = build_model("resnet50", num_classes=10, pretrained=False)
    adapt_model(m, "index-stem", 12, rgb, bands=list(SBD_BANDS), calib=calib)
    stem = first_layer_module(m)
    assert isinstance(stem, IndexStem) and len(stem.a_idx) == len(SPECTRAL_INDICES)
    raw = calib["x"][:4] * calib["std"][None, :, None, None] + calib["mean"][None, :, None, None]
    a, b = SBD_BANDS.index("B08"), SBD_BANDS.index("B04")
    ndvi = (raw[:, a] - raw[:, b]) / (raw[:, a] + raw[:, b])
    got = stem.indices(calib["x"][:4])[:, 0] * stem.idx_std[0, 0] + stem.idx_mean[0, 0]
    assert torch.allclose(got, ndvi, atol=1e-4)


def test_log_input_starts_from_the_base_option():
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    m = build_model("resnet50", num_classes=10, pretrained=False)
    adapt_model(m, "log-split-stem", 12, rgb, bands=list(SBD_BANDS), calib=calib)
    from channel_adapters.adapters import LogInput, SplitStem
    stem = first_layer_module(m)
    assert isinstance(stem, LogInput) and isinstance(stem.module, SplitStem)


def test_band_dropout_keeps_rgb():
    from channel_adapters.train import band_dropout
    x = torch.ones(64, 12, 4, 4)
    rgb = [3, 2, 1]
    y = band_dropout(x, rgb, 0.5)
    assert (y[:, rgb] == 1).all()
    others = [i for i in range(12) if i not in rgb]
    frac = (y[:, others, 0, 0] == 0).float().mean().item()
    assert 0.35 < frac < 0.65


def test_stemtune_freezes_the_backbone():
    from channel_adapters.adapters import first_layer_parameters
    from channel_adapters.models import head_parameters
    from channel_adapters.train import set_trainable
    m = build_model("resnet50", num_classes=10, pretrained=False)
    adapt_model(m, "split-stem", 12, [3, 2, 1])
    set_trainable(m, first_layer_parameters(m) + head_parameters(m))
    on = {n for n, p in m.named_parameters() if p.requires_grad}
    assert on == {"conv1.original.weight", "conv1.extra.weight", "fc.weight", "fc.bias"}


@pytest.mark.parametrize("adapter", ["spectral-residual-unit", "spectral-whiten"])
def test_spectral_transforms(adapter):
    from channel_adapters.adapters import SpectralTransform
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    m = build_model("resnet50", num_classes=10, pretrained=False)
    adapt_model(m, adapter, 12, rgb, bands=list(SBD_BANDS), calib=calib)
    stem = first_layer_module(m)
    assert isinstance(stem, SpectralTransform)
    px = calib["x"].permute(1, 0, 2, 3).reshape(12, -1)
    y = stem.t @ px
    others = [i for i in range(12) if i not in rgb]
    assert torch.allclose(y[rgb], px[rgb], atol=1e-5)
    cross = (y[others] @ px[rgb].T) / px.shape[1]
    assert cross.abs().max() < 1e-3                                  # orthogonal to R, G, B
    if adapter == "spectral-whiten":
        c = (y[others] @ y[others].T) / px.shape[1]
        assert (c - torch.diag(torch.diag(c))).abs().max() < 1e-3    # and to each other
    else:
        assert torch.allclose(y[others].std(1), torch.ones(len(others)), atol=1e-3)


def test_spectral_residual_eps0_starts_as_rgb_only():
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    outs = {}
    for a in ("rgb-only", "spectral-residual-eps0"):
        torch.manual_seed(1)
        model = build_model("resnet50", num_classes=10, pretrained=False).eval()
        adapt_model(model, a, 12, rgb, bands=list(SBD_BANDS), calib=calib)
        with torch.no_grad():
            outs[a] = model(calib["x"][:2])
    assert torch.allclose(outs["rgb-only"], outs["spectral-residual-eps0"], atol=1e-4)


# ----------------------------------------------------------------------------
# overnight study
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("n", [12, 13])
@pytest.mark.parametrize("name", MODELS)
def test_tiling_is_a_pseudo_colour_blend(name, n):
    """timm's tiled layer on N bands equals the RGB layer on 3 pseudo-colour channels, channel c
    being 3/N times the sum of the bands at positions c mod 3 (an exact mean when 3 divides N)."""
    from channel_adapters.adapters_overnight import tiling_blend
    torch.manual_seed(0)
    m = build_model(name, num_classes=10, img_size=64, pretrained=False)
    conv = first_layer_module(m)
    x = torch.randn(2, n, 64, 64, dtype=torch.float64)
    w3 = conv.weight.detach().double()
    tiled = F.conv2d(x, repeat_rescale(w3, n), None, conv.stride, conv.padding)
    p = tiling_blend(n).double()
    pseudo = torch.einsum("cn,bnhw->bchw", p, x)
    for c in range(3):
        members = [b for b in range(n) if b % 3 == c]
        assert torch.allclose(pseudo[:, c], x[:, members].sum(1) * 3 / n)
        if n % 3 == 0:
            assert torch.allclose(pseudo[:, c], x[:, members].mean(1))
    assert torch.allclose(tiled, F.conv2d(pseudo, w3, None, conv.stride, conv.padding), atol=1e-10)
    # and the blend-tile option reproduces timm-repeat exactly
    m2 = build_model(name, num_classes=10, img_size=64, pretrained=False)
    m2.load_state_dict(m.state_dict())
    adapt_model(m, "timm-repeat", n, [0, 1, 2])
    adapt_model(m2, "blend-tile", n, [0, 1, 2], bands=None, calib=fake_calib(n))
    m.eval(); m2.eval()
    xf = torch.randn(2, n, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(xf), m2(xf), atol=1e-4)


OVERNIGHT_ADAPTERS = [
    "blend-tile-z", "blend-pca", "blend-pcaw", "blend-lda", "blend-rand0", "blend-phys-svn", "blend-cir",
    "blend-swirc", "blend-idx", "blend-group:012012012012", "pseudo-rgb-init-rgb", "pseudo-rgb-init-pca",
    "pseudo-rgb-init-lda", "pseudo-rgb-init-tile", "grouptile-001112220012", "mlp-w32-d1", "mlp-w8-d2",
    "mlp-w32-d1-k3", "split-stem-extra", "split-mlp", "split-tile-a0.1", "split-rand0.1", "split-gate",
]


def _calib_with_labels(n):
    c = fake_calib(n)
    c["labeled_x"], c["labeled_y"] = c["x"], torch.arange(len(c["x"])) % 10
    return c


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("adapter", OVERNIGHT_ADAPTERS)
def test_overnight_adapters_forward(name, adapter):
    from channel_adapters.adapters_overnight import adapter_parameters
    torch.manual_seed(0)
    model = build_model(name, num_classes=10, img_size=64, pretrained=False)
    adapt_model(model, adapter, 12, [SBD_BANDS.index(b) for b in RGB_NAMES], bands=list(SBD_BANDS),
                calib=_calib_with_labels(12))
    assert model(torch.randn(2, 12, 64, 64)).shape == (2, 10)
    n = sum(p.numel() for p in adapter_parameters(model))
    if adapter.startswith("blend-"):
        assert n == 0
    if adapter == "mlp-w32-d1":
        assert n == 515                       # Caleb's count for 12 bands
    if adapter == "split-stem-extra":
        assert n == first_layer_module(model).extra.weight.numel()


@pytest.mark.parametrize("adapter", ["mlp-w32-d1", "split-mlp", "split-gate", "split-stem-extra", "pseudo-rgb-init-rgb"])
def test_overnight_function_preserving(adapter):
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    x = torch.randn(2, 12, 64, 64)
    outs = {}
    for a in ("rgb-only", adapter):
        torch.manual_seed(1)
        m = build_model("resnet50", num_classes=10, pretrained=False).eval()
        adapt_model(m, a, 12, rgb, bands=list(SBD_BANDS), calib=_calib_with_labels(12))
        with torch.no_grad():
            outs[a] = m(x)
    assert torch.allclose(outs["rgb-only"], outs[adapter], atol=1e-4)


def test_split_tile_a1_equals_rgb_exact_tiled():
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    x = torch.randn(2, 12, 64, 64)
    outs = {}
    for a in ("rgb-exact-tiled", "split-tile-a1"):
        torch.manual_seed(1)
        m = build_model("resnet50", num_classes=10, pretrained=False).eval()
        adapt_model(m, a, 12, rgb, bands=list(SBD_BANDS))
        with torch.no_grad():
            outs[a] = m(x)
    assert torch.allclose(outs["rgb-exact-tiled"], outs["split-tile-a1"], atol=1e-4)


def test_group_blend_and_orders():
    from channel_adapters.adapters_overnight import group_blend, tiling_code, tiling_blend
    from channel_adapters.data import band_order
    assert torch.allclose(group_blend(tiling_code(12)), tiling_blend(12))
    assert band_order(SBD_BANDS, "random-0") == band_orders(SBD_BANDS)["random-0"]
    assert [SBD_BANDS[i] for i in band_order(SBD_BANDS, "rgbnir")] == ["B02", "B03", "B04", "B08"]
    assert [SBD_BANDS[i] for i in band_order(SBD_BANDS, "rgbnir-c")] == ["B04", "B03", "B02", "B08"]
    assert [EUROSAT_BANDS[i] for i in band_order(EUROSAT_BANDS, "rgbnir-c")] == ["B04", "B03", "B02", "B08"]


def test_lora_and_partial_parameters():
    from channel_adapters.overnight import inject_lora, partial_parameters
    m = build_model("vit_small_patch16_224", num_classes=10, img_size=64, pretrained=False)
    adapt_model(m, "split-stem", 12, [3, 2, 1])
    lora = inject_lora(m, 4)
    assert len(lora) == 2 * 2 * len(m.blocks)
    ps = partial_parameters(m, "lora4")
    assert all(any(p is q for q in ps) for p in lora)
    r = build_model("resnet50", num_classes=10, pretrained=False)
    assert len(partial_parameters(r, "stage1tune")) > len(partial_parameters(r, "normtune")) / 10


@pytest.mark.parametrize("name", MODELS)
def test_spectral_whiten_fold_matches_at_init(name):
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    x = F.interpolate(calib["x"][:2], size=64)
    outs = {}
    for a in ("spectral-whiten", "spectral-whiten-fold"):
        torch.manual_seed(1)
        m = build_model(name, num_classes=10, img_size=64, pretrained=False).eval()
        adapt_model(m, a, 12, rgb, bands=list(SBD_BANDS), calib=calib)
        with torch.no_grad():
            outs[a] = m(x)
    assert isinstance(first_layer_module(m), torch.nn.Conv2d)
    assert torch.allclose(outs["spectral-whiten"], outs["spectral-whiten-fold"], atol=1e-3)


@pytest.mark.parametrize("adapter", ["spectral-whiten-rev", "spectral-whiten-rand0", "spectral-zca"])
def test_decorrelation_variants(adapter):
    from channel_adapters.adapters import SpectralTransform
    rgb = [SBD_BANDS.index(b) for b in RGB_NAMES]
    calib = fake_calib(12)
    m = build_model("resnet50", num_classes=10, pretrained=False)
    adapt_model(m, adapter, 12, rgb, bands=list(SBD_BANDS), calib=calib)
    stem = first_layer_module(m)
    assert isinstance(stem, SpectralTransform)
    px = calib["x"].permute(1, 0, 2, 3).reshape(12, -1)
    y = stem.t @ px
    others = [i for i in range(12) if i not in rgb]
    assert torch.allclose(y[rgb], px[rgb], atol=1e-5)
    assert ((y[others] @ px[rgb].T) / px.shape[1]).abs().max() < 1e-3        # orthogonal to R, G, B
    c = (y[others] @ y[others].T) / px.shape[1]
    assert (c - torch.diag(torch.diag(c))).abs().max() < 1e-3                 # and to each other
    if adapter == "spectral-zca":
        assert torch.allclose(torch.diag(c), torch.ones(len(others)), atol=2e-2)
