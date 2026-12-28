"""Ways to feed N bands to a network that was trained on three.

Every adapter takes an RGB-pretrained timm model (in_chans=3) and returns the
same model modified in place so that its forward pass accepts a tensor with
``len(bands)`` channels, in the order given by ``bands``. ``rgb`` gives the
positions of the red, green and blue bands inside that order.

Adapters
--------
timm-repeat    timm's default: tile the R,G,B kernels across the N bands and
               scale by 3/N (``adapt_input_conv`` in timm/models/_manipulate.py).
random-init    a freshly initialized first layer with N input channels.
mean-rgb-init  every band gets the mean of the R, G, B kernels, scaled by 3/N.
rgb-only       keep the model as is and feed it only the R, G, B bands.
pseudo-rgb     a 1x1 projection N -> 3 in front of the untouched first layer,
               initialized to select R, G, B (so it starts as rgb-only).
split-stem     R, G, B through the original first layer, the other N-3 bands
               through a parallel zero-initialized copy; outputs are summed
               (so it also starts as rgb-only).
warmup         timm-repeat initialization; the training loop first trains only
               the first layer and the head, then everything (see train.py).
wavelength-init  like timm-repeat, but each band gets the R, G or B kernel whose
               centre wavelength is nearest its own, instead of kernel i mod 3;
               scaled by 3/N as in timm. Needs the band names.
stem-lr10      timm-repeat initialization; the first layer is trained with a
               learning rate 10x higher than the rest of the network (train.py).

Second study (split-stem is one N-band conv: unscaled R, G, B kernels, zeros elsewhere)
------------
split-stem-1conv   that single conv, as an ordinary N-band layer.
rgb-exact-tiled    timm's tiling, but R, G, B keep their unscaled kernels.
rgb-scaled-zero    R, G, B kernels scaled by 3/N, the other bands zero.
wavelength-eps*    R, G, B unscaled; every other band starts with its nearest-
                   wavelength kernel times a small epsilon (0.03 or 0.1).
spectral-residual  the non-RGB bands are replaced by the part that a linear fit
                   on R, G, B (unlabeled training pixels) does not explain; then
                   wavelength-eps0.1. Variants: -eps0 (zero start), -unit (residuals
                   rescaled to unit variance), spectral-whiten (Gram-Schmidt in
                   wavelength order, also against the shorter extra bands).
act-matched-*      timm's or the wavelength tiling, rescaled per output channel so
                   its activations on real images match the RGB layer's (LSUV-style).
index-stem         split-stem whose zero-initialised branch also sees NDVI, NDRE,
                   MNDWI, NDBI, NBR and NDMI computed from surface reflectance.
log-*              log reflectance (z-scored) in front of timm-repeat or split-stem.
composite-stem*    five false-colour composites, each through its own copy of the
                   pretrained kernels, summed with gates that start at 1 for natural
                   colour and at 0 (or 0.1) for the others.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import first_layer_module, first_layer_name, set_submodule


# ----------------------------------------------------------------------------
# The timm default, re-implemented in four lines for the post. tests/ checks it
# matches timm.models._manipulate.adapt_input_conv exactly.
# ----------------------------------------------------------------------------
def repeat_rescale(weight: torch.Tensor, in_chans: int) -> torch.Tensor:
    """Tile the pretrained (O, 3, kH, kW) kernels across ``in_chans`` and rescale."""
    repeat = math.ceil(in_chans / 3)
    weight = weight.repeat(1, repeat, 1, 1)[:, :in_chans]   # R,G,B,R,G,B,...
    return weight * (3 / in_chans)


def kernel_inherited_by_band(band_index: int) -> str:
    """Which pretrained kernel a band inherits under timm's tiling."""
    return "RGB"[band_index % 3]


# Sentinel-2A MSI central wavelengths in nm (ESA SentiWiki, S2 mission, Table 3).
S2_WAVELENGTH_NM = {
    "B01": 442.7, "B02": 492.7, "B03": 559.9, "B04": 664.6, "B05": 704.1, "B06": 740.5, "B07": 782.8,
    "B08": 832.8, "B8A": 864.7, "B09": 945.1, "B10": 1373.5, "B11": 1613.7, "B12": 2202.4,
}
RGB_REFERENCE = {"R": "B04", "G": "B03", "B": "B02"}


def kernel_by_wavelength(band: str) -> str:
    """The pretrained kernel (R, G or B) whose band centre is nearest this band's centre."""
    w = S2_WAVELENGTH_NM[band]
    return min("RGB", key=lambda k: abs(S2_WAVELENGTH_NM[RGB_REFERENCE[k]] - w))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _clone_conv(conv: nn.Conv2d, in_channels: int, bias: bool | None = None) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None) if bias is None else bias,
        padding_mode=conv.padding_mode,
    )


def _replace_first_layer(model: nn.Module, new_weight: torch.Tensor, keep_bias: bool = True) -> nn.Conv2d:
    old = first_layer_module(model)
    new = _clone_conv(old, new_weight.shape[1])
    with torch.no_grad():
        new.weight.copy_(new_weight)
        if old.bias is not None and keep_bias:
            new.bias.copy_(old.bias)
    set_submodule(model, first_layer_name(model), new)
    return new


class BandSelect(nn.Module):
    """Pick a subset / permutation of channels, then run the wrapped module."""

    def __init__(self, module: nn.Module, indices: Sequence[int]):
        super().__init__()
        self.module = module
        self.register_buffer("indices", torch.as_tensor(list(indices), dtype=torch.long))

    def forward(self, x):
        return self.module(x[:, self.indices])


class PseudoRGB(nn.Module):
    """1x1 projection from N bands to 3 pseudo-RGB channels, then the original layer."""

    def __init__(self, original: nn.Conv2d, n_bands: int, rgb: Sequence[int]):
        super().__init__()
        self.proj = nn.Conv2d(n_bands, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            for out_c, in_c in enumerate(rgb):
                self.proj.weight[out_c, in_c, 0, 0] = 1.0
        self.original = original

    def forward(self, x):
        return self.original(self.proj(x))


class SplitStem(nn.Module):
    """RGB through the original layer, the remaining bands through a zero-init copy."""

    def __init__(self, original: nn.Conv2d, n_bands: int, rgb: Sequence[int]):
        super().__init__()
        others = [i for i in range(n_bands) if i not in set(rgb)]
        self.register_buffer("rgb_idx", torch.as_tensor(list(rgb), dtype=torch.long))
        self.register_buffer("other_idx", torch.as_tensor(others, dtype=torch.long))
        self.original = original
        self.extra = _clone_conv(original, len(others), bias=False)
        with torch.no_grad():
            self.extra.weight.zero_()

    def forward(self, x):
        out = self.original(x[:, self.rgb_idx])
        if self.other_idx.numel() > 0:
            out = out + self.extra(x[:, self.other_idx])
        return out


# ----------------------------------------------------------------------------
# adapters
# ----------------------------------------------------------------------------
def _timm_repeat(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    _replace_first_layer(model, repeat_rescale(old.weight.detach(), n_bands))


def _random_init(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    new = _clone_conv(old, n_bands)  # nn.Conv2d default (kaiming-uniform) init
    set_submodule(model, first_layer_name(model), new)


def _mean_rgb_init(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    w = old.weight.detach().mean(dim=1, keepdim=True).repeat(1, n_bands, 1, 1) * (3 / n_bands)
    _replace_first_layer(model, w)


def _rgb_only(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    set_submodule(model, first_layer_name(model), BandSelect(old, rgb))


def _pseudo_rgb(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    set_submodule(model, first_layer_name(model), PseudoRGB(old, n_bands, rgb))


def _split_stem(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    set_submodule(model, first_layer_name(model), SplitStem(old, n_bands, rgb))


def _wavelength_init(model, n_bands, rgb, bands=None, calib=None):
    if bands is None or len(bands) != n_bands:
        raise ValueError("wavelength-init needs the name of every band")
    old = first_layer_module(model)
    w = old.weight.detach()
    w = torch.stack([w[:, "RGB".index(kernel_by_wavelength(b))] for b in bands], dim=1) * (3 / n_bands)
    _replace_first_layer(model, w)


# ----------------------------------------------------------------------------
# Second study. A sum of two convolutions is one convolution, so split-stem is
# a single N-band layer whose R, G, B inputs keep the unscaled pretrained kernels
# and whose other inputs start at zero. The options below take that apart and
# build on it with priors from remote sensing.
# ----------------------------------------------------------------------------
def _rgb_kernels_at(w: torch.Tensor, n_bands: int, rgb: Sequence[int], scale: float = 1.0) -> torch.Tensor:
    """An (O, N, k, k) weight that is zero except for the R, G, B kernels at their band positions."""
    out = w.new_zeros(w.shape[0], n_bands, *w.shape[2:])
    for j, pos in enumerate(rgb):
        out[:, pos] = w[:, j] * scale
    return out


def _nearest_kernels(w: torch.Tensor, bands: Sequence[str]) -> torch.Tensor:
    """Each band's nearest-wavelength R, G or B kernel, unscaled."""
    return torch.stack([w[:, "RGB".index(kernel_by_wavelength(b))] for b in bands], dim=1)


def _needs(bands, calib, what: str):
    if bands is None:
        raise ValueError(f"{what} needs the name of every band")
    if calib is None:
        raise ValueError(f"{what} needs calibration data from the unlabeled training images")


def _split_stem_1conv(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    _replace_first_layer(model, _rgb_kernels_at(old.weight.detach(), n_bands, rgb))


def _rgb_exact_tiled(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    w = repeat_rescale(old.weight.detach(), n_bands)
    for j, pos in enumerate(rgb):
        w[:, pos] = old.weight.detach()[:, j]
    _replace_first_layer(model, w)


def _rgb_scaled_zero(model, n_bands, rgb, bands=None, calib=None):
    old = first_layer_module(model)
    _replace_first_layer(model, _rgb_kernels_at(old.weight.detach(), n_bands, rgb, scale=3 / n_bands))


def _wavelength_eps(eps: float):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        if bands is None:
            raise ValueError("wavelength-eps needs the name of every band")
        old = first_layer_module(model)
        w = old.weight.detach()
        new = _nearest_kernels(w, bands) * eps
        for j, pos in enumerate(rgb):
            new[:, pos] = w[:, j]
        _replace_first_layer(model, new)
    return adapter


class SpectralResidual(nn.Module):
    """Replace every non-RGB band by the part of it that R, G, B do not explain linearly.

    ``beta`` (N-3, 3) comes from a least-squares fit on unlabeled training pixels
    (z-scored bands, so no intercept). The wrapped layer then always sees inputs
    that are decorrelated from R, G, B, during the whole of training.
    """

    def __init__(self, module: nn.Module, rgb: Sequence[int], others: Sequence[int], beta: torch.Tensor):
        super().__init__()
        self.module = module
        self.register_buffer("rgb_idx", torch.as_tensor(list(rgb), dtype=torch.long))
        self.register_buffer("other_idx", torch.as_tensor(list(others), dtype=torch.long))
        self.register_buffer("beta", beta.float())

    def forward(self, x):
        pred = torch.einsum("bj,njhw->nbhw", self.beta.to(x.dtype), x[:, self.rgb_idx])
        x = x.clone()
        x[:, self.other_idx] = x[:, self.other_idx] - pred
        return self.module(x)


def _spectral_residual(eps: float):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        _needs(bands, calib, "spectral-residual")
        others = [i for i in range(n_bands) if i not in set(rgb)]
        px = calib["x"].permute(1, 0, 2, 3).reshape(n_bands, -1).double()   # (N, pixels), z-scored
        a, b = px[rgb].T, px[others].T                                       # (P, 3), (P, N-3)
        beta = torch.linalg.lstsq(a, b).solution.T                           # (N-3, 3)
        _wavelength_eps(eps)(model, n_bands, rgb, bands)
        conv = first_layer_module(model)
        set_submodule(model, first_layer_name(model), SpectralResidual(conv, rgb, others, beta))
    return adapter


class SpectralTransform(nn.Module):
    """A fixed linear map across bands, ``x -> T x`` per pixel, in front of the wrapped layer."""

    def __init__(self, module: nn.Module, t: torch.Tensor):
        super().__init__()
        self.module = module
        self.register_buffer("t", t.float())

    def forward(self, x):
        return self.module(torch.einsum("cd,ndhw->nchw", self.t.to(x.dtype), x))


def _spectral_transform(kind: str, eps: float = 0.1, order: str = "wavelength"):
    """Variants of spectral-residual, to separate what it does.

    ``unit``: residuals on R, G, B, rescaled to unit variance on the training pixels.
    ``whiten``: Gram-Schmidt in wavelength order, so every non-RGB band keeps only what R, G, B
    *and the shorter-wavelength extra bands* do not explain (residual variance kept, as in
    spectral-residual). R, G, B pass through unchanged in both.
    """
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        _needs(bands, calib, f"spectral-{kind}")
        others = sorted((i for i in range(n_bands) if i not in set(rgb)), key=lambda i: S2_WAVELENGTH_NM[bands[i]])
        if order == "reverse":
            others = others[::-1]
        elif order.startswith("rand"):
            g = torch.Generator().manual_seed(int(order[4:]))
            others = [others[i] for i in torch.randperm(len(others), generator=g).tolist()]
        px = calib["x"].permute(1, 0, 2, 3).reshape(n_bands, -1).double()
        t = torch.eye(n_bands, dtype=torch.float64)
        if kind == "zca":
            # residuals of the extra bands on R, G, B, then symmetric (ZCA) whitening among those residuals:
            # decorrelated, unit variance, and no band order
            a_, b_ = px[list(rgb)].T, px[others].T
            beta = torch.linalg.lstsq(a_, b_).solution                         # (3, M)
            resid_rows = torch.zeros(len(others), n_bands, dtype=torch.float64)
            for k, i in enumerate(others):
                resid_rows[k, i] = 1
                resid_rows[k, list(rgb)] = -beta[:, k]
            r = resid_rows @ px                                                # (M, P)
            evals, evecs = torch.linalg.eigh(torch.cov(r))
            w = evecs @ torch.diag(evals.clamp_min(1e-8) ** -0.5) @ evecs.T
            t[others] = w @ resid_rows
            _wavelength_eps(eps)(model, n_bands, rgb, bands)
            conv = first_layer_module(model)
            set_submodule(model, first_layer_name(model), SpectralTransform(conv, t))
            return
        done = list(rgb)
        for i in others:
            basis = done if kind == "whiten" else list(rgb)
            # band i minus its least-squares fit on the already-transformed basis bands
            z = (t[basis] @ px).T                                            # (P, |basis|)
            coef = torch.linalg.lstsq(z, px[i][:, None]).solution[:, 0]
            row = torch.zeros(n_bands, dtype=torch.float64)
            row[i] = 1
            row -= coef @ t[basis]
            if kind == "unit":
                row /= (row @ px).std()
            t[i] = row
            done.append(i)
        _wavelength_eps(eps)(model, n_bands, rgb, bands)
        conv = first_layer_module(model)
        set_submodule(model, first_layer_name(model), SpectralTransform(conv, t))
    return adapter


def _act_matched(base):
    """Start from ``base`` and rescale each output channel so that, on real images, its mean and
    standard deviation match those of the pretrained layer on R, G, B (an LSUV-style fix of the
    3/N rule, which assumes independent bands)."""
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        if calib is None:
            raise ValueError("act-matched needs calibration data from the unlabeled training images")
        old = first_layer_module(model)
        ref_w, ref_b = old.weight.detach().clone(), None if old.bias is None else old.bias.detach().clone()
        ADAPTERS[base](model, n_bands, rgb, bands)
        new = first_layer_module(model)
        x = F.interpolate(calib["x"][:512].float(), size=calib["img_size"], mode="bilinear", align_corners=False)
        with torch.no_grad():
            y_ref = F.conv2d(x[:, rgb], ref_w, None, old.stride, old.padding, old.dilation, old.groups)
            y_new = F.conv2d(x, new.weight, None, new.stride, new.padding, new.dilation, new.groups)
            dims = (0, 2, 3)
            gain = y_ref.std(dims) / y_new.std(dims).clamp_min(1e-8)
            new.weight.mul_(gain[:, None, None, None])
            if new.bias is not None:
                shift = y_ref.mean(dims) - gain * y_new.mean(dims)
                new.bias.copy_((ref_b if ref_b is not None else 0) + shift)
    return adapter


# Classic normalised differences (a - b) / (a + b), on surface reflectance. Ratios cancel illumination
# and topographic shading, and a linear first layer cannot compute them.
SPECTRAL_INDICES = {
    "NDVI": ("B08", "B04"),   # vegetation
    "NDRE": ("B8A", "B05"),   # red edge: chlorophyll, crop stress
    "MNDWI": ("B03", "B11"),  # open water
    "NDBI": ("B11", "B08"),   # built-up
    "NBR": ("B08", "B12"),    # burn severity, bare soil
    "NDMI": ("B8A", "B11"),   # canopy moisture
}


class IndexStem(nn.Module):
    """split-stem with spectral indices as extra inputs to the zero-initialised branch."""

    def __init__(self, original: nn.Conv2d, n_bands: int, rgb: Sequence[int], pairs: Sequence[tuple[int, int]],
                 mean, std, offset: float, idx_mean, idx_std):
        super().__init__()
        others = [i for i in range(n_bands) if i not in set(rgb)]
        self.register_buffer("rgb_idx", torch.as_tensor(list(rgb), dtype=torch.long))
        self.register_buffer("other_idx", torch.as_tensor(others, dtype=torch.long))
        self.register_buffer("a_idx", torch.as_tensor([p[0] for p in pairs], dtype=torch.long))
        self.register_buffer("b_idx", torch.as_tensor([p[1] for p in pairs], dtype=torch.long))
        for name, v in (("mean", mean), ("std", std), ("idx_mean", idx_mean), ("idx_std", idx_std)):
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32)[None, :, None, None])
        self.offset = float(offset)
        self.original = original
        self.extra = _clone_conv(original, len(others) + len(pairs), bias=False)
        with torch.no_grad():
            self.extra.weight.zero_()

    def indices(self, x):
        return IndexStem.normalised_differences(x, self.a_idx, self.b_idx, self.mean, self.std, self.offset,
                                                self.idx_mean, self.idx_std)

    @staticmethod
    def normalised_differences(x, a_idx, b_idx, mean, std, offset, idx_mean=0.0, idx_std=1.0):
        refl = (x.float() * std + mean - offset).clamp_min(1.0)     # digital numbers, offset removed
        a, b = refl[:, a_idx], refl[:, b_idx]
        return (((a - b) / (a + b)) - idx_mean) / idx_std

    def forward(self, x):
        out = self.original(x[:, self.rgb_idx])
        extra = torch.cat([x[:, self.other_idx], self.indices(x).to(x.dtype)], dim=1)
        return out + self.extra(extra)


def _index_stem(model, n_bands, rgb, bands=None, calib=None):
    _needs(bands, calib, "index-stem")
    pairs = [(bands.index(a), bands.index(b)) for a, b in SPECTRAL_INDICES.values() if a in bands and b in bands]
    a_idx, b_idx = torch.tensor([p[0] for p in pairs]), torch.tensor([p[1] for p in pairs])
    mean = torch.as_tensor(calib["mean"], dtype=torch.float32)[None, :, None, None]
    std = torch.as_tensor(calib["std"], dtype=torch.float32)[None, :, None, None]
    nd = IndexStem.normalised_differences(calib["x"][:512], a_idx, b_idx, mean, std, calib["offset"])
    old = first_layer_module(model)
    stem = IndexStem(old, n_bands, rgb, pairs, calib["mean"], calib["std"], calib["offset"],
                     nd.mean((0, 2, 3)), nd.std((0, 2, 3)).clamp_min(1e-6))
    set_submodule(model, first_layer_name(model), stem)


class LogInput(nn.Module):
    """Log of surface reflectance, z-scored, in front of any first layer: ratios become differences."""

    def __init__(self, module: nn.Module, mean, std, offset: float, log_mean, log_std):
        super().__init__()
        self.module = module
        for name, v in (("mean", mean), ("std", std), ("log_mean", log_mean), ("log_std", log_std)):
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32)[None, :, None, None])
        self.offset = float(offset)

    @staticmethod
    def log_refl(x, mean, std, offset):
        return torch.log((x.float() * std + mean - offset).clamp_min(1.0))

    def forward(self, x):
        z = (LogInput.log_refl(x, self.mean, self.std, self.offset) - self.log_mean) / self.log_std
        return self.module(z.to(x.dtype))


def _log_input(base):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        if calib is None:
            raise ValueError("log-input needs the band statistics of the training images")
        ADAPTERS[base](model, n_bands, rgb, bands)
        mean = torch.as_tensor(calib["mean"], dtype=torch.float32)[None, :, None, None]
        std = torch.as_tensor(calib["std"], dtype=torch.float32)[None, :, None, None]
        lr = LogInput.log_refl(calib["x"][:512], mean, std, calib["offset"])
        wrapped = LogInput(first_layer_module(model), calib["mean"], calib["std"], calib["offset"],
                           lr.mean((0, 2, 3)), lr.std((0, 2, 3)).clamp_min(1e-6))
        set_submodule(model, first_layer_name(model), wrapped)
    return adapter


# The false-colour composites an analyst flips through, as (shown as red, green, blue).
COMPOSITES = {
    "natural": ("B04", "B03", "B02"),
    "colour-infrared": ("B08", "B04", "B03"),   # vegetation bright red
    "swir": ("B12", "B8A", "B04"),              # moisture, burn scars, geology
    "agriculture": ("B11", "B08", "B02"),       # crop vigour
    "red-edge": ("B07", "B06", "B05"),
}


class CompositeStem(nn.Module):
    """Every composite goes through its own copy of the pretrained R, G, B kernels; the outputs are
    summed with per-output-channel gates. Gates start at 1 for the natural composite and at ``gate0``
    for the others, so with ``gate0 = 0`` the layer starts exactly as rgb-only, but the extra bands
    start with pretrained filters instead of zeros."""

    def __init__(self, original: nn.Conv2d, composites: Sequence[Sequence[int]], gate0: float):
        super().__init__()
        self.register_buffer("idx", torch.as_tensor([list(c) for c in composites], dtype=torch.long))
        self.convs = nn.ModuleList([original] + [_clone_conv(original, 3, bias=False) for _ in composites[1:]])
        with torch.no_grad():
            for c in self.convs[1:]:
                c.weight.copy_(original.weight)
        gates = torch.full((len(composites), original.out_channels), float(gate0))
        gates[0] = 1.0
        self.gates = nn.Parameter(gates)

    def forward(self, x):
        out = 0
        for k, conv in enumerate(self.convs):
            out = out + self.gates[k].to(x.dtype)[None, :, None, None] * conv(x[:, self.idx[k]])
        return out


def _composite_stem(gate0: float):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        if bands is None:
            raise ValueError("composite-stem needs the name of every band")
        comps = [[bands.index(b) for b in c] for c in COMPOSITES.values() if all(b in bands for b in c)]
        assert comps[0] == list(rgb), "the first composite must be natural colour"
        old = first_layer_module(model)
        set_submodule(model, first_layer_name(model), CompositeStem(old, comps, gate0))
    return adapter


ADAPTERS = {
    "timm-repeat": _timm_repeat,
    "random-init": _random_init,
    "mean-rgb-init": _mean_rgb_init,
    "rgb-only": _rgb_only,
    "pseudo-rgb": _pseudo_rgb,
    "split-stem": _split_stem,
    "warmup": _timm_repeat,  # same initialization; the schedule differs
    "wavelength-init": _wavelength_init,
    "stem-lr10": _timm_repeat,  # same initialization; the first layer's learning rate differs
    # second study: split-stem taken apart
    "split-stem-1conv": _split_stem_1conv,
    "rgb-exact-tiled": _rgb_exact_tiled,
    "rgb-scaled-zero": _rgb_scaled_zero,
    # second study: priors for the extra bands, added without changing the starting function
    "wavelength-eps0.03": _wavelength_eps(0.03),
    "wavelength-eps0.1": _wavelength_eps(0.1),
    "spectral-residual": _spectral_residual(0.1),
    "spectral-residual-eps0": _spectral_residual(0.0),
    "spectral-residual-unit": _spectral_transform("unit"),
    "spectral-whiten": _spectral_transform("whiten"),
    "spectral-whiten-rev": _spectral_transform("whiten", order="reverse"),
    "spectral-whiten-rand0": _spectral_transform("whiten", order="rand0"),
    "spectral-whiten-rand1": _spectral_transform("whiten", order="rand1"),
    "spectral-zca": _spectral_transform("zca"),
    "spectral-whiten-fold": None,  # set below: spectral-whiten folded into the first layer
    "act-matched-timm": _act_matched("timm-repeat"),
    "act-matched-wavelength": _act_matched("wavelength-init"),
    "index-stem": _index_stem,
    "log-timm": _log_input("timm-repeat"),
    "log-split-stem": _log_input("split-stem"),
    "composite-stem": _composite_stem(0.0),
    "composite-stem-g0.1": _composite_stem(0.1),
}

NEEDS_CALIB = {"spectral-residual", "spectral-residual-eps0", "spectral-residual-unit", "spectral-whiten", "act-matched-timm", "act-matched-wavelength", "index-stem",
               "log-timm", "log-split-stem"}

FIRST_LAYER_LR_MULT = {"stem-lr10": 10.0}

def _spectral_whiten_fold(model, n_bands, rgb, bands=None, calib=None):
    """spectral-whiten with its fixed band transform T folded into the first layer: conv(W, T x) = conv(W T, x).
    Same function at initialisation, but training then updates W T on the raw bands, so the inputs are no
    longer decorrelated during training (separates the starting point from the preconditioning)."""
    ADAPTERS["spectral-whiten"](model, n_bands, rgb, bands, calib)
    wrapper = first_layer_module(model)
    conv, t = wrapper.module, wrapper.t
    folded = torch.einsum("ocij,cn->onij", conv.weight.detach(), t.to(conv.weight.dtype))
    new = _clone_conv(conv, n_bands)
    with torch.no_grad():
        new.weight.copy_(folded)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    set_submodule(model, first_layer_name(model), new)


ADAPTERS["spectral-whiten-fold"] = _spectral_whiten_fold
NEEDS_CALIB.update({"spectral-whiten-fold", "spectral-whiten-rev", "spectral-whiten-rand0", "spectral-whiten-rand1",
                    "spectral-zca"})

# Functions name -> adapter (or None) for parametrised names; adapters_overnight registers one.
RESOLVERS: list = []


def get_adapter(name: str):
    if name in ADAPTERS:
        return ADAPTERS[name]
    for resolve in RESOLVERS:
        fn = resolve(name)
        if fn is not None:
            return fn
    raise KeyError(f"unknown adapter {name!r}; choose from {sorted(ADAPTERS)} or a parametrised name")


def adapt_model(model: nn.Module, adapter: str, n_bands: int, rgb: Sequence[int],
                bands: Sequence[str] | None = None, calib: dict | None = None) -> nn.Module:
    """Modify ``model`` in place so it accepts ``n_bands`` input channels.

    ``calib`` is needed only by the options in ``NEEDS_CALIB``. It holds unlabeled training
    images, z-scored and in the model's band order (``x``, on the CPU at native size), the raw
    per-band ``mean`` and ``std`` used to z-score them, the dataset's digital-number ``offset``
    and the model's ``img_size``.
    """
    fn = get_adapter(adapter)
    if len(rgb) != 3:
        raise ValueError("rgb must give the positions of the R, G, B bands")
    fn(model, n_bands, list(rgb), None if bands is None else list(bands), calib)
    return model


def first_layer_parameters(model: nn.Module):
    """Parameters of the (possibly wrapped) first layer, for the warmup stage."""
    return list(first_layer_module(model).parameters())
