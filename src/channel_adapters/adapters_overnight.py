"""Options for the overnight study (2026-11-27), resolved from parametrised names.

Pseudo-colour view. At initialisation timm's tiling equals the original RGB layer
applied to three pseudo-colour channels, channel c being 3/N times the sum of the
bands at positions congruent to c mod 3 (see ``tiling_blend``). So tiling is one
fixed 1x1 spectral blend in front of an untouched network. The options here vary
that blend (fixed or learned), correct RGB per pixel, or add a branch for the
extra bands.

Names
-----
blend-<spec>             a fixed (untrained) 3-channel blend before the original layer
pseudo-rgb-init-<spec>   the same blend as a trainable 1x1 convolution
grouptile-<code>         first layer whose band b gets kernel c(b) / |group c(b)| (trained like timm)
mlp-w<W>-d<D>[-k3]       RGB + a zero-initialised per-pixel MLP of all bands (Caleb's adapter);
                         k3: 3x3 instead of 1x1 convolutions
split-stem-extra         split-stem whose RGB convolution stays frozen in the frozen protocols
split-mlp                split-stem with a per-pixel MLP correction on its RGB input
split-tile-a<alpha>      split-stem whose extra branch starts at alpha x timm's tiled kernels
split-rand<s>            split-stem whose extra branch starts at random kernels, std s x the RGB kernels'
split-gate               split-stem whose extra branch starts at timm's tiled kernels behind a scalar gate at 0

<spec> is one of: rgb, tile, tile-z, pca, pcaw, lda, rand<k>, group:<code> (a digit 0/1/2 per
band: the pseudo-colour channel R/G/B it goes to), phys-<perm> (visible, red edge + NIR, SWIR
groups to the channels in the order given by the three-letter perm of 'vns'), natural, cir
(NIR-R-G), swirc (SWIR2-NIR-R), agri (SWIR1-NIR-B), rededge, idx (NDVI, NDWI, NBR).
"""

from __future__ import annotations

import itertools
import re
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .adapters import (RESOLVERS, SplitStem, _clone_conv, repeat_rescale, S2_WAVELENGTH_NM)
from .models import first_layer_module, first_layer_name, set_submodule

PHYS_GROUPS = {  # physically motivated groups of Sentinel-2 bands
    "v": ("B01", "B02", "B03", "B04"),                 # visible (with coastal aerosol)
    "n": ("B05", "B06", "B07", "B08", "B8A", "B09"),   # red edge and near infrared (with water vapour)
    "s": ("B10", "B11", "B12"),                        # shortwave infrared (with cirrus)
}
COMPOSITES3 = {
    "natural": ("B04", "B03", "B02"),
    "cir": ("B08", "B04", "B03"),
    "swirc": ("B12", "B8A", "B04"),
    "agri": ("B11", "B08", "B02"),
    "rededge": ("B07", "B06", "B05"),
}
INDEX_PAIRS = {"NDVI": ("B08", "B04"), "NDWI": ("B03", "B08"), "NBR": ("B08", "B12")}


# ----------------------------------------------------------------------------
# the identity: timm's tiling is a 1x1 blend in front of the RGB layer
# ----------------------------------------------------------------------------
def tiling_blend(n_bands: int) -> torch.Tensor:
    """(3, N) matrix P with P[c, b] = 3/N if b = c mod 3, so that
    conv(W_tiled, x) == conv(W_rgb, P x) for every input x."""
    p = torch.zeros(3, n_bands)
    for b in range(n_bands):
        p[b % 3, b] = 3 / n_bands
    return p


def group_blend(code: str) -> torch.Tensor:
    """(3, N) mean-of-group blend from a code string with one digit (channel) per band."""
    n = len(code)
    p = torch.zeros(3, n)
    for c in range(3):
        members = [b for b in range(n) if int(code[b]) == c]
        if not members:
            raise ValueError(f"grouping {code!r} leaves channel {c} empty")
        for b in members:
            p[c, b] = 1 / len(members)
    return p


def tiling_code(n_bands: int) -> str:
    return "".join(str(b % 3) for b in range(n_bands))


# ----------------------------------------------------------------------------
# blends
# ----------------------------------------------------------------------------
def _pixels(calib, n_bands: int, per_image: int = 64, seed: int = 0) -> torch.Tensor:
    x = calib["x"]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, x.shape[2] * x.shape[3], (x.shape[0], per_image), generator=g)
    flat = x.flatten(2)                                       # (n, N, HW)
    return torch.gather(flat, 2, idx[:, None, :].expand(-1, n_bands, -1)).permute(0, 2, 1).reshape(-1, n_bands)


def _unit_rows(p: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
    """Scale each row of P so its output has unit variance on the pixels."""
    sd = (px.double() @ p.double().T).std(0).clamp_min(1e-8)
    return (p.double() / sd[:, None]).float()


def _align_signs(p: torch.Tensor, rgb: Sequence[int]) -> torch.Tensor:
    """Flip each row so it correlates positively with the band it stands in for (R, G, B)."""
    for c, b in enumerate(rgb):
        if p[c, b] < 0:
            p[c] = -p[c]
    return p


def blend_matrix(spec: str, n_bands: int, rgb: Sequence[int], bands: Sequence[str] | None, calib) -> torch.Tensor:
    if spec == "rgb":
        p = torch.zeros(3, n_bands)
        for c, b in enumerate(rgb):
            p[c, b] = 1.0
        return p
    if spec == "tile":
        return tiling_blend(n_bands)
    if spec == "tile-z":
        return _unit_rows(tiling_blend(n_bands), _pixels(calib, n_bands))
    if spec.startswith("group:"):
        return group_blend(spec.split(":", 1)[1])
    if spec.startswith("groupz:"):
        return _unit_rows(group_blend(spec.split(":", 1)[1]), _pixels(calib, n_bands))
    if spec.startswith("phys-"):
        perm = spec.split("-", 1)[1]
        assert sorted(perm) == ["n", "s", "v"], spec
        code = ["0"] * n_bands
        for c, g in enumerate(perm):
            for b in PHYS_GROUPS[g]:
                if b in bands:
                    code[bands.index(b)] = str(c)
        return group_blend("".join(code))
    if spec.startswith("sel:"):                      # sel:i-j-k, bands i, j, k (positions) shown as R, G, B
        p = torch.zeros(3, n_bands)
        for c, b in enumerate(int(v) for v in spec[4:].split("-")):
            p[c, b] = 1.0
        return p
    if spec in COMPOSITES3:
        p = torch.zeros(3, n_bands)
        for c, b in enumerate(COMPOSITES3[spec]):
            p[c, bands.index(b)] = 1.0
        return p
    px = _pixels(calib, n_bands)
    if spec in ("pca", "pcaw"):
        cov = torch.cov(px.double().T)
        evals, evecs = torch.linalg.eigh(cov)
        top = evecs[:, evals.argsort(descending=True)[:3]].T.float()           # (3, N)
        p = _align_signs(top.clone(), rgb)
        if spec == "pcaw":
            return _unit_rows(p, px)
        # keep the variance ratios of the components, total variance 3 (like three z-scored bands)
        var = (px.double() @ p.double().T).var(0)
        return (p.double() * torch.sqrt(3 / var.sum())).float()
    if spec == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        lx, ly = calib["labeled_x"], calib["labeled_y"]
        g = torch.Generator().manual_seed(0)
        idx = torch.randint(0, lx.shape[2] * lx.shape[3], (lx.shape[0], 32), generator=g)
        pix = torch.gather(lx.flatten(2), 2, idx[:, None, :].expand(-1, n_bands, -1)).permute(0, 2, 1).reshape(-1, n_bands)
        lab = ly[:, None].expand(-1, 32).reshape(-1)
        lda = LinearDiscriminantAnalysis(n_components=3, solver="eigen", shrinkage="auto").fit(pix.numpy(), lab.numpy())
        p = torch.as_tensor(lda.scalings_[:, :3].T, dtype=torch.float32)
        return _unit_rows(_align_signs(p, rgb), px)
    m = re.fullmatch(r"rand(\d+)", spec)
    if m:
        g = torch.Generator().manual_seed(int(m.group(1)))
        return _unit_rows(torch.randn(3, n_bands, generator=g), px)
    raise KeyError(f"unknown blend {spec!r}")


class Blend(nn.Module):
    """original(P x): a 3-channel spectral blend, fixed (buffer) or trainable (1x1 conv)."""

    def __init__(self, original: nn.Module, p: torch.Tensor, trainable: bool):
        super().__init__()
        self.original = original
        self.trainable = trainable
        if trainable:
            self.p = nn.Parameter(p.clone())
        else:
            self.register_buffer("p", p.clone())

    def forward(self, x):
        return self.original(torch.einsum("cn,bnhw->bchw", self.p.to(x.dtype), x))

    def adapter_parameters(self):
        return [self.p] if self.trainable else []


class IndexBlend(nn.Module):
    """original(z-scored NDVI, NDWI, NBR): spectral indices as the three channels."""

    def __init__(self, original, a_idx, b_idx, mean, std, offset, idx_mean, idx_std):
        super().__init__()
        self.original = original
        self.register_buffer("a_idx", torch.as_tensor(a_idx))
        self.register_buffer("b_idx", torch.as_tensor(b_idx))
        for name, v in (("mean", mean), ("std", std), ("idx_mean", idx_mean), ("idx_std", idx_std)):
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32)[None, :, None, None])
        self.offset = float(offset)

    @staticmethod
    def nd(x, a_idx, b_idx, mean, std, offset):
        refl = (x.float() * std + mean - offset).clamp_min(1.0)
        a, b = refl[:, a_idx], refl[:, b_idx]
        return (a - b) / (a + b)

    def forward(self, x):
        z = (IndexBlend.nd(x, self.a_idx, self.b_idx, self.mean, self.std, self.offset) - self.idx_mean) / self.idx_std
        return self.original(z.to(x.dtype))

    def adapter_parameters(self):
        return []


def _index_blend(model, n_bands, rgb, bands, calib):
    a_idx = [bands.index(a) for a, _ in INDEX_PAIRS.values()]
    b_idx = [bands.index(b) for _, b in INDEX_PAIRS.values()]
    mean = torch.as_tensor(calib["mean"], dtype=torch.float32)[None, :, None, None]
    std = torch.as_tensor(calib["std"], dtype=torch.float32)[None, :, None, None]
    nd = IndexBlend.nd(calib["x"][:512], a_idx, b_idx, mean, std, calib["offset"])
    old = first_layer_module(model)
    set_submodule(model, first_layer_name(model), IndexBlend(old, a_idx, b_idx, calib["mean"], calib["std"],
                                                             calib["offset"], nd.mean((0, 2, 3)),
                                                             nd.std((0, 2, 3)).clamp_min(1e-6)))


def _blend(spec: str, trainable: bool):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        if spec == "idx":
            if trainable:
                raise ValueError("idx is a fixed blend")
            return _index_blend(model, n_bands, rgb, bands, calib)
        p = blend_matrix(spec, n_bands, rgb, bands, calib)
        old = first_layer_module(model)
        set_submodule(model, first_layer_name(model), Blend(old, p, trainable))
    return adapter


def _grouptile(code: str):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        old = first_layer_module(model)
        p = group_blend(code)                                  # (3, N)
        w = torch.einsum("ocij,cn->onij", old.weight.detach(), p)
        new = _clone_conv(old, n_bands)
        with torch.no_grad():
            new.weight.copy_(w)
            if old.bias is not None:
                new.bias.copy_(old.bias)
        set_submodule(model, first_layer_name(model), new)
    return adapter


# ----------------------------------------------------------------------------
# per-pixel MLP (Caleb): RGB + delta(all bands), delta zero at the start
# ----------------------------------------------------------------------------
def _delta_net(n_in: int, width: int, depth: int, k: int) -> nn.Sequential:
    pad = k // 2
    layers, c = [], n_in
    for _ in range(depth):
        layers += [nn.Conv2d(c, width, k, padding=pad), nn.GELU()]
        c = width
    last = nn.Conv2d(c, 3, k, padding=pad)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class PixelMLP(nn.Module):
    def __init__(self, original: nn.Module, n_bands: int, rgb: Sequence[int], width: int, depth: int, k: int = 1):
        super().__init__()
        self.original = original
        self.register_buffer("rgb_idx", torch.as_tensor(list(rgb), dtype=torch.long))
        self.delta = _delta_net(n_bands, width, depth, k)

    def forward(self, x):
        return self.original(x[:, self.rgb_idx] + self.delta(x))

    def adapter_parameters(self):
        return list(self.delta.parameters())


def _mlp(width: int, depth: int, k: int):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        old = first_layer_module(model)
        set_submodule(model, first_layer_name(model), PixelMLP(old, n_bands, rgb, width, depth, k))
    return adapter


# ----------------------------------------------------------------------------
# split-stem variants
# ----------------------------------------------------------------------------
class SplitStemExtra(SplitStem):
    """split-stem; in the frozen protocols only the extra branch is trained (Caleb's 'separate conv')."""

    def adapter_parameters(self):
        return list(self.extra.parameters())


class SplitMLP(SplitStem):
    """split-stem whose RGB input is corrected by a zero-initialised per-pixel MLP of all bands."""

    def __init__(self, original, n_bands, rgb, width=32, depth=1):
        super().__init__(original, n_bands, rgb)
        self.delta = _delta_net(n_bands, width, depth, 1)

    def forward(self, x):
        out = self.original(x[:, self.rgb_idx] + self.delta(x))
        if self.other_idx.numel() > 0:
            out = out + self.extra(x[:, self.other_idx])
        return out


class SplitGate(SplitStem):
    def __init__(self, original, n_bands, rgb):
        super().__init__(original, n_bands, rgb)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        out = self.original(x[:, self.rgb_idx])
        if self.other_idx.numel() > 0:
            out = out + self.gate.to(x.dtype) * self.extra(x[:, self.other_idx])
        return out


def _split_variant(kind: str, value: float = 0.0):
    def adapter(model, n_bands, rgb, bands=None, calib=None):
        old = first_layer_module(model)
        w = old.weight.detach()
        if kind == "extra":
            stem = SplitStemExtra(old, n_bands, rgb)
        elif kind == "mlp":
            stem = SplitMLP(old, n_bands, rgb)
        elif kind == "gate":
            stem = SplitGate(old, n_bands, rgb)
        else:
            stem = SplitStem(old, n_bands, rgb)
        others = stem.other_idx.tolist()
        with torch.no_grad():
            if kind in ("tile", "gate"):
                alpha = 1.0 if kind == "gate" else value
                stem.extra.weight.copy_(alpha * repeat_rescale(w, n_bands)[:, others])
            elif kind == "rand":
                g = torch.Generator().manual_seed(0)
                stem.extra.weight.copy_(torch.randn(stem.extra.weight.shape, generator=g) * value * w.std())
        set_submodule(model, first_layer_name(model), stem)
    return adapter


# ----------------------------------------------------------------------------
# ViT: the extra bands as extra tokens
# ----------------------------------------------------------------------------
class ExtraTokens(nn.Module):
    """ViT patch projection that emits the RGB tokens and, beside them, tokens from a zero-initialised
    patch embedding of the other bands. The two (B, D, h, w) maps are joined along the width, so the
    patch embedding flattens them into 2hw tokens; ``extend_pos_embed`` gives the new tokens position
    embeddings that start as a copy of the patch grid's and are learned."""

    def __init__(self, original: nn.Conv2d, n_bands: int, rgb: Sequence[int]):
        super().__init__()
        others = [i for i in range(n_bands) if i not in set(rgb)]
        self.register_buffer("rgb_idx", torch.as_tensor(list(rgb), dtype=torch.long))
        self.register_buffer("other_idx", torch.as_tensor(others, dtype=torch.long))
        self.original = original
        self.extra = _clone_conv(original, len(others), bias=False)
        with torch.no_grad():
            self.extra.weight.zero_()
        self._pos = []                     # the model's position embedding, set by extend_pos_embed

    def forward(self, x):
        return torch.cat([self.original(x[:, self.rgb_idx]), self.extra(x[:, self.other_idx])], dim=-1)

    def adapter_parameters(self):
        return list(self.extra.parameters()) + self._pos


def _extra_tokens(model, n_bands, rgb, bands=None, calib=None):
    if not hasattr(model, "pos_embed") or getattr(model, "dynamic_img_size", False):
        raise ValueError("vit-extra-tokens needs a ViT with a fixed position embedding")
    old = first_layer_module(model)
    stem = ExtraTokens(old, n_bands, rgb)
    set_submodule(model, first_layer_name(model), stem)
    h, w = model.patch_embed.grid_size
    pe = model.pos_embed.detach()
    n_prefix = pe.shape[1] - h * w
    grid = pe[:, n_prefix:].reshape(1, h, w, -1)
    new_grid = torch.cat([grid, grid.clone()], dim=2).reshape(1, 2 * h * w, -1)    # rows: [RGB row i, extra row i]
    model.pos_embed = nn.Parameter(torch.cat([pe[:, :n_prefix], new_grid], dim=1))
    model.patch_embed.grid_size = (h, 2 * w)
    model.patch_embed.num_patches = 2 * h * w
    stem._pos.append(model.pos_embed)


# ----------------------------------------------------------------------------
# ResNet: two-stream late fusion
# ----------------------------------------------------------------------------
class LateFusionStem(nn.Module):
    """RGB through the original first layer; the other bands through a small CNN (GroupNorm, so it
    trains with the rest in eval mode) whose pooled features are kept for FusionPool."""

    def __init__(self, original: nn.Conv2d, n_bands: int, rgb: Sequence[int], width: int = 256):
        super().__init__()
        others = [i for i in range(n_bands) if i not in set(rgb)]
        self.register_buffer("rgb_idx", torch.as_tensor(list(rgb), dtype=torch.long))
        self.register_buffer("other_idx", torch.as_tensor(others, dtype=torch.long))
        self.original = original
        layers, c = [], len(others)
        for w in (32, 64, 128, width):
            layers += [nn.Conv2d(c, w, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, w), nn.ReLU(inplace=True)]
            c = w
        self.side = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.width = width
        self._cache = None

    def forward(self, x):
        self._cache = self.side(x[:, self.other_idx])
        return self.original(x[:, self.rgb_idx])

    def adapter_parameters(self):
        return list(self.side.parameters())


class FusionPool(nn.Module):
    def __init__(self, pool: nn.Module, stem: LateFusionStem):
        super().__init__()
        self.pool = pool
        self._stem = [stem]          # a plain list, so the stem is not registered twice

    def forward(self, x):
        return torch.cat([self.pool(x), self._stem[0]._cache.to(x.dtype)], dim=1)


def _late_fusion(model, n_bands, rgb, bands=None, calib=None):
    if not hasattr(model, "fc") or not hasattr(model, "global_pool"):
        raise ValueError("late-fusion is implemented for ResNets")
    old = first_layer_module(model)
    stem = LateFusionStem(old, n_bands, rgb)
    set_submodule(model, first_layer_name(model), stem)
    model.global_pool = FusionPool(model.global_pool, stem)
    fc = model.fc
    new_fc = nn.Linear(fc.in_features + stem.width, fc.out_features)
    with torch.no_grad():
        new_fc.weight.zero_()
        new_fc.weight[:, :fc.in_features] = fc.weight
        new_fc.bias.copy_(fc.bias)
    model.fc = new_fc
    model.num_features = fc.in_features + stem.width


# ----------------------------------------------------------------------------
# resolver
# ----------------------------------------------------------------------------
def resolve(name: str):
    if name.startswith("blend-"):
        return _blend(name[len("blend-"):], trainable=False)
    if name.startswith("pseudo-rgb-init-"):
        return _blend(name[len("pseudo-rgb-init-"):], trainable=True)
    if name.startswith("grouptile-"):
        return _grouptile(name[len("grouptile-"):])
    m = re.fullmatch(r"mlp-w(\d+)-d(\d+)(-k3)?", name)
    if m:
        return _mlp(int(m.group(1)), int(m.group(2)), 3 if m.group(3) else 1)
    if name == "late-fusion":
        return _late_fusion
    if name == "vit-extra-tokens":
        return _extra_tokens
    if name == "split-stem-extra":
        return _split_variant("extra")
    if name == "split-mlp":
        return _split_variant("mlp")
    if name == "split-gate":
        return _split_variant("gate")
    m = re.fullmatch(r"split-tile-a([0-9.]+)", name)
    if m:
        return _split_variant("tile", float(m.group(1)))
    m = re.fullmatch(r"split-rand([0-9.]+)", name)
    if m:
        return _split_variant("rand", float(m.group(1)))
    return None


RESOLVERS.append(resolve)


def adapter_parameters(model: nn.Module) -> list:
    """What the frozen protocols train: the module's own choice, else the whole first layer."""
    stem = first_layer_module(model)
    if hasattr(stem, "adapter_parameters"):
        return list(stem.adapter_parameters())
    return list(stem.parameters())


# ----------------------------------------------------------------------------
# round 3: several composites through one shared backbone, trained
# ----------------------------------------------------------------------------
class ViewStack(nn.Module):
    """K 1x1 projections N -> 3 (one per view), fixed (buffers) or learned (parameters)."""

    def __init__(self, mats: Sequence[torch.Tensor], learned: bool):
        super().__init__()
        self.learned = learned
        stacked = torch.stack([m.float() for m in mats])            # (K, 3, N)
        if learned:
            self.p = nn.Parameter(stacked)
        else:
            self.register_buffer("p", stacked)

    def views(self, x):
        """(B, N, H, W) -> (K*B, 3, H, W), views stacked along the batch."""
        v = torch.einsum("kcn,bnhw->kbchw", self.p.to(x.dtype), x)
        return v.reshape(-1, *v.shape[2:])

    def adapter_parameters(self):
        return [self.p] if self.learned else []


class MultiViewNet(nn.Module):
    """The RGB-pretrained backbone on K composites of the same image; pooled embeddings concatenated (or
    averaged) and classified by one linear head. Costs K forward passes per image."""

    def __init__(self, backbone: nn.Module, stack: ViewStack, num_classes: int, agg: str):
        super().__init__()
        self.backbone = backbone
        self.views = stack
        self.agg = agg
        k = stack.p.shape[0]
        dim = backbone.num_features
        self.k = k
        self.num_features = dim * k if agg == "concat" else dim
        self.head = nn.Linear(self.num_features, num_classes)
        self.pretrained_cfg = {"first_conv": "views"}

    def forward_features(self, x):
        b = x.shape[0]
        f = self.backbone.forward_head(self.backbone.forward_features(self.views.views(x)), pre_logits=True)
        f = f.reshape(self.k, b, -1)
        return f.permute(1, 0, 2).reshape(b, -1) if self.agg == "concat" else f.mean(0)

    def forward_head(self, f, pre_logits: bool = False):
        return f if pre_logits else self.head(f)

    def forward(self, x):
        return self.head(self.forward_features(x))

    def get_classifier(self):
        return self.head


def build_multiview(name: str, backbone: nn.Module, n_bands: int, rgb, bands, num_classes: int) -> MultiViewNet:
    """mv-<concat|mean>-<fixed|learned>[-<composite>+<composite>...] (default natural+cir+swirc+agri)."""
    parts = name.split("-", 3)
    agg, kind = parts[1], parts[2]
    comps = parts[3].split("+") if len(parts) > 3 else ["natural", "cir", "swirc", "agri"]
    mats = [blend_matrix(c, n_bands, rgb, bands, None) for c in comps]
    backbone.reset_classifier(0)
    return MultiViewNet(backbone, ViewStack(mats, learned=(kind == "learned")), num_classes, agg)
