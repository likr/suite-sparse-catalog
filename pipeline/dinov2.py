"""Pure PyTorch DINOv2 ViT-S/14 model, weight loader, and D4-invariant extractor."""

from __future__ import annotations

import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DINOV2_VITS14_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
)
USER_AGENT = "Mozilla/5.0"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INPUT_SIZE = 224


class PatchEmbed(nn.Module):
    """2D image to patch embedding."""

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        in_chans: int = 3,
        embed_dim: int = 384,
    ) -> None:
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )
        self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class Attention(nn.Module):
    """Multi-head self-attention matching DINOv2 checkpoint keys."""

    def __init__(self, dim: int, num_heads: int = 6) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, channels)
        return self.proj(attn_out)


class LayerScale(nn.Module):
    """Residual LayerScale module matching DINOv2 `ls1.gamma` / `ls2.gamma`."""

    def __init__(self, dim: int, init_values: float = 1.0) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    """Two-layer GELU MLP matching DINOv2 `mlp.fc1` / `mlp.fc2`."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
    ) -> None:
        super().__init__()
        hidden = hidden_features or in_features
        out = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Transformer block matching DINOv2 `blocks.<i>.*` keys."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        init_values: float = 1.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim, init_values=init_values)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), out_features=dim)
        self.ls2 = LayerScale(dim, init_values=init_values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoV2ViTS14(nn.Module):
    """Pure PyTorch DINOv2 ViT-S/14 compatible with `strict=True` official weights."""

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        in_chans: int = 3,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        init_values: float = 1.0,
        register_tokens: int = 0,
        interpolate_offset: float = 0.1,
    ) -> None:
        super().__init__()
        if register_tokens != 0:
            raise ValueError(f"Only register_tokens=0 is supported, got {register_tokens}")
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_tokens = 1
        self.register_tokens_count = register_tokens
        self.interpolate_offset = interpolate_offset

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=init_values,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        n_pos = self.pos_embed.shape[1] - 1
        if npatch == n_pos and w == h:
            return self.pos_embed

        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        m = int(math.sqrt(n_pos))
        if n_pos != m * m:
            raise RuntimeError(f"Expected square positional grid, got {n_pos} patches")

        patch_grid = patch_pos_embed.reshape(1, m, m, dim).permute(0, 3, 1, 2).contiguous()
        if self.interpolate_offset:
            sx = float(w0 + self.interpolate_offset) / m
            sy = float(h0 + self.interpolate_offset) / m
            interp = F.interpolate(
                patch_grid,
                scale_factor=(sx, sy),
                mode="bicubic",
                antialias=False,
            )
        else:
            interp = F.interpolate(
                patch_grid,
                size=(w0, h0),
                mode="bicubic",
                antialias=False,
            )

        if (w0, h0) != interp.shape[-2:]:
            raise RuntimeError(
                f"Interpolated pos_embed shape mismatch: expected {(w0, h0)}, got {interp.shape[-2:]}"
            )
        patch_pos_embed = interp.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _channels, w, h = x.shape
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.interpolate_pos_encoding(x, w, h)
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prepare_tokens(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward_cls(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B, 384)` post-LayerNorm CLS tokens before L2 normalization."""
        return self.forward_features(x)[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_cls(x)


def get_mps_device() -> torch.device:
    """Return Apple Silicon MPS device, failing fast if unavailable."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple Silicon MPS backend is required but unavailable")
    return torch.device("mps")


def download_dinov2_weights(
    weights_path: Path,
    url: str = DINOV2_VITS14_URL,
    timeout_s: float = 180.0,
) -> Path:
    """Download DINOv2 ViT-S/14 weights atomically if missing."""
    weights_path = Path(weights_path)
    if weights_path.exists() and weights_path.stat().st_size > 0:
        return weights_path

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = weights_path.with_name(f".{weights_path.name}.{os.getpid()}.tmp")
    last_exc: Exception | None = None

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp_path, "wb") as fp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fp.write(chunk)
            if tmp_path.stat().st_size == 0:
                raise RuntimeError("Downloaded DINOv2 checkpoint is empty")
            os.replace(tmp_path, weights_path)
            return weights_path
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(2.0 ** attempt)

    raise RuntimeError(f"Failed to download DINOv2 weights from {url}: {last_exc}")


def load_dinov2_vits14(weights_path: Path, device: torch.device) -> DinoV2ViTS14:
    """Load `DinoV2ViTS14` with `strict=True`, move to `device`, and set `eval()`."""
    weights_path = download_dinov2_weights(Path(weights_path))
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = DinoV2ViTS14(
        img_size=518,
        patch_size=14,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        init_values=1.0,
        register_tokens=0,
        interpolate_offset=0.1,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def preprocess_image_to_tensor(
    image: Image.Image | Path,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> torch.Tensor:
    """Convert an image (or path) to a `(3, input_size, input_size)` float32 normalized tensor."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            rgb = opened.convert("RGB")
    else:
        rgb = image.convert("RGB")

    if rgb.size != (input_size, input_size):
        rgb = rgb.resize((input_size, input_size), Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def build_d4_batch(tensor_chw: torch.Tensor) -> torch.Tensor:
    """Expand `(3, H, W)` tensor into 8 dihedral `D4` symmetries `(8, 3, H, W)`."""
    if tensor_chw.ndim != 3 or tensor_chw.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) tensor, got {tuple(tensor_chw.shape)}")
    views: list[torch.Tensor] = []
    for k in range(4):
        rot = torch.rot90(tensor_chw, k=k, dims=(-2, -1))
        views.append(rot)
        views.append(torch.flip(rot, dims=(-1,)))
    return torch.stack(views, dim=0)


def extract_d4_embedding(
    model: DinoV2ViTS14,
    image: Image.Image | Path,
    device: torch.device,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> np.ndarray:
    """Compute a 384-d L2-normalized D4-invariant embedding as `float32` numpy array."""
    tensor = preprocess_image_to_tensor(image, input_size=input_size)
    batch = build_d4_batch(tensor).to(device)
    with torch.inference_mode():
        feats = model.forward_cls(batch)
        feats = F.normalize(feats.float(), p=2, dim=-1)
        emb = F.normalize(feats.mean(dim=0), p=2, dim=-1)
    out = emb.detach().cpu().numpy().astype(np.float32, copy=False)
    if out.shape != (384,) or not np.all(np.isfinite(out)):
        raise RuntimeError(f"Invalid DINOv2 embedding shape/finiteness: {out.shape}")
    return out


def extract_d4_embeddings_batch(
    model: DinoV2ViTS14,
    image_paths: Sequence[Path],
    device: torch.device,
    input_size: int = DEFAULT_INPUT_SIZE,
    images_per_batch: int = 4,
) -> np.ndarray:
    """Extract `(N, 384)` float32 D4-invariant embeddings for a sequence of images."""
    if not image_paths:
        return np.empty((0, 384), dtype=np.float32)

    results: list[np.ndarray] = []
    step = max(1, int(images_per_batch))
    for start in range(0, len(image_paths), step):
        chunk = image_paths[start : start + step]
        d4_batches = [
            build_d4_batch(preprocess_image_to_tensor(path, input_size=input_size))
            for path in chunk
        ]
        packed = torch.cat(d4_batches, dim=0).to(device)
        with torch.inference_mode():
            feats = model.forward_cls(packed)
            feats = F.normalize(feats.float(), p=2, dim=-1)
            feats = feats.view(len(chunk), 8, 384)
            embs = F.normalize(feats.mean(dim=1), p=2, dim=-1)
        chunk_np = embs.detach().cpu().numpy().astype(np.float32, copy=False)
        if chunk_np.shape != (len(chunk), 384) or not np.all(np.isfinite(chunk_np)):
            raise RuntimeError(f"Invalid batched DINOv2 embedding output: {chunk_np.shape}")
        results.append(chunk_np)

    return np.vstack(results)
