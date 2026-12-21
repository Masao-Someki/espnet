# Copyright 2022-2023 Xiaomi Corp. (authors: Daniel Povey, Zengwei Yao)
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Zipformer encoder definition.

A pure-PyTorch, non-streaming port of the Zipformer2 encoder of icefall
(https://github.com/k2-fsa/icefall, ``egs/librispeech/ASR/zipformer``; Apache-2.0,
ported from commit bd32d39), following "Zipformer: A faster and better encoder for
automatic speech recognition" (Yao et al., ICLR 2024).

Differences from the icefall implementation (they do not change the forward
computation of the evaluation graph):

* No ``k2``/``icefall`` dependency; ``SwooshL``/``SwooshR`` are plain PyTorch.
* ``Balancer``, ``Whiten`` and the ``limit_param_value`` hooks, which only alter
  gradients and add no forward computation, are omitted.
* ``ScheduledFloat`` schedules, which depend on the global batch count, are
  replaced by their final (end of warm-up) values.
* Causal / chunked streaming is not supported.
* icefall trains with ScaledAdam; here the optimizer is chosen by the recipe.
"""

import math
import random
from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from typeguard import typechecked

from espnet2.asr.encoder.abs_encoder import AbsEncoder
from espnet2.legacy.nets.pytorch_backend.nets_utils import make_pad_mask


class SwooshL(nn.Module):
    """Swoosh-L activation: ``log(1 + exp(x - 4)) - 0.08 x - 0.035``."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return torch.nn.functional.softplus(x - 4.0) - 0.08 * x - 0.035


class SwooshR(nn.Module):
    """Swoosh-R activation: ``log(1 + exp(x - 1)) - 0.08 x - 0.313261687``."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply the activation."""
        return torch.nn.functional.softplus(x - 1.0) - 0.08 * x - 0.313261687


class BiasNorm(nn.Module):
    """LayerNorm replacement with a learned bias used only for the scale."""

    def __init__(self, num_channels: int, log_scale: float = 1.0):
        """Initialize BiasNorm over the last dimension."""
        super().__init__()
        self.num_channels = num_channels
        self.log_scale = nn.Parameter(torch.tensor(log_scale))
        self.bias = nn.Parameter(torch.empty(num_channels).normal_(mean=0, std=1e-4))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``x`` of shape (..., num_channels)."""
        scales = (
            torch.mean((x - self.bias) ** 2, dim=-1, keepdim=True) ** -0.5
        ) * self.log_scale.clamp(-1.5, 1.5).exp()
        return x * scales


class ScaleGrad(nn.Module):
    """Identity in the forward pass; scales the gradient by ``alpha``."""

    def __init__(self, alpha: float):
        """Store the gradient scale."""
        super().__init__()
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        """Apply the gradient scaling."""
        if not self.training or not x.requires_grad:
            return x
        return x * self.alpha + x.detach() * (1.0 - self.alpha)


class SharedDimDropout(nn.Module):
    """Dropout whose mask is shared along ``shared_dim``."""

    def __init__(self, p: float, shared_dim: int):
        """Store the drop rate and shared dimension."""
        super().__init__()
        self.p = p
        self.shared_dim = shared_dim

    def forward(self, x: Tensor) -> Tensor:
        """Apply the dropout."""
        if not self.training or self.p == 0.0:
            return x
        shape = list(x.shape)
        shape[self.shared_dim] = 1
        mask = (torch.rand(*shape, device=x.device) > self.p).to(x.dtype)
        return x * mask / (1.0 - self.p)


def scaled_linear(
    in_features: int, out_features: int, bias: bool = True, initial_scale: float = 1.0
) -> nn.Linear:
    """Create an ``nn.Linear`` with scaled-down initial parameters."""
    layer = nn.Linear(in_features, out_features, bias=bias)
    with torch.no_grad():
        layer.weight[:] *= initial_scale
        if layer.bias is not None:
            nn.init.uniform_(layer.bias, -0.1 * initial_scale, 0.1 * initial_scale)
    return layer


def convert_num_channels(x: Tensor, num_channels: int) -> Tensor:
    """Truncate or zero-pad the last dimension of ``x`` to ``num_channels``."""
    if num_channels <= x.shape[-1]:
        return x[..., :num_channels]
    shape = list(x.shape)
    shape[-1] = num_channels - shape[-1]
    return torch.cat((x, torch.zeros(shape, dtype=x.dtype, device=x.device)), dim=-1)


class ConvNeXt(nn.Module):
    """ConvNeXt block of the Zipformer convolutional front-end."""

    def __init__(
        self,
        channels: int,
        hidden_ratio: int = 3,
        kernel_size: Tuple[int, int] = (7, 7),
        layerdrop_rate: float = 0.015,
    ):
        """Initialize the block."""
        super().__init__()
        padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)
        hidden = channels * hidden_ratio
        self.layerdrop_rate = layerdrop_rate
        self.depthwise_conv = nn.Conv2d(
            channels, channels, kernel_size, padding=padding, groups=channels
        )
        self.pointwise_conv1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.activation = SwooshL()
        self.pointwise_conv2 = nn.Conv2d(hidden, channels, kernel_size=1)
        with torch.no_grad():
            self.pointwise_conv2.weight[:] *= 0.01
            nn.init.uniform_(self.pointwise_conv2.bias, -0.001, 0.001)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block to (N, C, T, F)."""
        bypass = x
        x = self.depthwise_conv(x)
        x = self.pointwise_conv1(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        if self.training and self.layerdrop_rate > 0.0:
            keep = torch.rand((x.shape[0], 1, 1, 1), device=x.device)
            x = x * (keep > self.layerdrop_rate).to(x.dtype)
        return bypass + x


class Conv2dSubsampling(nn.Module):
    """Convolutional 2D subsampling to 1/2 length: T' = (T - 7) // 2."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        layer1_channels: int = 8,
        layer2_channels: int = 32,
        layer3_channels: int = 128,
        dropout: float = 0.1,
    ):
        """Initialize the subsampling module."""
        super().__init__()
        if in_channels < 7:
            raise ValueError(f"input_size must be >= 7, got {in_channels}")
        self.conv = nn.Sequential(
            nn.Conv2d(1, layer1_channels, 3, padding=(0, 1)),
            ScaleGrad(0.2),
            SwooshR(),
            nn.Conv2d(layer1_channels, layer2_channels, 3, stride=2, padding=0),
            SwooshR(),
            nn.Conv2d(layer2_channels, layer3_channels, 3, stride=(1, 2)),
            SwooshR(),
        )
        self.convnext = ConvNeXt(layer3_channels, kernel_size=(7, 7))
        out_width = (((in_channels - 1) // 2) - 1) // 2
        self.out = nn.Linear(out_width * layer3_channels, out_channels)
        self.out_norm = BiasNorm(out_channels)
        self.dropout = SharedDimDropout(dropout, shared_dim=1)

    def forward(self, x: Tensor, x_lens: Tensor) -> Tuple[Tensor, Tensor]:
        """Subsample (N, T, idim) to (N, (T - 7) // 2, odim) with new lengths."""
        if x.size(1) < 9:
            raise ValueError(
                f"Zipformer needs at least 9 input frames, got {x.size(1)}"
            )
        x = self.convnext(self.conv(x.unsqueeze(1)))
        b, c, t, f = x.size()
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        x = self.dropout(self.out_norm(x))
        return x, torch.div(x_lens - 7, 2, rounding_mode="floor")


class BypassModule(nn.Module):
    """Learned per-channel interpolation between a module input and output."""

    def __init__(self, embed_dim: int, skip_rate: float = 0.0):
        """Initialize the bypass scale (0.5) and the training skip rate."""
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((embed_dim,), 0.5))
        self.skip_rate = skip_rate

    def forward(self, src_orig: Tensor, src: Tensor) -> Tensor:
        """Interpolate; ``src`` is (T, N, C)."""
        scale = self.bypass_scale
        if self.training:
            scale = scale.clamp(0.2, 1.0)
            if self.skip_rate != 0.0:
                scale = scale * (
                    torch.rand((src.shape[1], 1), device=src.device) > self.skip_rate
                )
        return src_orig + (src - src_orig) * scale


class SimpleDownsample(nn.Module):
    """Downsample time by a learned softmax-weighted average of neighbours."""

    def __init__(self, downsample: int):
        """Initialize the averaging weights."""
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(downsample))
        self.downsample = downsample

    def forward(self, src: Tensor) -> Tensor:
        """Downsample (T, N, C) to (ceil(T / ds), N, C)."""
        seq_len, batch, channels = src.shape
        ds = self.downsample
        d_len = (seq_len + ds - 1) // ds
        pad = d_len * ds - seq_len
        if pad > 0:
            src = torch.cat((src, src[-1:].expand(pad, batch, channels)), dim=0)
        src = src.reshape(d_len, ds, batch, channels)
        weights = self.bias.softmax(dim=0).unsqueeze(-1).unsqueeze(-1)
        return (src * weights).sum(dim=1)


class SimpleUpsample(nn.Module):
    """Upsample time by repeating each frame."""

    def __init__(self, upsample: int):
        """Store the factor."""
        super().__init__()
        self.upsample = upsample

    def forward(self, src: Tensor) -> Tensor:
        """Upsample (T, N, C) to (T * upsample, N, C)."""
        seq_len, batch, channels = src.shape
        src = src.unsqueeze(1).expand(seq_len, self.upsample, batch, channels)
        return src.reshape(seq_len * self.upsample, batch, channels)


class CompactRelPositionalEncoding(nn.Module):
    """Compact relative positional encoding with log-compressed distances."""

    def __init__(self, embed_dim: int, dropout_rate: float, max_len: int = 2000):
        """Initialize and pre-compute the table for ``max_len`` frames."""
        super().__init__()
        assert embed_dim % 2 == 0, embed_dim
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(dropout_rate)
        self.pe = None
        self._extend_pe(max_len, torch.device("cpu"), torch.float32)

    def _extend_pe(self, length: int, device, dtype) -> None:
        if self.pe is not None and self.pe.size(0) >= length * 2 - 1:
            self.pe = self.pe.to(dtype=dtype, device=device)
            return
        x = torch.arange(-(length - 1), length, device=device).float().unsqueeze(1)
        freqs = 1 + torch.arange(self.embed_dim // 2, device=device)
        comp = self.embed_dim**0.5
        x_compressed = comp * x.sign() * ((x.abs() + comp).log() - math.log(comp))
        length_scale = self.embed_dim / (2.0 * math.pi)
        x_atan = (x_compressed / length_scale).atan()
        pe = torch.zeros(x.shape[0], self.embed_dim, device=device)
        pe[:, 0::2] = (x_atan * freqs).cos()
        pe[:, 1::2] = (x_atan * freqs).sin()
        pe[:, -1] = 1.0
        self.pe = pe.to(dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Return the (1, 2T - 1, embed_dim) encoding for ``x`` of (T, N, C)."""
        self._extend_pe(x.size(0), x.device, x.dtype)
        centre = self.pe.size(0) // 2
        pos_emb = self.pe[centre - x.size(0) + 1 : centre + x.size(0)].unsqueeze(0)
        return self.dropout(pos_emb)


class RelPositionMultiheadAttentionWeights(nn.Module):
    """Attention weights with relative positional scores (shared by 2 attentions)."""

    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        dropout: float = 0.0,
    ):
        """Initialize the projections."""
        super().__init__()
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.pos_head_dim = pos_head_dim
        self.dropout = dropout
        in_proj_dim = (2 * query_head_dim + pos_head_dim) * num_heads
        self.in_proj = scaled_linear(
            embed_dim, in_proj_dim, initial_scale=query_head_dim**-0.25
        )
        self.linear_pos = scaled_linear(
            pos_dim, num_heads * pos_head_dim, bias=False, initial_scale=0.05
        )

    def forward(
        self,
        x: Tensor,
        pos_emb: Tensor,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return weights of shape (num_heads, N, T, T) for ``x`` of (T, N, C)."""
        x = self.in_proj(x)
        nh, qd, pd = self.num_heads, self.query_head_dim, self.pos_head_dim
        seq_len, batch, _ = x.shape
        q, k, p = (
            x[..., : nh * qd],
            x[..., nh * qd : 2 * nh * qd],
            x[..., 2 * nh * qd :],
        )
        q = q.reshape(seq_len, batch, nh, qd).permute(2, 1, 0, 3)
        p = p.reshape(seq_len, batch, nh, pd).permute(2, 1, 0, 3)
        k = k.reshape(seq_len, batch, nh, qd).permute(2, 1, 3, 0)
        scores = torch.matmul(q, k)

        pos = self.linear_pos(pos_emb)
        pos = pos.reshape(-1, 2 * seq_len - 1, nh, pd).permute(2, 0, 3, 1)
        pos_scores = torch.matmul(p, pos)  # (nh, N, T, 2T - 1)
        # Select the relative offsets (i - j) for every (i, j).
        pos_scores = pos_scores.as_strided(
            (nh, batch, seq_len, seq_len),
            (
                pos_scores.stride(0),
                pos_scores.stride(1),
                pos_scores.stride(2) - pos_scores.stride(3),
                pos_scores.stride(3),
            ),
            storage_offset=pos_scores.stride(3) * (seq_len - 1),
        )
        scores = scores + pos_scores
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.bool().unsqueeze(1), -1000)
        weights = scores.softmax(dim=-1)
        return nn.functional.dropout(weights, p=self.dropout, training=self.training)


class SelfAttention(nn.Module):
    """Value projection and output projection using shared attention weights."""

    def __init__(self, embed_dim: int, num_heads: int, value_head_dim: int):
        """Initialize the projections."""
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, num_heads * value_head_dim)
        self.out_proj = scaled_linear(
            num_heads * value_head_dim, embed_dim, initial_scale=0.05
        )

    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        """Apply attention; ``x`` is (T, N, C)."""
        seq_len, batch, _ = x.shape
        nh = attn_weights.shape[0]
        x = self.in_proj(x).reshape(seq_len, batch, nh, -1).permute(2, 1, 0, 3)
        x = torch.matmul(attn_weights, x)
        x = x.permute(2, 1, 0, 3).reshape(seq_len, batch, -1)
        return self.out_proj(x)


class FeedforwardModule(nn.Module):
    """Feed-forward module with SwooshL and shared-time dropout."""

    def __init__(self, embed_dim: int, feedforward_dim: int, dropout: float):
        """Initialize the projections."""
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, feedforward_dim)
        self.activation = SwooshL()
        self.dropout = SharedDimDropout(dropout, shared_dim=0)
        self.out_proj = scaled_linear(feedforward_dim, embed_dim, initial_scale=0.1)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the module to (T, N, C)."""
        return self.out_proj(self.dropout(self.activation(self.in_proj(x))))


class NonlinAttention(nn.Module):
    """Attention-pooled gated linear module."""

    def __init__(self, channels: int, hidden_channels: int):
        """Initialize the projections."""
        super().__init__()
        self.hidden_channels = hidden_channels
        self.in_proj = nn.Linear(channels, hidden_channels * 3)
        self.out_proj = scaled_linear(hidden_channels, channels, initial_scale=0.05)

    def forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        """Apply the module; ``attn_weights`` has shape (num_heads, N, T, T)."""
        x = self.in_proj(x)
        seq_len, batch, _ = x.shape
        s, x, y = x.chunk(3, dim=2)
        x = x * torch.tanh(s)
        nh = attn_weights.shape[0]
        x = x.reshape(seq_len, batch, nh, -1).permute(2, 1, 0, 3)
        x = torch.matmul(attn_weights, x)
        x = x.permute(2, 1, 0, 3).reshape(seq_len, batch, -1)
        return self.out_proj(x * y)


class ConvolutionModule(nn.Module):
    """Convolution module with gating and a depthwise convolution."""

    def __init__(self, channels: int, kernel_size: int):
        """Initialize; ``kernel_size`` must be odd."""
        super().__init__()
        assert kernel_size % 2 == 1, kernel_size
        self.in_proj = nn.Linear(channels, 2 * channels)
        self.depthwise_conv = nn.Conv1d(
            channels, channels, kernel_size, padding=kernel_size // 2, groups=channels
        )
        self.activation = SwooshR()
        self.out_proj = scaled_linear(channels, channels, initial_scale=0.05)

    def forward(self, x: Tensor, src_key_padding_mask: Optional[Tensor]) -> Tensor:
        """Apply the module to (T, N, C); padded frames are zeroed before the conv."""
        x, s = self.in_proj(x).chunk(2, dim=2)
        x = (x * torch.sigmoid(s)).permute(1, 2, 0)  # (N, C, T)
        if src_key_padding_mask is not None:
            x = x.masked_fill(src_key_padding_mask.bool().unsqueeze(1), 0.0)
        x = self.depthwise_conv(x).permute(2, 0, 1)
        return self.out_proj(self.activation(x))


def _sequence_dropout(x: Tensor, rate: float, training: bool) -> Tensor:
    """Drop the whole sequence of a batch element with probability ``rate``."""
    if rate == 0.0 or not training:
        return x
    return x * (torch.rand(x.shape[1], 1, device=x.device) > rate).to(x.dtype)


class Zipformer2EncoderLayer(nn.Module):
    """One Zipformer2 layer (two attentions, two convolutions, three FFNs)."""

    def __init__(
        self,
        embed_dim: int,
        pos_dim: int,
        num_heads: int,
        query_head_dim: int,
        pos_head_dim: int,
        value_head_dim: int,
        feedforward_dim: int,
        dropout: float,
        cnn_module_kernel: int,
        layerdrop_rate: float,
    ):
        """Initialize the layer."""
        super().__init__()
        self.bypass = BypassModule(embed_dim, skip_rate=layerdrop_rate)
        self.bypass_mid = BypassModule(embed_dim)
        self.self_attn_weights = RelPositionMultiheadAttentionWeights(
            embed_dim, pos_dim, num_heads, query_head_dim, pos_head_dim
        )
        self.self_attn1 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.self_attn2 = SelfAttention(embed_dim, num_heads, value_head_dim)
        self.feed_forward1 = FeedforwardModule(
            embed_dim, (feedforward_dim * 3) // 4, dropout
        )
        self.feed_forward2 = FeedforwardModule(embed_dim, feedforward_dim, dropout)
        self.feed_forward3 = FeedforwardModule(
            embed_dim, (feedforward_dim * 5) // 4, dropout
        )
        self.nonlin_attention = NonlinAttention(
            embed_dim, hidden_channels=3 * embed_dim // 4
        )
        self.conv_module1 = ConvolutionModule(embed_dim, cnn_module_kernel)
        self.conv_module2 = ConvolutionModule(embed_dim, cnn_module_kernel)
        self.norm = BiasNorm(embed_dim)
        self.const_attention_rate = 0.025

    def forward(
        self, src: Tensor, pos_emb: Tensor, src_key_padding_mask: Optional[Tensor]
    ) -> Tensor:
        """Apply the layer to (T, N, C)."""
        src_orig = src
        attn_weights = self.self_attn_weights(
            src, pos_emb, key_padding_mask=src_key_padding_mask
        )
        src = src + self.feed_forward1(src)
        selected = attn_weights[0:1]
        if self.training and random.random() < self.const_attention_rate:
            selected = (selected > 0.0).to(selected.dtype)
            selected = selected / selected.sum(dim=-1, keepdim=True)
        src = src + self.nonlin_attention(src, selected)
        src = src + self.self_attn1(src, attn_weights)
        src = src + self.conv_module1(src, src_key_padding_mask)
        src = src + self.feed_forward2(src)
        src = self.bypass_mid(src_orig, src)
        src = src + self.self_attn2(src, attn_weights)
        src = src + self.conv_module2(src, src_key_padding_mask)
        src = src + self.feed_forward3(src)
        src = self.norm(src)
        return self.bypass(src_orig, src)


class Zipformer2Encoder(nn.Module):
    """A stack of Zipformer2 layers sharing one positional encoding."""

    def __init__(
        self,
        layer_kwargs: dict,
        num_layers: int,
        pos_dim: int,
        final_layerdrop_rate: float,
    ):
        """Initialize ``num_layers`` layers."""
        super().__init__()
        self.encoder_pos = CompactRelPositionalEncoding(pos_dim, dropout_rate=0.15)
        self.layers = nn.ModuleList(
            [
                Zipformer2EncoderLayer(
                    layerdrop_rate=final_layerdrop_rate, **layer_kwargs
                )
                for _ in range(num_layers)
            ]
        )
        self.num_layers = num_layers

    def forward(
        self,
        src: Tensor,
        feature_mask: Union[Tensor, float],
        src_key_padding_mask: Optional[Tensor],
    ) -> Tensor:
        """Apply the stack to (T, N, C)."""
        pos_emb = self.encoder_pos(src)
        output = src * feature_mask
        for layer in self.layers:
            output = layer(output, pos_emb, src_key_padding_mask) * feature_mask
        return output


class DownsampledZipformer2Encoder(nn.Module):
    """A Zipformer2 stack run at a lower frame rate, then upsampled and merged."""

    def __init__(self, encoder: Zipformer2Encoder, dim: int, downsample: int):
        """Initialize the down/up-sampling around ``encoder``."""
        super().__init__()
        self.downsample_factor = downsample
        self.downsample = SimpleDownsample(downsample)
        self.num_layers = encoder.num_layers
        self.encoder = encoder
        self.upsample = SimpleUpsample(downsample)
        self.out_combiner = BypassModule(dim)

    def forward(
        self,
        src: Tensor,
        feature_mask: Union[Tensor, float],
        src_key_padding_mask: Optional[Tensor],
    ) -> Tensor:
        """Apply to (T, N, C); the padding mask is at the original frame rate."""
        src_orig = src
        src = self.encoder(self.downsample(src), feature_mask, src_key_padding_mask)
        src = self.upsample(src)[: src_orig.shape[0]]
        return self.out_combiner(src_orig, src)


def _to_tuple(value, length: int):
    """Broadcast an int / length-1 sequence to a tuple of ``length`` ints."""
    if isinstance(value, int):
        value = (value,)
    value = tuple(value)
    if len(value) == 1:
        value = value * length
    if len(value) != length:
        raise ValueError(f"Expected {length} values, got {value}")
    return value


class Zipformer2(nn.Module):
    """Zipformer2: a U-Net-like stack of encoders at several frame rates."""

    def __init__(
        self,
        output_downsampling_factor: int = 2,
        downsampling_factor: Sequence[int] = (1, 2, 4, 8, 4, 2),
        encoder_dim: Union[int, Sequence[int]] = (192, 256, 384, 512, 384, 256),
        num_encoder_layers: Union[int, Sequence[int]] = (2, 2, 3, 4, 3, 2),
        encoder_unmasked_dim: Union[int, Sequence[int]] = 192,
        query_head_dim: Union[int, Sequence[int]] = 32,
        pos_head_dim: Union[int, Sequence[int]] = 4,
        value_head_dim: Union[int, Sequence[int]] = 12,
        num_heads: Union[int, Sequence[int]] = (4, 4, 4, 8, 4, 4),
        feedforward_dim: Union[int, Sequence[int]] = (
            512,
            768,
            1024,
            1536,
            1024,
            768,
        ),
        cnn_module_kernel: Union[int, Sequence[int]] = (31, 31, 15, 15, 15, 31),
        pos_dim: int = 48,
        dropout: float = 0.1,
    ):
        """Initialize; defaults are icefall's standard (non-small) configuration."""
        super().__init__()
        if output_downsampling_factor != 2:
            raise ValueError("Only output_downsampling_factor == 2 is supported")
        n = len(downsampling_factor)
        self.output_downsampling_factor = output_downsampling_factor
        self.downsampling_factor = tuple(downsampling_factor)
        self.encoder_dim = encoder_dim = _to_tuple(encoder_dim, n)
        self.encoder_unmasked_dim = unmasked = _to_tuple(encoder_unmasked_dim, n)
        num_encoder_layers = _to_tuple(num_encoder_layers, n)
        query_head_dim = _to_tuple(query_head_dim, n)
        pos_head_dim = _to_tuple(pos_head_dim, n)
        value_head_dim = _to_tuple(value_head_dim, n)
        num_heads = _to_tuple(num_heads, n)
        feedforward_dim = _to_tuple(feedforward_dim, n)
        cnn_module_kernel = _to_tuple(cnn_module_kernel, n)
        for u, d in zip(unmasked, encoder_dim):
            if u > d:
                raise ValueError(f"encoder_unmasked_dim {u} exceeds encoder_dim {d}")

        encoders = []
        for i in range(n):
            layer_kwargs = dict(
                embed_dim=encoder_dim[i],
                pos_dim=pos_dim,
                num_heads=num_heads[i],
                query_head_dim=query_head_dim[i],
                pos_head_dim=pos_head_dim[i],
                value_head_dim=value_head_dim[i],
                feedforward_dim=feedforward_dim[i],
                dropout=dropout,
                cnn_module_kernel=cnn_module_kernel[i],
            )
            encoder = Zipformer2Encoder(
                layer_kwargs,
                num_encoder_layers[i],
                pos_dim,
                final_layerdrop_rate=0.035 * (self.downsampling_factor[i] ** 0.5),
            )
            if self.downsampling_factor[i] != 1:
                encoder = DownsampledZipformer2Encoder(
                    encoder, encoder_dim[i], self.downsampling_factor[i]
                )
            encoders.append(encoder)
        self.encoders = nn.ModuleList(encoders)
        self.downsample_output = SimpleDownsample(output_downsampling_factor)

    def get_feature_masks(self, x: Tensor) -> Union[List[float], List[Tensor]]:
        """Randomly mask the upper channels of each stack in training."""
        n = len(self.encoder_dim)
        if not self.training:
            return [1.0] * n
        batch = x.shape[1]
        p = 0.125
        mask1 = (torch.rand(1, batch, 1, device=x.device) > p).to(x.dtype)
        mask2 = mask1 * (torch.rand(1, batch, 1, device=x.device) > p).to(x.dtype)
        masks = []
        for i in range(n):
            channels = self.encoder_dim[i]
            mask = torch.ones(1, batch, channels, dtype=x.dtype, device=x.device)
            u1 = self.encoder_unmasked_dim[i]
            u2 = u1 + (channels - u1) // 2
            mask[:, :, u1:u2] *= mask1
            mask[:, :, u2:] *= mask2
            masks.append(mask)
        return masks

    def _get_full_dim_output(self, outputs: List[Tensor]) -> Tensor:
        """Concatenate the widest parts of the stacks' outputs."""
        output_dim = max(self.encoder_dim)
        pieces = [outputs[-1]]
        cur = self.encoder_dim[-1]
        for i in range(len(self.encoder_dim) - 2, -1, -1):
            d = self.encoder_dim[i]
            if d > cur:
                pieces.append(outputs[i][..., cur:d])
                cur = d
        assert cur == output_dim
        return torch.cat(pieces, dim=-1)

    def forward(
        self, x: Tensor, x_lens: Tensor, src_key_padding_mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Encode ``x`` of (T, N, C); returns (ceil(T / 2), N, D) and lengths."""
        masks = self.get_feature_masks(x)
        outputs = []
        for i, module in enumerate(self.encoders):
            ds = self.downsampling_factor[i]
            x = convert_num_channels(x, self.encoder_dim[i])
            x = module(
                x,
                masks[i],
                (
                    None
                    if src_key_padding_mask is None
                    else src_key_padding_mask[..., ::ds]
                ),
            )
            outputs.append(x)
        x = self.downsample_output(self._get_full_dim_output(outputs))
        return x, (x_lens + 1) // 2


class ZipformerEncoder(AbsEncoder):
    """Zipformer encoder (non-streaming) for ESPnet ASR models.

    Takes (batch, frames, ``input_size``) features, subsamples them by 2 with a
    convolutional front-end and runs Zipformer2 with a further x2 output
    downsampling, i.e. 4x in total (25 Hz for 10 ms features).

    Args:
        input_size: Feature dimension (>= 7; inputs need >= 9 frames).
        encoder_dim: Embedding dimension of each stack (int or tuple).
        num_encoder_layers: Layers per stack.
        downsampling_factor: Frame-rate reduction of each stack.
        encoder_unmasked_dim: Channels never masked in training.
        query_head_dim: Query/key dimension per head.
        pos_head_dim: Positional-score dimension per head.
        value_head_dim: Value dimension per head.
        num_heads: Attention heads per stack.
        feedforward_dim: Feed-forward width per stack.
        cnn_module_kernel: Odd depthwise kernel size per stack.
        pos_dim: Relative positional-encoding dimension.
        dropout_rate: Dropout rate.
    """

    @typechecked
    def __init__(
        self,
        input_size: int,
        downsampling_factor: Sequence[int] = (1, 2, 4, 8, 4, 2),
        encoder_dim: Union[int, Sequence[int]] = (192, 256, 384, 512, 384, 256),
        num_encoder_layers: Union[int, Sequence[int]] = (2, 2, 3, 4, 3, 2),
        encoder_unmasked_dim: Union[int, Sequence[int]] = 192,
        query_head_dim: Union[int, Sequence[int]] = 32,
        pos_head_dim: Union[int, Sequence[int]] = 4,
        value_head_dim: Union[int, Sequence[int]] = 12,
        num_heads: Union[int, Sequence[int]] = (4, 4, 4, 8, 4, 4),
        feedforward_dim: Union[int, Sequence[int]] = (
            512,
            768,
            1024,
            1536,
            1024,
            768,
        ),
        cnn_module_kernel: Union[int, Sequence[int]] = (31, 31, 15, 15, 15, 31),
        pos_dim: int = 48,
        dropout_rate: float = 0.1,
    ):
        """Initialize the encoder."""
        super().__init__()
        n = len(downsampling_factor)
        dims = _to_tuple(encoder_dim, n)
        self._output_size = max(dims)
        self.encoder_embed = Conv2dSubsampling(
            input_size, dims[0], dropout=dropout_rate
        )
        self.encoder = Zipformer2(
            downsampling_factor=downsampling_factor,
            encoder_dim=dims,
            num_encoder_layers=num_encoder_layers,
            encoder_unmasked_dim=encoder_unmasked_dim,
            query_head_dim=query_head_dim,
            pos_head_dim=pos_head_dim,
            value_head_dim=value_head_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            cnn_module_kernel=cnn_module_kernel,
            pos_dim=pos_dim,
            dropout=dropout_rate,
        )

    def output_size(self) -> int:
        """Return the output dimension."""
        return self._output_size

    def forward(
        self,
        xs_pad: torch.Tensor,
        ilens: torch.Tensor,
        prev_states: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode padded features.

        Args:
            xs_pad: Padded features (B, T, input_size).
            ilens: Valid frames of each utterance (B,).
            prev_states: Unused (streaming is not supported).

        Returns:
            Output (B, T', output_size) with T' = ceil(((T - 7) // 2) / 2), the
            output lengths (B,), and None.
        """
        x, x_lens = self.encoder_embed(xs_pad, ilens)
        pad_mask = make_pad_mask(x_lens, maxlen=x.size(1)).to(x.device)
        x, x_lens = self.encoder(x.transpose(0, 1), x_lens, pad_mask)
        return x.transpose(0, 1), x_lens, None
