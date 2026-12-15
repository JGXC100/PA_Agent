"""Lazy-imported PyTorch inference architecture for the Kronos K-line foundation model.

Adapted from shiyu-coder/Kronos (https://github.com/shiyu-coder/Kronos),
which is distributed under the MIT License:

MIT License

Copyright (c) 2025 ShiYu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Design notes:
- Zero top-level ML imports: ``torch``, ``einops``, and ``huggingface_hub`` are
  imported strictly on demand inside ``get_torch_kronos_bundle()``.
- Exact ``state_dict`` and ``PyTorchModelHubMixin`` constructor parity with
  upstream ``NeoQuasar/Kronos-{mini,small,base}`` and
  ``NeoQuasar/Kronos-Tokenizer-{2k,base}`` checkpoints.
- Always runs in ``.eval()`` + ``torch.no_grad()`` mode and returns unaveraged
  ``(sample_count, pred_len, 6)`` trajectories with cooperative cancellation.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pa_agent.kronos._types import KronosCancelledError
from pa_agent.util.threading import CancelToken


@dataclass(frozen=True)
class TorchKronosBundle:
    """Lazily constructed PyTorch Kronos model classes and inference entrypoint."""

    tokenizer_cls: type[Any]
    model_cls: type[Any]
    run_autoregressive_trajectories: Any


@functools.lru_cache(maxsize=1)
def get_torch_kronos_bundle() -> TorchKronosBundle:
    """Lazily import PyTorch/einops/huggingface_hub and build exact upstream Kronos classes."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange, reduce
    from huggingface_hub import PyTorchModelHubMixin

    class BinarySphericalQuantizer(nn.Module):
        def __init__(
            self,
            embed_dim: int,
            beta: float,
            gamma0: float,
            gamma: float,
            zeta: float,
            input_format: str = "bchw",
            soft_entropy: bool = True,
            group_size: int = 9,
            persample_entropy_compute: str = "analytical",
            cb_entropy_compute: str = "group",
            l2_norm: bool = True,
            inv_temperature: float = 1,
        ) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.beta = beta
            self.gamma0 = gamma0
            self.gamma = gamma
            self.zeta = zeta
            self.input_format = input_format
            if self.embed_dim % group_size != 0:
                raise ValueError("embed_dim must be divisible by group_size")
            self.num_groups = self.embed_dim // group_size
            self.group_size = group_size
            self.persample_entropy_compute = persample_entropy_compute
            self.cb_entropy_compute = cb_entropy_compute
            self.l2_norm = l2_norm
            self.inv_temperature = inv_temperature

            self.register_buffer("basis", 2 ** torch.arange(embed_dim - 1, -1, -1))
            self.register_buffer("group_basis", 2 ** torch.arange(group_size - 1, -1, -1))

            self.num_dimensions = 2**embed_dim
            self.bits_per_index = embed_dim

            group_codes = torch.arange(2**self.group_size)
            group_codebook = self.indexes_to_codes(group_codes).float()[:, -group_size:]
            self.register_buffer("group_codebook", group_codebook, persistent=False)

            self.soft_entropy = soft_entropy

        def quantize(self, z: Any) -> Any:
            zhat = torch.where(
                z > 0,
                torch.tensor(1, dtype=z.dtype, device=z.device),
                torch.tensor(-1, dtype=z.dtype, device=z.device),
            )
            return z + (zhat - z).detach()

        def forward(self, z: Any, collect_metrics: bool = True) -> tuple[Any, Any, dict[str, Any]]:
            zq = self.quantize(z)
            q_scale = 1.0 / (self.embed_dim**0.5) if self.l2_norm else 1.0
            zq = zq * q_scale

            if not collect_metrics:
                return zq, zq.new_zeros(()), {}

            indices = self.codes_to_indexes(zq.detach())
            group_indices = self.codes_to_group_indexes(zq.detach())
            used_codes = torch.unique(indices, return_counts=False) if not self.training else None

            persample_entropy, cb_entropy, avg_prob = self.soft_entropy_loss(z)
            entropy_penalty = self.gamma0 * persample_entropy - self.gamma * cb_entropy
            commit_loss = self.beta * torch.mean(((zq.detach() - z) ** 2).sum(dim=-1))

            return (
                zq,
                commit_loss + self.zeta * entropy_penalty / self.inv_temperature,
                {
                    "H": cb_entropy,
                    "used_codes": used_codes,
                    "indices": indices,
                    "group_indices": group_indices,
                    "avg_prob": avg_prob,
                },
            )

        def soft_entropy_loss(self, z: Any) -> tuple[Any, Any, Any]:
            group_code_book = self.group_codebook / (
                self.embed_dim**0.5 if self.l2_norm else 1.0
            )
            divided_z = rearrange(z, "... (g c) -> ... g c", c=self.group_size)
            distance = -2 * torch.einsum("... g c, d c -> ... g d", divided_z, group_code_book)
            prob = (-distance * self.inv_temperature).softmax(dim=-1)
            if self.persample_entropy_compute == "analytical":
                if self.l2_norm:
                    p = torch.sigmoid(-4 * z / (self.embed_dim**0.5) * self.inv_temperature)
                else:
                    p = torch.sigmoid(-4 * z * self.inv_temperature)
                prob = torch.stack([p, 1 - p], dim=-1)
            per_sample_entropy = self.get_entropy(prob, dim=-1, normalize=False).sum(dim=-1).mean()
            avg_prob = reduce(prob, "... g d -> g d", "mean")
            codebook_entropy = self.get_entropy(avg_prob, dim=-1, normalize=False)
            return per_sample_entropy, codebook_entropy.sum(), avg_prob

        def codes_to_indexes(self, zhat: Any) -> Any:
            return ((zhat + 1) / 2 * self.basis).sum(dim=-1).to(torch.int64)

        def codes_to_group_indexes(self, zhat: Any) -> Any:
            zhat_in_group = rearrange(zhat, "b ... (g c) -> b ... g c", c=self.group_size)
            return ((zhat_in_group + 1) / 2 * self.group_basis).sum(dim=-1).to(torch.int64)

        def indexes_to_codes(self, indices: Any) -> Any:
            expanded = indices.unsqueeze(-1)
            codes_non_centered = torch.remainder(torch.floor_divide(expanded, self.basis), 2)
            return codes_non_centered * 2 - 1

        def get_entropy(
            self,
            count: Any,
            dim: int = -1,
            eps: float = 1e-4,
            normalize: bool = True,
        ) -> Any:
            probs = (count + eps) / (count + eps).sum(dim=dim, keepdim=True) if normalize else count
            return -(probs * torch.log(probs + 1e-8)).sum(dim=dim)

    class BSQuantizer(nn.Module):
        def __init__(
            self,
            s1_bits: int,
            s2_bits: int,
            beta: float,
            gamma0: float,
            gamma: float,
            zeta: float,
            group_size: int,
        ) -> None:
            super().__init__()
            self.codebook_dim = s1_bits + s2_bits
            self.s1_bits = s1_bits
            self.s2_bits = s2_bits
            self.bsq = BinarySphericalQuantizer(
                self.codebook_dim,
                beta,
                gamma0,
                gamma,
                zeta,
                group_size=group_size,
            )

        def bits_to_indices(self, bits: Any) -> Any:
            b = (bits >= 0).to(torch.long)
            indices = 2 ** torch.arange(0, b.shape[-1], 1, dtype=torch.long, device=b.device)
            return (b * indices).sum(-1)

        def forward(
            self,
            z: Any,
            half: bool = False,
            collect_metrics: bool = True,
        ) -> tuple[Any, Any, Any]:
            z = F.normalize(z, dim=-1)
            quantized, bsq_loss, _metrics = self.bsq(z, collect_metrics=collect_metrics)
            if half:
                q_pre = quantized[:, :, : self.s1_bits]
                q_post = quantized[:, :, self.s1_bits :]
                z_indices: Any = [self.bits_to_indices(q_pre), self.bits_to_indices(q_post)]
            else:
                z_indices = self.bits_to_indices(quantized)
            return bsq_loss, quantized, z_indices

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def _norm(self, x: Any) -> Any:
            return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

        def forward(self, x: Any) -> Any:
            output = self._norm(x.float()).type_as(x)
            return output * self.weight

    class FeedForward(nn.Module):
        def __init__(self, d_model: int, ff_dim: int, ffn_dropout_p: float = 0.0) -> None:
            super().__init__()
            self.w1 = nn.Linear(d_model, ff_dim, bias=False)
            self.w3 = nn.Linear(d_model, ff_dim, bias=False)
            self.w2 = nn.Linear(ff_dim, d_model, bias=False)
            self.ffn_dropout = nn.Dropout(ffn_dropout_p)

        def forward(self, x: Any) -> Any:
            return self.ffn_dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))

    class RotaryPositionalEmbedding(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv_freq)
            self.seq_len_cached: int | None = None
            self.cos_cached: Any = None
            self.sin_cached: Any = None

        def _update_cos_sin_cache(self, x: Any, seq_len: int) -> tuple[Any, Any]:
            if (
                seq_len != self.seq_len_cached
                or self.cos_cached is None
                or self.sin_cached is None
                or self.cos_cached.device != x.device
            ):
                self.seq_len_cached = seq_len
                t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
                freqs = torch.einsum("i,j->ij", t, self.inv_freq)
                emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
                self.cos_cached = emb.cos()[None, None, :, :]
                self.sin_cached = emb.sin()[None, None, :, :]
            return self.cos_cached, self.sin_cached

        def forward(self, q: Any, k: Any) -> tuple[Any, Any]:
            cos, sin = self._update_cos_sin_cache(q, q.shape[-2])
            return (
                (q * cos) + (self._rotate_half(q) * sin),
                (k * cos) + (self._rotate_half(k) * sin),
            )

        def _rotate_half(self, x: Any) -> Any:
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat((-x2, x1), dim=-1)

    class MultiHeadAttentionWithRoPE(nn.Module):
        def __init__(
            self,
            d_model: int,
            n_heads: int,
            attn_dropout_p: float = 0.0,
            resid_dropout_p: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads

            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.rotary = RotaryPositionalEmbedding(self.head_dim)
            self.attn_dropout_p = attn_dropout_p
            self.resid_dropout = nn.Dropout(resid_dropout_p)

        def forward(self, x: Any, key_padding_mask: Any = None) -> Any:
            batch_size, seq_len, _ = x.shape

            q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            q, k = self.rotary(q, k)

            if key_padding_mask is not None:
                attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2).expand(-1, self.n_heads, seq_len, -1)
            else:
                attn_mask = None

            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout_p if self.training else 0.0,
                is_causal=True,
            )

            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
            return self.resid_dropout(self.out_proj(attn_output))

    class MultiHeadCrossAttentionWithRoPE(nn.Module):
        def __init__(
            self,
            d_model: int,
            n_heads: int,
            attn_dropout_p: float = 0.0,
            resid_dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads

            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.rotary = RotaryPositionalEmbedding(self.head_dim)
            self.attn_dropout_p = attn_dropout_p
            self.resid_dropout = nn.Dropout(resid_dropout)

        def forward(
            self,
            query: Any,
            key: Any,
            value: Any,
            key_padding_mask: Any = None,
        ) -> Any:
            batch_size, q_len, _ = query.shape
            _, seq_len, _ = key.shape

            q = self.q_proj(query).view(batch_size, q_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(key).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(value).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

            q, k = self.rotary(q, k)

            if key_padding_mask is not None:
                attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2).expand(-1, self.n_heads, q_len, -1)
            else:
                attn_mask = None

            is_causal_flag = self.training
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout_p if self.training else 0.0,
                is_causal=is_causal_flag,
            )

            attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
            return self.resid_dropout(self.out_proj(attn_output))

    class HierarchicalEmbedding(nn.Module):
        def __init__(self, s1_bits: int, s2_bits: int, d_model: int = 256) -> None:
            super().__init__()
            self.s1_bits = s1_bits
            self.s2_bits = s2_bits
            vocab_s1 = 2**s1_bits
            vocab_s2 = 2**s2_bits
            self.emb_s1 = nn.Embedding(vocab_s1, d_model)
            self.emb_s2 = nn.Embedding(vocab_s2, d_model)
            self.d_model = d_model
            self.fusion_proj = nn.Linear(d_model * 2, d_model)
            nn.init.normal_(self.emb_s1.weight, mean=0, std=d_model**-0.5)
            nn.init.normal_(self.emb_s2.weight, mean=0, std=d_model**-0.5)

        def split_token(self, token_ids: Any, s2_bits: int) -> tuple[Any, Any]:
            t = token_ids.long()
            mask = (1 << s2_bits) - 1
            s2_ids = t & mask
            s1_ids = t >> s2_bits
            return s1_ids, s2_ids

        def forward(self, token_ids: Any) -> Any:
            if isinstance(token_ids, (tuple, list)):
                s1_ids, s2_ids = token_ids
            else:
                s1_ids, s2_ids = self.split_token(token_ids, self.s2_bits)
            s1_emb = self.emb_s1(s1_ids) * math.sqrt(self.d_model)
            s2_emb = self.emb_s2(s2_ids) * math.sqrt(self.d_model)
            return self.fusion_proj(torch.cat([s1_emb, s2_emb], dim=-1))

    class DependencyAwareLayer(nn.Module):
        def __init__(
            self,
            d_model: int,
            n_heads: int = 4,
            attn_dropout_p: float = 0.0,
            resid_dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.cross_attn = MultiHeadCrossAttentionWithRoPE(
                d_model, n_heads, attn_dropout_p, resid_dropout
            )
            self.norm = RMSNorm(d_model)

        def forward(
            self,
            hidden_states: Any,
            sibling_embed: Any,
            key_padding_mask: Any = None,
        ) -> Any:
            attn_out = self.cross_attn(
                query=sibling_embed,
                key=hidden_states,
                value=hidden_states,
                key_padding_mask=key_padding_mask,
            )
            return self.norm(hidden_states + attn_out)

    class TransformerBlock(nn.Module):
        def __init__(
            self,
            d_model: int,
            n_heads: int,
            ff_dim: int = 1024,
            ffn_dropout_p: float = 0.0,
            attn_dropout_p: float = 0.0,
            resid_dropout_p: float = 0.0,
        ) -> None:
            super().__init__()
            self.norm1 = RMSNorm(d_model)
            self.self_attn = MultiHeadAttentionWithRoPE(
                d_model, n_heads, attn_dropout_p, resid_dropout_p
            )
            self.norm2 = RMSNorm(d_model)
            self.ffn = FeedForward(d_model, ff_dim, ffn_dropout_p)

        def forward(self, x: Any, key_padding_mask: Any = None) -> Any:
            residual = x
            x = self.norm1(x)
            x = residual + self.self_attn(x, key_padding_mask=key_padding_mask)

            residual = x
            x = self.norm2(x)
            return residual + self.ffn(x)

    class DualHead(nn.Module):
        def __init__(self, s1_bits: int, s2_bits: int, d_model: int) -> None:
            super().__init__()
            self.vocab_s1 = 2**s1_bits
            self.vocab_s2 = 2**s2_bits
            self.proj_s1 = nn.Linear(d_model, self.vocab_s1)
            self.proj_s2 = nn.Linear(d_model, self.vocab_s2)

        def forward(self, x: Any) -> Any:
            return self.proj_s1(x)

        def cond_forward(self, x2: Any) -> Any:
            return self.proj_s2(x2)

    class FixedEmbedding(nn.Module):
        def __init__(self, c_in: int, d_model: int) -> None:
            super().__init__()
            w = torch.zeros(c_in, d_model).float()
            position = torch.arange(0, c_in).float().unsqueeze(1)
            div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
            w[:, 0::2] = torch.sin(position * div_term)
            w[:, 1::2] = torch.cos(position * div_term)
            self.emb = nn.Embedding(c_in, d_model)
            self.emb.weight = nn.Parameter(w, requires_grad=False)

        def forward(self, x: Any) -> Any:
            return self.emb(x).detach()

    class TemporalEmbedding(nn.Module):
        def __init__(self, d_model: int, learn_pe: bool) -> None:
            super().__init__()
            embed_cls: Any = FixedEmbedding if not learn_pe else nn.Embedding
            self.minute_embed = embed_cls(60, d_model)
            self.hour_embed = embed_cls(24, d_model)
            self.weekday_embed = embed_cls(7, d_model)
            self.day_embed = embed_cls(32, d_model)
            self.month_embed = embed_cls(13, d_model)

        def forward(self, x: Any) -> Any:
            x = x.long()
            return (
                self.hour_embed(x[:, :, 1])
                + self.weekday_embed(x[:, :, 2])
                + self.day_embed(x[:, :, 3])
                + self.month_embed(x[:, :, 4])
                + self.minute_embed(x[:, :, 0])
            )

    class KronosTokenizer(nn.Module, PyTorchModelHubMixin):
        """Hybrid BSQ tokenizer matching upstream NeoQuasar/Kronos-Tokenizer-* state_dict."""

        def __init__(
            self,
            d_in: int,
            d_model: int,
            n_heads: int,
            ff_dim: int,
            n_enc_layers: int,
            n_dec_layers: int,
            ffn_dropout_p: float,
            attn_dropout_p: float,
            resid_dropout_p: float,
            s1_bits: int,
            s2_bits: int,
            beta: float,
            gamma0: float,
            gamma: float,
            zeta: float,
            group_size: int,
        ) -> None:
            super().__init__()
            self.d_in = d_in
            self.d_model = d_model
            self.n_heads = n_heads
            self.ff_dim = ff_dim
            self.enc_layers = n_enc_layers
            self.dec_layers = n_dec_layers
            self.ffn_dropout_p = ffn_dropout_p
            self.attn_dropout_p = attn_dropout_p
            self.resid_dropout_p = resid_dropout_p

            self.s1_bits = s1_bits
            self.s2_bits = s2_bits
            self.codebook_dim = s1_bits + s2_bits
            self.embed = nn.Linear(self.d_in, self.d_model)
            self.head = nn.Linear(self.d_model, self.d_in)

            self.encoder = nn.ModuleList(
                [
                    TransformerBlock(
                        self.d_model,
                        self.n_heads,
                        self.ff_dim,
                        self.ffn_dropout_p,
                        self.attn_dropout_p,
                        self.resid_dropout_p,
                    )
                    for _ in range(self.enc_layers - 1)
                ]
            )
            self.decoder = nn.ModuleList(
                [
                    TransformerBlock(
                        self.d_model,
                        self.n_heads,
                        self.ff_dim,
                        self.ffn_dropout_p,
                        self.attn_dropout_p,
                        self.resid_dropout_p,
                    )
                    for _ in range(self.dec_layers - 1)
                ]
            )
            self.quant_embed = nn.Linear(in_features=self.d_model, out_features=self.codebook_dim)
            self.post_quant_embed_pre = nn.Linear(in_features=self.s1_bits, out_features=self.d_model)
            self.post_quant_embed = nn.Linear(in_features=self.codebook_dim, out_features=self.d_model)
            self.tokenizer = BSQuantizer(
                self.s1_bits,
                self.s2_bits,
                beta,
                gamma0,
                gamma,
                zeta,
                group_size,
            )

        def indices_to_bits(self, x: Any, half: bool = False) -> Any:
            if half:
                x1, x2 = x[0], x[1]
                mask = 2 ** torch.arange(self.codebook_dim // 2, device=x1.device, dtype=torch.long)
                b1 = (x1.unsqueeze(-1) & mask) != 0
                b2 = (x2.unsqueeze(-1) & mask) != 0
                bits = torch.cat([b1, b2], dim=-1)
            else:
                mask = 2 ** torch.arange(self.codebook_dim, device=x.device, dtype=torch.long)
                bits = (x.unsqueeze(-1) & mask) != 0
            bipolar = bits.float() * 2 - 1
            return bipolar * (1.0 / (self.codebook_dim**0.5))

        def encode(self, x: Any, half: bool = False) -> Any:
            z = self.embed(x)
            for layer in self.encoder:
                z = layer(z)
            z = self.quant_embed(z)
            _, _, z_indices = self.tokenizer(z, half=half, collect_metrics=False)
            return z_indices

        def decode(self, x: Any, half: bool = False) -> Any:
            quantized = self.indices_to_bits(x, half)
            z = self.post_quant_embed(quantized)
            for layer in self.decoder:
                z = layer(z)
            return self.head(z)

    class Kronos(nn.Module, PyTorchModelHubMixin):
        """Autoregressive hierarchical K-line Transformer matching upstream NeoQuasar/Kronos-*."""

        def __init__(
            self,
            s1_bits: int,
            s2_bits: int,
            n_layers: int,
            d_model: int,
            n_heads: int,
            ff_dim: int,
            ffn_dropout_p: float,
            attn_dropout_p: float,
            resid_dropout_p: float,
            token_dropout_p: float,
            learn_te: bool,
        ) -> None:
            super().__init__()
            self.s1_bits = s1_bits
            self.s2_bits = s2_bits
            self.n_layers = n_layers
            self.d_model = d_model
            self.n_heads = n_heads
            self.learn_te = learn_te
            self.ff_dim = ff_dim
            self.ffn_dropout_p = ffn_dropout_p
            self.attn_dropout_p = attn_dropout_p
            self.resid_dropout_p = resid_dropout_p
            self.token_dropout_p = token_dropout_p

            self.s1_vocab_size = 2**self.s1_bits
            self.token_drop = nn.Dropout(self.token_dropout_p)
            self.embedding = HierarchicalEmbedding(self.s1_bits, self.s2_bits, self.d_model)
            self.time_emb = TemporalEmbedding(self.d_model, self.learn_te)
            self.transformer = nn.ModuleList(
                [
                    TransformerBlock(
                        self.d_model,
                        self.n_heads,
                        self.ff_dim,
                        self.ffn_dropout_p,
                        self.attn_dropout_p,
                        self.resid_dropout_p,
                    )
                    for _ in range(self.n_layers)
                ]
            )
            self.norm = RMSNorm(self.d_model)
            self.dep_layer = DependencyAwareLayer(self.d_model)
            self.head = DualHead(self.s1_bits, self.s2_bits, self.d_model)

        def decode_s1(
            self,
            s1_ids: Any,
            s2_ids: Any,
            stamp: Any = None,
            padding_mask: Any = None,
        ) -> tuple[Any, Any]:
            x = self.embedding([s1_ids, s2_ids])
            if stamp is not None:
                x = x + self.time_emb(stamp)
            x = self.token_drop(x)
            for layer in self.transformer:
                x = layer(x, key_padding_mask=padding_mask)
            x = self.norm(x)
            return self.head(x), x

        def decode_s2(self, context: Any, s1_ids: Any, padding_mask: Any = None) -> Any:
            sibling_embed = self.embedding.emb_s1(s1_ids)
            x2 = self.dep_layer(context, sibling_embed, key_padding_mask=padding_mask)
            return self.head.cond_forward(x2)

    def _top_k_top_p_filtering(
        logits: Any,
        top_k: int = 0,
        top_p: float = 1.0,
        filter_value: float = -float("Inf"),
        min_tokens_to_keep: int = 1,
    ) -> Any:
        if top_k > 0:
            k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, k)[0][..., -1, None]
            logits[indices_to_remove] = filter_value
            return logits

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            if min_tokens_to_keep > 1:
                sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits[indices_to_remove] = filter_value
            return logits

        return logits

    def _sample_from_logits(
        logits: Any,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> Any:
        scaled = logits / max(float(temperature), 1e-6)
        if top_k > 0 or top_p < 1.0:
            scaled = _top_k_top_p_filtering(scaled, top_k=top_k, top_p=top_p)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def run_autoregressive_trajectories(
        *,
        tokenizer: Any,
        model: Any,
        x_norm: np.ndarray,
        x_stamp: np.ndarray,
        y_stamp: np.ndarray,
        max_context: int,
        pred_len: int,
        temperature: float = 1.0,
        top_p: float = 0.9,
        sample_count: int = 10,
        device: str = "cpu",
        clip: float = 5.0,
        top_k: int = 0,
        cancel_token: CancelToken | None = None,
    ) -> np.ndarray:
        """Run batched autoregressive sampling returning unaveraged ``(sample_count, pred_len, 6)``."""
        if cancel_token is not None and cancel_token.is_set():
            raise KronosCancelledError("Kronos 预测已取消。")

        tokenizer.eval()
        model.eval()

        with torch.no_grad():
            x = torch.from_numpy(np.asarray(x_norm, dtype=np.float32))[None, :, :].to(device)
            x_s = torch.from_numpy(np.asarray(x_stamp, dtype=np.float32))[None, :, :].to(device)
            y_s = torch.from_numpy(np.asarray(y_stamp, dtype=np.float32))[None, :, :].to(device)

            x = torch.clip(x, -clip, clip)
            x = x.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, x.size(1), x.size(2))
            x_s = x_s.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, x_s.size(1), x_s.size(2))
            y_s = y_s.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(-1, y_s.size(1), y_s.size(2))

            x_token = tokenizer.encode(x, half=True)
            initial_seq_len = x.size(1)
            batch_size = x_token[0].size(0)
            total_seq_len = initial_seq_len + pred_len
            full_stamp = torch.cat([x_s, y_s], dim=1)

            generated_pre = x_token[0].new_empty(batch_size, pred_len)
            generated_post = x_token[1].new_empty(batch_size, pred_len)

            pre_buffer = x_token[0].new_zeros(batch_size, max_context)
            post_buffer = x_token[1].new_zeros(batch_size, max_context)
            buffer_len = min(initial_seq_len, max_context)
            if buffer_len > 0:
                start_idx = max(0, initial_seq_len - max_context)
                pre_buffer[:, :buffer_len] = x_token[0][:, start_idx : start_idx + buffer_len]
                post_buffer[:, :buffer_len] = x_token[1][:, start_idx : start_idx + buffer_len]

            for step_idx in range(pred_len):
                if cancel_token is not None and cancel_token.is_set():
                    raise KronosCancelledError("Kronos 预测已取消。")

                current_seq_len = initial_seq_len + step_idx
                window_len = min(current_seq_len, max_context)

                if current_seq_len <= max_context:
                    input_tokens = [
                        pre_buffer[:, :window_len],
                        post_buffer[:, :window_len],
                    ]
                else:
                    input_tokens = [pre_buffer, post_buffer]

                context_end = current_seq_len
                context_start = max(0, context_end - max_context)
                current_stamp = full_stamp[:, context_start:context_end, :].contiguous()

                s1_logits, context = model.decode_s1(input_tokens[0], input_tokens[1], current_stamp)
                sample_pre = _sample_from_logits(
                    s1_logits[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                s2_logits = model.decode_s2(context, sample_pre)
                sample_post = _sample_from_logits(
                    s2_logits[:, -1, :],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                generated_pre[:, step_idx] = sample_pre.squeeze(-1)
                generated_post[:, step_idx] = sample_post.squeeze(-1)

                if current_seq_len < max_context:
                    pre_buffer[:, current_seq_len] = sample_pre.squeeze(-1)
                    post_buffer[:, current_seq_len] = sample_post.squeeze(-1)
                else:
                    pre_buffer.copy_(torch.roll(pre_buffer, shifts=-1, dims=1))
                    post_buffer.copy_(torch.roll(post_buffer, shifts=-1, dims=1))
                    pre_buffer[:, -1] = sample_pre.squeeze(-1)
                    post_buffer[:, -1] = sample_post.squeeze(-1)

            if cancel_token is not None and cancel_token.is_set():
                raise KronosCancelledError("Kronos 预测已取消。")

            full_pre = torch.cat([x_token[0], generated_pre], dim=1)
            full_post = torch.cat([x_token[1], generated_post], dim=1)

            context_start = max(0, total_seq_len - max_context)
            decode_tokens = [
                full_pre[:, context_start:total_seq_len].contiguous(),
                full_post[:, context_start:total_seq_len].contiguous(),
            ]
            z = tokenizer.decode(decode_tokens, half=True)
            z = z.reshape(1, sample_count, z.size(1), z.size(2))
            trajectories: np.ndarray = z[0, :, -pred_len:, :].detach().cpu().numpy().astype(np.float32)
            return trajectories

    return TorchKronosBundle(
        tokenizer_cls=KronosTokenizer,
        model_cls=Kronos,
        run_autoregressive_trajectories=run_autoregressive_trajectories,
    )
