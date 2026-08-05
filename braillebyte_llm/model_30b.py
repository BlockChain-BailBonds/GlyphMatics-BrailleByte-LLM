"""Native dense 30B decoder for the 256-token BrailleByte vocabulary."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Glyphmatics30BConfig:
    """Architecture with 29,991,836,160 trainable parameters (29.992B)."""

    vocab_size: int = 256
    context_length: int = 8192
    d_model: int = 6656
    n_heads: int = 52
    n_kv_heads: int = 13
    n_layers: int = 64
    ffn_dim: int = 17920
    rope_base: float = 1_000_000.0
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size != 256:
            raise ValueError('Glyphmatics 8-bit BrailleByte requires exactly 256 tokens')
        if self.d_model % self.n_heads:
            raise ValueError('d_model must be divisible by n_heads')
        if self.n_heads % self.n_kv_heads:
            raise ValueError('n_heads must be divisible by n_kv_heads')
        if self.context_length < 2 or self.n_layers < 1 or self.ffn_dim < 1:
            raise ValueError('context_length, n_layers, and ffn_dim must be positive')

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def parameter_count(self) -> int:
        kv_width = self.n_kv_heads * self.head_dim
        attention = (2 * self.d_model * self.d_model) + (2 * self.d_model * kv_width)
        feed_forward = 3 * self.d_model * self.ffn_dim
        block_norms = 2 * self.d_model
        embeddings = self.vocab_size * self.d_model
        final_norm = self.d_model
        return embeddings + self.n_layers * (attention + feed_forward + block_norms) + final_norm

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, device: torch.device | str | None = None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width, device=device))

    def forward(self, hidden: Tensor) -> Tensor:
        normalized = hidden.float() * torch.rsqrt(hidden.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normalized.to(hidden.dtype) * self.weight


def _rotate_half(hidden: Tensor) -> Tensor:
    first, second = hidden.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rope(query: Tensor, key: Tensor, base: float, offset: int = 0) -> tuple[Tensor, Tensor]:
    head_dim = query.size(-1)
    if head_dim % 2:
        raise ValueError('rotary embeddings require an even head dimension')
    positions = torch.arange(offset, offset + query.size(-2), device=query.device, dtype=torch.float32)
    frequencies = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=query.device).float() / head_dim)
    )
    angles = torch.outer(positions, frequencies)
    angles = torch.cat((angles, angles), dim=-1)
    cosine = angles.cos()[None, None, :, :].to(query.dtype)
    sine = angles.sin()[None, None, :, :].to(query.dtype)
    return (query * cosine) + (_rotate_half(query) * sine), (key * cosine) + (_rotate_half(key) * sine)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: Glyphmatics30BConfig, device: torch.device | str | None = None) -> None:
        super().__init__()
        self.config = config
        kv_width = config.n_kv_heads * config.head_dim
        self.query = nn.Linear(config.d_model, config.d_model, bias=False, device=device)
        self.key = nn.Linear(config.d_model, kv_width, bias=False, device=device)
        self.value = nn.Linear(config.d_model, kv_width, bias=False, device=device)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False, device=device)

    def forward(self, hidden: Tensor) -> Tensor:
        batch, length, _ = hidden.shape
        query = self.query(hidden).view(
            batch, length, self.config.n_heads, self.config.head_dim
        ).transpose(1, 2)
        key = self.key(hidden).view(
            batch, length, self.config.n_kv_heads, self.config.head_dim
        ).transpose(1, 2)
        value = self.value(hidden).view(
            batch, length, self.config.n_kv_heads, self.config.head_dim
        ).transpose(1, 2)
        query, key = _apply_rope(query, key, self.config.rope_base)
        repeats = self.config.n_heads // self.config.n_kv_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch, length, self.config.d_model
        )
        return self.output(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: Glyphmatics30BConfig, device: torch.device | str | None = None) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_dim, bias=False, device=device)
        self.up = nn.Linear(config.d_model, config.ffn_dim, bias=False, device=device)
        self.down = nn.Linear(config.ffn_dim, config.d_model, bias=False, device=device)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class GlyphmaticsDecoderLayer(nn.Module):
    def __init__(self, config: Glyphmatics30BConfig, device: torch.device | str | None = None) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.attention = GroupedQueryAttention(config, device=device)
        self.feed_forward_norm = RMSNorm(config.d_model, config.rms_norm_eps, device=device)
        self.feed_forward = SwiGLU(config, device=device)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.feed_forward(self.feed_forward_norm(hidden))


class GlyphmaticsBrailleByte30B(nn.Module):
    """Decoder-only LM with tied byte embedding/output weights."""

    def __init__(
        self,
        config: Glyphmatics30BConfig | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config or Glyphmatics30BConfig()
        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.d_model, device=device
        )
        self.layers = nn.ModuleList(
            GlyphmaticsDecoderLayer(self.config, device=device)
            for _ in range(self.config.n_layers)
        )
        self.norm = RMSNorm(self.config.d_model, self.config.rms_norm_eps, device=device)

    def forward(
        self, input_ids: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        _, length = input_ids.shape
        if length > self.config.context_length:
            raise ValueError(
                f'sequence length {length} exceeds context {self.config.context_length}'
            )
        hidden = self.token_embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        logits = F.linear(self.norm(hidden), self.token_embedding.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 32,
        eos_id: int = 2,
    ) -> Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(input_ids[:, -self.config.context_length:])
            next_logits = logits[:, -1] / max(temperature, 1e-5)
            if top_k:
                cutoff = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1))
                ).values[:, -1:]
                next_logits = next_logits.masked_fill(next_logits < cutoff, -math.inf)
            next_id = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
            if bool((next_id == eos_id).all()):
                break
        return input_ids
