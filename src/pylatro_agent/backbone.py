"""Transformer backbone, pre-LN transformer encoder stack."""

from __future__ import annotations

import torch
import torch.nn as nn


class PreNormTransformerLayer(nn.Module):
    """Pre-LayerNorm transformer encoder layer."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Pre-LN → MHA → residual
        normed = self.norm1(x)
        # We never consume attention weights. This permits PyTorch's SDPA path
        # without changing parameter names, shapes, or checkpoint compatibility.
        attn_out, _ = self.attn(normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.dropout(attn_out)
        # Pre-LN → FFN → residual
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerBackbone(nn.Module):
    """Stack of PreNormTransformerLayers with final LayerNorm."""

    def __init__(
        self,
        n_layers: int = 8,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([PreNormTransformerLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            padding_mask: (batch, seq_len) bool, True for PAD positions
        Returns:
            (batch, seq_len, d_model)
        """
        used = None if padding_mask is None else self._used_positions(padding_mask)
        if used is None:
            return self._encode(x, padding_mask)
        out = self._encode(x.index_select(1, used), padding_mask.index_select(1, used))
        return x.new_zeros(x.shape, dtype=out.dtype).index_copy(1, used, out)

    def _encode(self, x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask=padding_mask)
        return self.final_norm(x)

    @staticmethod
    def _used_positions(padding_mask: torch.Tensor) -> torch.Tensor | None:
        """Positions some row uses, padded to a multiple of 8, or None when dropping the rest saves nothing.

        Padding is never attended to, so leaving out positions that are padding in every row changes no other
        output. The rounding keeps the number of distinct shapes small for GPU kernels.
        """
        empty = padding_mask.all(dim=0).cpu()
        keep = -(-int((~empty).sum()) // 8) * 8
        if keep >= empty.numel():
            return None
        order = torch.argsort(empty.to(torch.uint8), stable=True)[:keep]
        return order.sort().values.to(padding_mask.device)
