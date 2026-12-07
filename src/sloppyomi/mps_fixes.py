"""Workarounds for PyTorch MPS (Apple GPU) bugs that silently corrupt model output.

FDAT channel attention: `q @ k^T` reduces over every token in the tile (H*W).
On MPS (torch 2.15, macOS 26) that matmul intermittently returns wrong values
or NaN once the reduction is a few tens of thousands long, in fp16 and fp32,
which shows up as checkerboard or blank output on tiles over ~500 px. Summing
the reduction in chunks gives the same result as the CPU.
"""

import torch
import torch.nn.functional as F

# Reductions of this length tested correct on MPS.
CHUNK = 16384

_patched = False


def _chunked_qk(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """`q @ k.transpose(-2, -1)` with the last dimension summed in chunks."""
    n = q.shape[-1]
    out = q[..., :CHUNK] @ k[..., :CHUNK].transpose(-2, -1)
    for i in range(CHUNK, n, CHUNK):
        out += q[..., i : i + CHUNK] @ k[..., i : i + CHUNK].transpose(-2, -1)
    return out


def _fdat_channel_attention_forward(self, x, H, W):
    # Same as spandrel's FastChannelAttention.forward, except for the q @ k^T.
    B, N, C = x.shape
    qkv = self.qkv(x).view(B, N, 3, self.nh, C // self.nh).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = (
        F.normalize(q.transpose(-2, -1), dim=-1),
        F.normalize(k.transpose(-2, -1), dim=-1),
    )
    qk = _chunked_qk(q, k) if x.device.type == "mps" else q @ k.transpose(-2, -1)
    attn = F.softmax(qk * self.temp, dim=-1)
    return self.proj((attn @ v.transpose(-2, -1)).permute(0, 3, 1, 2).reshape(B, N, C))


def apply() -> None:
    """Patch affected spandrel architectures. Safe to call more than once."""
    global _patched
    if _patched:
        return
    from spandrel.architectures.FDAT.__arch import fdat

    fdat.FastChannelAttention.forward = _fdat_channel_attention_forward
    _patched = True
