"""Vision Transformer (Dosovitskiy et al., ICLR 2021), written from scratch.

Paper equations (Section 3.1):
    (1) z_0 = [x_class; x_p^1 E; ...; x_p^N E] + E_pos       -> ViT.embed()
    (2) z'_l = MSA(LN(z_{l-1})) + z_{l-1}                    -> Block.forward()
    (3) z_l  = MLP(LN(z'_l)) + z'_l                          -> Block.forward()
    (4) y    = LN(z_L^0)                                     -> ViT.forward()
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Split the image into P x P patches and project each one linearly to D dims (the "E" in Eq. 1).

    A Conv2d with kernel = stride = P is exactly "flatten each patch, multiply by matrix E":
    each output position sees one non-overlapping patch, and the conv weight is E reshaped.
    """

    def __init__(self, img_size: int, patch_size: int, in_chans: int, dim: int):
        super().__init__()
        assert img_size % patch_size == 0, "image size must be divisible by patch size"
        self.grid = img_size // patch_size          # patches per side
        self.num_patches = self.grid ** 2           # N = HW / P^2
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):                            # x: (B, C, H, W)
        x = self.proj(x)                             # (B, D, H/P, W/P)
        return x.flatten(2).transpose(1, 2)          # (B, N, D): a sequence of N tokens


class Attention(nn.Module):
    """Multi-head self-attention (Appendix A, Eq. 5-8)."""

    def __init__(self, dim: int, heads: int, attn_drop: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)           # U_qkv for all heads at once
        self.proj = nn.Linear(dim, dim)              # U_msa: mixes the concatenated heads
        self.attn_drop = attn_drop
        self.last_attn = None                        # filled when keep_attn=True (for visualisation)

    def forward(self, x, keep_attn: bool = False):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]             # each (B, heads, N, head_dim)

        if keep_attn:
            # Explicit form, Eq. 6-7: A = softmax(q k^T / sqrt(D_h)),  SA(z) = A v
            attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn = attn.softmax(dim=-1)
            self.last_attn = attn.detach()
            out = attn @ v
        else:
            # Same maths, fused kernel (faster, less memory).
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop if self.training else 0.0)

        out = out.transpose(1, 2).reshape(B, N, D)   # concatenate heads (Eq. 8)
        return self.proj(out)


class MLP(nn.Module):
    """Two linear layers with GELU in between (Section 3.1). Hidden size = mlp_ratio * D."""

    def __init__(self, dim: int, hidden: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class DropPath(nn.Module):
    """Stochastic depth: randomly skip a whole residual branch per sample (regulariser, not in the paper)."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.p
        return x * keep / (1.0 - self.p)


class Block(nn.Module):
    """One Transformer encoder layer, pre-norm (LayerNorm before each sub-block): Eq. 2 and 3."""

    def __init__(self, dim, heads, mlp_ratio=4.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, keep_attn=False):
        x = x + self.drop_path(self.attn(self.norm1(x), keep_attn))   # Eq. 2
        x = x + self.drop_path(self.mlp(self.norm2(x)))                # Eq. 3
        return x


class ViT(nn.Module):
    """
    pos_emb: 'learn1d' (paper default), 'learn2d' (separate X/Y embeddings, Appendix D.4), or 'none'.
    pool:    'cls' (paper default, Eq. 4) or 'gap' (global average pooling of patch tokens, Appendix D.3).
    """

    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=100,
                 dim=384, depth=7, heads=6, mlp_ratio=4.0,
                 drop=0.0, drop_path=0.1, pos_emb="learn1d", pool="cls"):
        super().__init__()
        assert pos_emb in ("learn1d", "learn2d", "none")
        assert pool in ("cls", "gap")
        self.pos_emb_type, self.pool = pos_emb, pool

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, dim)
        n = self.patch_embed.num_patches
        self.grid = self.patch_embed.grid

        # x_class: a learnable token prepended to the sequence; its final state is the image representation.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim)) if pool == "cls" else None
        n_tokens = n + (1 if pool == "cls" else 0)

        # E_pos. Without it, self-attention is permutation-invariant: the model sees a "bag of patches".
        if pos_emb == "learn1d":
            self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))
        elif pos_emb == "learn2d":
            assert dim % 2 == 0
            self.pos_x = nn.Parameter(torch.zeros(1, self.grid, dim // 2))
            self.pos_y = nn.Parameter(torch.zeros(1, self.grid, dim // 2))
            self.pos_cls = nn.Parameter(torch.zeros(1, 1, dim)) if pool == "cls" else None

        dpr = [drop_path * i / max(depth - 1, 1) for i in range(depth)]  # linearly increasing
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio, drop, dpr[i]) for i in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        for p in (getattr(self, name, None) for name in ("cls_token", "pos_embed", "pos_x", "pos_y", "pos_cls")):
            if p is not None:
                nn.init.trunc_normal_(p, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)  # the paper zero-initialises the classification head

    def position_embedding(self):
        """Return E_pos as (1, N_patches, D) for the patch tokens (used for the similarity plot, Fig. 7)."""
        if self.pos_emb_type == "learn1d":
            return self.pos_embed[:, 1:] if self.pool == "cls" else self.pos_embed
        if self.pos_emb_type == "learn2d":
            g = self.grid
            px = self.pos_x.unsqueeze(1).expand(-1, g, -1, -1)   # (1, g_y, g_x, D/2): varies along x
            py = self.pos_y.unsqueeze(2).expand(-1, -1, g, -1)   # (1, g_y, g_x, D/2): varies along y
            return torch.cat([px, py], dim=-1).reshape(1, g * g, -1)
        return None

    def embed(self, x):
        """Eq. 1: patch tokens, prepend class token, add position embeddings."""
        x = self.patch_embed(x)                                  # (B, N, D)
        B = x.shape[0]
        if self.pos_emb_type == "learn2d":
            x = x + self.position_embedding()
        if self.cls_token is not None:
            cls = self.cls_token.expand(B, -1, -1)
            if self.pos_emb_type == "learn2d":
                cls = cls + self.pos_cls
            x = torch.cat([cls, x], dim=1)                       # (B, N+1, D)
        if self.pos_emb_type == "learn1d":
            x = x + self.pos_embed
        return x

    def forward(self, x, keep_attn=False):
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x, keep_attn)
        x = self.norm(x)                                         # Eq. 4: LN
        x = x[:, 0] if self.pool == "cls" else x.mean(dim=1)     # z_L^0 (class token) or mean of patches
        return self.head(x)                                      # logits


if __name__ == "__main__":
    m = ViT()
    print(m(torch.randn(2, 3, 32, 32)).shape, sum(p.numel() for p in m.parameters()) / 1e6, "M params")
