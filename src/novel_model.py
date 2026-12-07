"""
EG-ATNet: Epistasis-Gated Attention Transformer Network
=======================================================
Novel Deep Architecture for Ultra-High-Dimensional Low-Sample-Size (HDLSS)
Genomic Prediction of Beta-Carotene Yield.
Combines:
1. Low-Rank Factorized Epistatic Pairwise Interaction Layer (O(d*F) complexity)
2. Multi-Head Self-Attention Transformer for Cross-Loci Chromosomal Context
3. Feature Gating & Sparsity Regularization (L1 + Weight Decay)
4. Full Ablation Flags (use_epistasis, use_attention)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, Any


class EpistasisBilinear(nn.Module):
    def __init__(self, in_features: int, num_factors: int = 32):
        super().__init__()
        self.V = nn.Parameter(torch.randn(in_features, num_factors) * 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sum_vx = torch.matmul(x, self.V)
        sum_vx_sq = torch.matmul(x ** 2, self.V ** 2)
        epi = 0.5 * (sum_vx ** 2 - sum_vx_sq)
        return epi


class GenomicTransformerBlock(nn.Module):
    def __init__(self, num_tokens: int = 25, token_dim: int = 32, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=token_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(tokens, tokens, tokens)
        x = self.norm1(tokens + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class EGATNet(nn.Module):
    def __init__(
        self,
        in_features: int = 500,
        num_factors: int = 32,
        num_tokens: int = 25,
        token_dim: int = 32,
        num_heads: int = 4,
        dropout: float = 0.3,
        use_epistasis: bool = True,
        use_attention: bool = True
    ):
        super().__init__()
        self.in_features = in_features
        self.use_epistasis = use_epistasis
        self.use_attention = use_attention
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        self.linear_branch = nn.Linear(in_features, 32)

        if use_epistasis:
            self.epistasis_layer = EpistasisBilinear(in_features, num_factors=num_factors)
            self.epi_proj = nn.Linear(num_factors, 32)

        if use_attention:
            chunk_dim = in_features // num_tokens
            self.token_proj = nn.Linear(chunk_dim, token_dim)
            self.transformer = GenomicTransformerBlock(num_tokens=num_tokens, token_dim=token_dim, num_heads=num_heads, dropout=dropout)
            self.attn_proj = nn.Linear(token_dim, 32)

        fusion_dim = 32
        if use_epistasis:
            fusion_dim += 32
        if use_attention:
            fusion_dim += 32

        self.gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid()
        )
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        branches = []

        z_lin = torch.relu(self.linear_branch(x))
        branches.append(z_lin)

        if self.use_epistasis:
            z_epi = self.epistasis_layer(x)
            z_epi = torch.relu(self.epi_proj(z_epi))
            branches.append(z_epi)

        if self.use_attention:
            chunk_size = self.in_features // self.num_tokens
            x_chunks = x[:, :self.num_tokens * chunk_size].view(B, self.num_tokens, chunk_size)
            tokens = self.token_proj(x_chunks)
            trans_out = self.transformer(tokens)
            z_attn = torch.mean(trans_out, dim=1)
            z_attn = torch.relu(self.attn_proj(z_attn))
            branches.append(z_attn)

        fused = torch.cat(branches, dim=1)
        g = self.gate(fused)
        out = self.head(fused * g)
        return out.squeeze(-1)


def train_egatnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int = 150,
    lr: float = 0.005,
    l1_lambda: float = 1e-4,
    use_epistasis: bool = True,
    use_attention: bool = True,
    random_state: int = 42
) -> Tuple[EGATNet, np.ndarray]:
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    d = X_train.shape[1]
    model = EGATNet(
        in_features=d,
        use_epistasis=use_epistasis,
        use_attention=use_attention
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)

    model.train()
    for ep in range(epochs):
        optimizer.zero_grad()
        preds = model(X_tr_t)
        loss = criterion(preds, y_tr_t)

        l1_reg = torch.tensor(0.0)
        for param in model.parameters():
            l1_reg += torch.norm(param, 1)
        total_loss = loss + l1_lambda * l1_reg

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_preds = model(X_val_t).cpu().numpy()

    return model, val_preds
