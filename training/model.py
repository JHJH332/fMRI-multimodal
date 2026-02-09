import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionBranch(nn.Module):
    def __init__(self, input_dim, attention_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, attention_dim)
        self.norm = nn.LayerNorm(attention_dim)
        self.self_attn = nn.MultiheadAttention(attention_dim, num_heads=2, batch_first=True)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        attn_out, attn_weights = self.self_attn(
            x, x, x,
            need_weights=True,
            average_attn_weights=False
        )
        return attn_out, attn_weights


class SentimentGuidedAttention(nn.Module):
    def __init__(self, sentiment_embed_dim, feature_dim, out_dim):
        super().__init__()
        self.q_proj = nn.Linear(sentiment_embed_dim, out_dim)
        self.k_proj = nn.Linear(feature_dim, out_dim)
        self.v_proj = nn.Linear(feature_dim, out_dim)
        self.k_norm = nn.LayerNorm(out_dim)
        self.v_norm = nn.LayerNorm(out_dim)

    def forward(self, sentiment_matrix, feature):
        Q = self.q_proj(sentiment_matrix)
        K = self.k_proj(feature)
        V = self.v_proj(feature)
        K = self.k_norm(K)
        V = self.v_norm(V)
        attn_score = torch.matmul(Q, K.transpose(1, 2)) / np.sqrt(Q.size(-1))
        attn_weights = F.softmax(attn_score, dim=-1)
        out = torch.matmul(attn_weights, V)
        return out, attn_weights


class AdaptiveAttentionInteractionCrossModal(nn.Module):
    def __init__(self, feature_dim, mod1_name, mod2_name):
        super().__init__()
        self.mod1_name = mod1_name
        self.mod2_name = mod2_name
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)
        self.fc_theta = nn.Linear(feature_dim * 2, 1)
        self.cross_attn = nn.MultiheadAttention(feature_dim, num_heads=2, batch_first=True)

    def forward(self, x1, x2):
        if self.mod1_name == "fmri":
            q_mod, k_mod = x1, x2
        elif self.mod2_name == "fmri":
            q_mod, k_mod = x2, x1
        else:
            q_mod, k_mod = x1, x2

        z_q = self.norm1(q_mod)
        z_k = self.norm2(k_mod)

        theta = torch.sigmoid(self.fc_theta(torch.cat([z_q, z_k], dim=-1)))
        z_q_prime = theta * z_q
        z_k_prime = (1 - theta) * z_k

        ca1, attn1 = self.cross_attn(
            z_k_prime, z_q, z_q,
            need_weights=True,
            average_attn_weights=False
        )
        ca2, attn2 = self.cross_attn(
            z_q_prime, z_k, z_k,
            need_weights=True,
            average_attn_weights=False
        )

        Xc = torch.cat([ca1, ca2], dim=-1)
        attention_weights = {"ca1": attn1, "ca2": attn2}
        return Xc, attention_weights


class HierarchicalFusion(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.attn1 = nn.MultiheadAttention(feature_dim, num_heads=2, batch_first=True)
        self.linear1 = nn.Linear(feature_dim, feature_dim)
        self.q_proj_multi = nn.Linear(feature_dim, feature_dim * 2)
        self.attn2_single = nn.MultiheadAttention(feature_dim, num_heads=2, batch_first=True)
        self.linear2_single = nn.Linear(feature_dim, feature_dim)
        self.attn2_multi = nn.MultiheadAttention(feature_dim * 2, num_heads=2, batch_first=True)
        self.linear2_multi = nn.Linear(feature_dim * 2, feature_dim)

    def forward(self, x_st, x_si, x_c):
        x_s_prime, attn1_weights = self.attn1(x_st, x_si, x_si, need_weights=True)
        x_s = self.linear1(x_s_prime)

        if x_c.shape[-1] == x_s.shape[-1]:
            x_c_prime, attn2_weights = self.attn2_single(x_s, x_c, x_c, need_weights=True)
            x_final = self.linear2_single(x_c_prime)
        else:
            x_s_proj = self.q_proj_multi(x_s)
            x_c_prime, attn2_weights = self.attn2_multi(x_s_proj, x_c, x_c, need_weights=True)
            x_final = self.linear2_multi(x_c_prime)

        return x_final, attn1_weights, attn2_weights


class MultiModalModel(nn.Module):
    def __init__(self, modal_dims, sentiment_embed_dim, attention_dim=32, device=None):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.modalities = list(modal_dims.keys())
        self.projections = nn.ModuleDict({m: nn.Linear(modal_dims[m], attention_dim) for m in self.modalities})
        self.norms = nn.ModuleDict({m: nn.LayerNorm(attention_dim) for m in self.modalities})
        self.sa_branches = nn.ModuleDict({m: SelfAttentionBranch(modal_dims[m], attention_dim) for m in self.modalities})
        self.sga_branches = nn.ModuleDict({m: SentimentGuidedAttention(sentiment_embed_dim, modal_dims[m], attention_dim) for m in self.modalities})

        self.aai_modules = nn.ModuleDict()
        for i, m1 in enumerate(self.modalities):
            for m2 in self.modalities[i + 1:]:
                if "fmri" not in (m1, m2):
                    continue
                self.aai_modules[f"{m1}_{m2}"] = AdaptiveAttentionInteractionCrossModal(attention_dim, m1, m2)

        self.hier_fusion = HierarchicalFusion(attention_dim)
        self.classifier = None

    def _init_classifier(self, flat_dim):
        self.classifier = nn.Sequential(
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 3),
        ).to(self.device)

    def forward(self, features, sentiment_matrix, return_attention=False):
        device_ = next(self.parameters()).device

        sa_feats, sga_feats, proj_feats = {}, {}, {}
        attention_weights = {}

        for mod in features:
            x = features[mod].to(device_)
            proj_feats[mod] = self.norms[mod](self.projections[mod](x))

            sa_feat, sa_attn = self.sa_branches[mod](x)
            sga_feat, sga_attn = self.sga_branches[mod](sentiment_matrix.to(device_), x)

            sa_feats[mod] = sa_feat
            sga_feats[mod] = sga_feat

            if return_attention:
                attention_weights[f"sa_{mod}"] = sa_attn
                attention_weights[f"sga_{mod}"] = sga_attn

        mods = list(features.keys())

        fusion_flats = []
        for i, m1 in enumerate(mods):
            for m2 in mods[i + 1:]:
                if "fmri" not in (m1, m2):
                    continue
                key = f"{m1}_{m2}"
                if key not in self.aai_modules:
                    continue

                xc, aai_attn = self.aai_modules[key](proj_feats[m1], proj_feats[m2])
                fused, hf1, hf2 = self.hier_fusion(sga_feats[m1], sga_feats[m2], xc)
                fusion_flats.append(fused.flatten(start_dim=1))

                if return_attention:
                    attention_weights[f"aai_{key}"] = aai_attn
                    attention_weights[f"hf_{key}_1"] = hf1
                    attention_weights[f"hf_{key}_2"] = hf2

        if len(fusion_flats) == 0:
            pooled = []
            for mod in mods:
                sa = sa_feats[mod]
                x_raw = features[mod].to(device_)
                mask = (x_raw.abs().sum(dim=-1) > 0)
                denom = mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
                pooled.append((sa * mask.unsqueeze(-1)).sum(dim=1) / denom)
            z = torch.cat(pooled, dim=1)
        else:
            z = torch.cat(fusion_flats, dim=1)

        if self.classifier is None:
            self._init_classifier(z.shape[1])

        out = self.classifier(z)
        return (out, attention_weights) if return_attention else out
