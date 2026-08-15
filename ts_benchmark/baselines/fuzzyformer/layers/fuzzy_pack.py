import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from math import sqrt, log


class FuzzyAttention_Sigma(nn.Module):
    def __init__(
        self,
        mask_flag=True,
        factor=5,
        scale=None,
        attention_dropout=0.1,
        n_rule=1,
        d_model=16,
        threshold=0.2,
        zeta_sigma=None,
    ):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(attention_dropout)
        zeta_rule = threshold
        zeta_init = zeta_sigma if zeta_sigma is not None else 0.2
        sigma0 = sqrt(-d_model / (2 * (n_rule + 1) ** 2 * log(zeta_init)))
        self.sigma = nn.Parameter(sigma0 * torch.ones(n_rule))
        self.threshold = threshold * n_rule ** (-1 / d_model)

    def ada_rule_selete(self, scores):
        with torch.no_grad():
            eps = 1e-10
            norm_scores = torch.softmax(-scores + eps, dim=-1)
            sorted_values, _ = torch.sort(norm_scores, descending=True, dim=-1)
            cumulative_sum = sorted_values.cumsum(dim=-1)
            error = cumulative_sum - self.threshold
            error[error < 0] = 1.0
            _, min_indices = torch.min(error, dim=-1)
            threshold_values = torch.gather(sorted_values, dim=-1, index=min_indices.unsqueeze(-1))
            mask = (norm_scores >= threshold_values).float()
        masked_scores = scores * mask + (1e9) * (1 - mask)
        return masked_scores

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1.0 / (2 * E)
        Q_norm_sq = (queries**2).sum(dim=-1).permute(0, 2, 1).unsqueeze(-1)
        K_norm_sq = (keys**2).sum(dim=-1).permute(0, 2, 1).unsqueeze(2)
        scores_inner = torch.einsum("blhe,bshe->bhls", queries, keys)
        raw_scores = Q_norm_sq + K_norm_sq - 2 * scores_inner
        raw_scores = raw_scores / (self.sigma**2 + 1e-10) * scale
        raw_scores = raw_scores.clamp(min=0)
        scores = self.ada_rule_selete(raw_scores)
        A = torch.softmax(-scores, dim=-1)
        V = torch.einsum("bhls,bshd->blhd", A, self.dropout(values))
        return V.contiguous()


class MyLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias)
        with torch.no_grad():
            init.constant_(self.weight, 1.0 / in_features)
            if self.bias is not None:
                init.constant_(self.bias, 0)


class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        for attn_layer in self.attn_layers:
            x = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchData(nn.Module):
    def __init__(self, patch_len, padding):
        super(PatchData, self).__init__()
        self.patch_len = patch_len
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.permute_flag = False

    def do_patch(self, x):
        if self.permute_flag:
            x = x.permute(0, 2, 1)
        self.B, self.C, self.L = x.shape
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        if self.permute_flag:
            x = x.permute(0, 2, 1)
        return x

    def do_inv_patch(self, x):
        if self.permute_flag:
            x = x.permute(0, 2, 1)
        x = x.reshape(self.B * self.C, -1)
        x = x.reshape((self.B, self.C, -1))
        if self.permute_flag:
            x = x.permute(0, 2, 1)
        return x

    def forward(self, x, mode=1):
        if mode == 1:
            return self.do_patch(x)
        else:
            return self.do_inv_patch(x)


class FuzzyEncoderLayer(nn.Module):
    def __init__(self, attention1, attention2, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        self.attention1 = attention1
        self.attention2 = attention2
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        x_1 = x
        a_1 = self.attention1(x_1, x_1, x_1, attn_mask=attn_mask, tau=tau, delta=delta)
        y_1 = self.norm1(x_1 + a_1)

        x_2 = y_1
        a_2 = self.attention2(x_2, x_2, x_2, attn_mask=attn_mask, tau=tau, delta=delta)
        y_2 = self.norm2(x_2 + a_2)

        return y_2


class ChannelMix(nn.Module):
    def __init__(self, channel_num):
        super().__init__()
        self.linear = ChannelLinear(channel_num, channel_num)

    def forward(self, x):
        return self.linear(x.transpose(1, 2)).transpose(1, 2)


class ChannelLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias)
        with torch.no_grad():
            self.weight.copy_(torch.zeros(out_features, in_features))
            self.weight.fill_diagonal_(1.0)
            if self.bias is not None:
                init.constant_(self.bias, 0.0)


class FuzzySelfAttentionLayer(nn.Module):
    def __init__(self, attention, d_model, d_kv=None, n_rule=8):
        super().__init__()
        self.n_rule = n_rule
        self.d_kv = d_kv or d_model // n_rule
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, 1 * self.d_kv)
        self.key_projection = nn.Linear(d_model, n_rule * self.d_kv)
        self.value_projection = nn.Linear(d_model, n_rule * self.d_kv)
        self.out_projection = nn.Linear(1 * self.d_kv, d_model)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, E = queries.shape
        _, S, _ = keys.shape
        R = self.n_rule
        queries = self.query_projection(queries).view(B, L, 1, self.d_kv)
        keys = self.key_projection(keys).view(B, S, R, self.d_kv)
        values = self.value_projection(values).view(B, S, R, self.d_kv)
        out = self.inner_attention(
            queries.permute(0, 2, 1, 3), keys.permute(0, 2, 1, 3), values.permute(0, 2, 1, 3)
        )
        out = out.permute(0, 2, 1, 3).view(B, L, -1)
        out = self.out_projection(out)
        return out


class FuzzyRuleAttentionLayer(nn.Module):
    def __init__(self, attention, d_model, d_kv=None, n_rule=8):
        super().__init__()
        self.n_rule = n_rule
        self.d_kv = d_kv
        self.d_model = d_model
        self.d_kv = d_model
        self.inner_attention = attention
        self.rule_keys = nn.Parameter(torch.empty(1, n_rule, self.d_kv))
        nn.init.xavier_normal_(self.rule_keys)
        self.value_projection = nn.Linear(self.d_kv, n_rule * self.d_kv)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        B, L, E = queries.shape  # BCXGXP
        _, S, _ = values.shape  # BCXGXP
        R = self.n_rule
        queries = queries.unsqueeze(2)  # BCXGX1XP
        rule_keys = self.rule_keys.expand(B, R, -1)
        keys = rule_keys.unsqueeze(1).expand(B, S, R, self.d_kv)  # BCXGXRXP
        values = self.value_projection(values).view(B, S, R, self.d_kv)  # BCXGXRXP
        out = self.inner_attention(
            queries.permute(0, 2, 1, 3),  # (B, 1, L, d_kv)
            keys.permute(0, 2, 1, 3),  # (B, R, S, d_kv)
            values.permute(0, 2, 1, 3),  # (B, R, S, d_kv)
        )
        out = out.permute(0, 2, 1, 3).view(B, L, -1)
        return out
