import torch.nn as nn
from ..layers.RevIN import RevIN
from ..layers.fuzzy_pack import (
    FuzzyAttention_Sigma,
    MyLinear,
    Encoder,
    PatchData,
    FuzzyEncoderLayer,
    ChannelMix,
    FuzzySelfAttentionLayer,
    FuzzyRuleAttentionLayer,
)


class FuzzyformerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        zeta = getattr(config, "zeta", 0.2)
        self.patch_len = config.patch_len
        self.patch = PatchData(self.patch_len, 0)
        d_model = self.patch_len
        d_kv = d_model // config.n_rule
        n_rule = config.n_rule
        self.patch_fuzzy = Encoder(
            [
                FuzzyEncoderLayer(
                    attention1=FuzzySelfAttentionLayer(
                        FuzzyAttention_Sigma(
                            False,
                            0,
                            attention_dropout=config.dropout,
                            d_model=d_kv,
                            n_rule=n_rule,
                            threshold=zeta,
                        ),
                        d_model=d_model,
                        d_kv=d_kv,
                        n_rule=n_rule,
                    ),
                    attention2=FuzzyRuleAttentionLayer(
                        FuzzyAttention_Sigma(
                            False,
                            0,
                            attention_dropout=config.dropout,
                            d_model=d_model,
                            n_rule=n_rule,
                            threshold=zeta,
                        ),
                        d_model=d_model,
                        d_kv=d_kv,
                        n_rule=n_rule,
                    ),
                    d_model=d_model,
                )
                for _ in range(config.e_layers)
            ],
        )
        self.revin = RevIN(num_features=config.enc_in)
        self.ChannelMix = ChannelMix(config.enc_in)
        self.norm1 = nn.RMSNorm(config.seq_len)
        self.norm2 = nn.RMSNorm(config.seq_len)
        self.model_pre = nn.Sequential(MyLinear(config.seq_len, config.pred_len), nn.Dropout(config.fc_dropout))

    def forward(self, input, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        input = self.revin(input, "norm")
        input = input.transpose(1, 2)
        input = self.norm1(input + self.ChannelMix(input))
        input0 = input
        input = self.patch(input, mode=1)
        input = self.patch_fuzzy(input)
        input = self.patch(input, mode=0)
        input = self.norm2(input0 + input)
        output = self.model_pre(input)
        output = output.transpose(1, 2)
        output = self.revin(output, "denorm")
        return output
