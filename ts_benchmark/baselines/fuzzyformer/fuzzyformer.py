from ts_benchmark.baselines.fuzzyformer.models.fuzzyformer_model import FuzzyformerModel
from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
import torch.nn as nn
import torch.optim as optim

# model hyper params
MODEL_HYPER_PARAMS = {
    "e_layers": 1,
    "d_model": 512,
    "output_attention": 0,
    "patch_len": 16,
    "dropout": 0.1,
    "fc_dropout": 0.2,
    "batch_size": 32,
    "lradj": "type3",
    "lr": 0.0001,
    "num_epochs": 20,
    "num_workers": 0,
    "patience": 3,
}


class Fuzzyformer(DeepForecastingModelBase):

    def __init__(self, **kwargs):
        super().__init__(MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "Fuzzyformer"

    def _init_model(self):
        return FuzzyformerModel(self.config)

    def _process(self, input, target, input_mark, target_mark):
        output, loss_importance = self.model(input)
        out_loss = {"output": output}
        if self.model.training:
            out_loss["additional_loss"] = loss_importance
        return out_loss

    def _init_criterion_and_optimizer(self):
        if self.config.loss == "MSE":
            criterion = nn.MSELoss()
        elif self.config.loss == "MAE":
            criterion = nn.L1Loss()
        else:
            criterion = nn.HuberLoss(delta=0.5)
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.lr, weight_decay=1e-5)
        return criterion, optimizer
