import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_freeze_encoder(nnUNetTrainer):
    def __init__(
        self, plans, configuration, fold, dataset_json, device=torch.device("cuda")
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.to_freeze = "encoder"

    def freeze(self):
        print(f"Freezing at epoch {self.current_epoch}")
        for name, param in self.network.named_parameters():
            if self.to_freeze in name:
                param.requires_grad = False

        # print to check if the model is frozen
        for name, param in self.network.named_parameters():
            print(name, param.requires_grad)
