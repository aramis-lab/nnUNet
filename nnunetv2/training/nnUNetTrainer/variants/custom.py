from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.freeze import nnUNetTrainer_freeze_encoder, nnUNet_sawtooth, nnUNet_valley, nnUNetTrainerAdam_sawtooth
from nnunetv2.training.nnUNetTrainer.variants.lr_schedule.nnUNetTrainer_warmup import (
    nnUNetTrainer_warmup, nnUNetTrainerAdam_warmup
)
from nnunetv2.training.nnUNetTrainer.variants.optimizer.nnUNetTrainerAdam import (
    nnUNetTrainerAdam,
)


class nnUNetTrainer_100epochs_Lr1e_3(nnUNetTrainer):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3
        self.num_epochs = 100


class nnUNetTrainer_50epochs_Lr1e_3(nnUNetTrainer):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3
        self.num_epochs = 50


class nnUNetTrainer_1epoch_Lr1e_3(nnUNetTrainer):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3
        self.num_epochs = 1


class nnUNetTrainer_warmup_50epochs(nnUNetTrainer_warmup):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50
        self.warmup_duration_whole_net = 5

class nnUNetTrainer_warmup_100epochs(nnUNetTrainer_warmup):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.warmup_duration_whole_net = 10

class nnUNetTrainerAdam_warmup_100epochs_1en4(nnUNetTrainerAdam_warmup):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100
        self.warmup_duration_whole_net = 10
        self.initial_lr = 1e-4

class nnUNetTrainerAdam_warmup_50epochs_1en4(nnUNetTrainerAdam_warmup):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50
        self.warmup_duration_whole_net = 5
        self.initial_lr = 1e-4

class nnUNetTrainer_freeze_encoder_50epochs(nnUNetTrainer_freeze_encoder):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50

class nnUNetTrainer_freeze_encoder_10epochs(nnUNetTrainer_freeze_encoder):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 10

class nnUNetTrainer_freeze_encoder_100epochs(nnUNetTrainer_freeze_encoder):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device,
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100

class nnUNetTrainerAdam1en4_50epochs(nnUNetTrainerAdam):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-4
        self.num_epochs = 50

class nnUNetTrainerAdam1en3_50epochs(nnUNetTrainerAdam):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3
        self.num_epochs = 50

class nnUNetTrainerAdam1en3_100epochs(nnUNetTrainerAdam):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3
        self.num_epochs = 100

class nnUNet_sawtooth_10epochs(nnUNet_sawtooth):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 3
        self.warmup_duration_whole_net = 3
        self.num_epochs = 10

class nnUNet_sawtooth_10epochs_1en3(nnUNet_sawtooth):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 3
        self.warmup_duration_whole_net = 3
        self.num_epochs = 10
        self.initial_lr = 1e-3

class nnUNet_sawtooth_50epochs_1en3(nnUNet_sawtooth):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 5
        self.warmup_duration_whole_net = 5
        self.num_epochs = 50
        self.initial_lr = 1e-3

class nnUNetTrainerAdam_sawtooth_100epochs_1en4(nnUNetTrainerAdam_sawtooth):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 10
        self.warmup_duration_whole_net = 10
        self.num_epochs = 100
        self.initial_lr = 1e-4

class nnUNetTrainerAdam_sawtooth_50epochs_1en4(nnUNetTrainerAdam_sawtooth):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 5
        self.warmup_duration_whole_net = 5
        self.num_epochs = 50
        self.initial_lr = 1e-4

class nnUNet_valley_10epochs(nnUNet_valley):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 3
        self.warmup_duration_whole_net = 3
        self.num_epochs = 10

class nnUNet_valley_10epochs_1en3(nnUNet_valley):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 3
        self.warmup_duration_whole_net = 3
        self.num_epochs = 10
        self.initial_lr = 1e-3

class nnUNet_valley_50epochs_1en3(nnUNet_valley):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict, device
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.decoder_phase_duration = 5
        self.warmup_duration_whole_net = 5
        self.num_epochs = 50
        self.initial_lr = 1e-3