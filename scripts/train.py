import dataclasses

import hydra
import omegaconf
from hydra.core import config_store


@dataclasses.dataclass
class TrainConfig:
    """Settings of the train stage.

    Attributes:
        data_dir: The folder of preprocessed splits written by the preprocess stage.
        output_dir: The folder the checkpoint is written to.
        seed: The random seed of initialization and data order.
    """

    data_dir: str = omegaconf.MISSING
    output_dir: str = omegaconf.MISSING
    seed: int = 0


config_store.ConfigStore.instance().store(name='train_schema', node=TrainConfig)


@hydra.main(version_base=None, config_path='../config', config_name='train')
def main(config: TrainConfig) -> None:
    """Train a model on the preprocessed splits and save its checkpoint.

    Args:
        config: The composed stage configuration.
    """
    raise NotImplementedError


if __name__ == '__main__':
    main()
