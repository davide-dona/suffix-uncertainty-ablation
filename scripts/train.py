import dataclasses

import hydra
import omegaconf
from hydra.core import config_store


@dataclasses.dataclass
class TrainConfig:
    """Settings of the train stage.

    Attributes:
        task: The pseval task to train on, such as `sepsis`.
        task_root: A local folder holding `<task>/`, opened with `pseval.Task.from_directory`
            instead of `pseval.Task.from_hub`.
        output_dir: The folder the checkpoint is written to.
        seed: The random seed of initialization and data order.
    """

    task: str = omegaconf.MISSING
    task_root: str | None = None
    output_dir: str = omegaconf.MISSING
    seed: int = 0


config_store.ConfigStore.instance().store(name='train_schema', node=TrainConfig)


@hydra.main(version_base=None, config_path='../config', config_name='train')
def main(config: TrainConfig) -> None:
    """Train a model on a pseval task and save its selected checkpoint.

    Args:
        config: The composed stage configuration.
    """
    raise NotImplementedError


if __name__ == '__main__':
    main()
