import dataclasses

import hydra
import omegaconf
from hydra.core import config_store


@dataclasses.dataclass
class GenerateConfig:
    """Settings of the generate stage.

    Attributes:
        train_dir: The folder of the checkpoint written by the train stage.
        task_root: A local folder holding the task the checkpoint was trained on, opened with
            `pseval.Task.from_directory` instead of `pseval.Task.from_hub`.
        output_dir: The folder `generations.parquet` is written to.
        num_samples: Suffix draws per test prefix.
        seed: The seed every batch seed of the draws is derived from.
        batch_size: Prefixes per `sample` call.
    """

    train_dir: str = omegaconf.MISSING
    task_root: str | None = None
    output_dir: str = omegaconf.MISSING
    num_samples: int = 100
    seed: int = 42
    batch_size: int = 256


config_store.ConfigStore.instance().store(name='generate_schema', node=GenerateConfig)


@hydra.main(version_base=None, config_path='../config', config_name='generate')
def main(config: GenerateConfig) -> None:
    """Draw suffixes for every test prefix with `pseval.generate` and save the generations.

    Args:
        config: The composed stage configuration.
    """
    raise NotImplementedError


if __name__ == '__main__':
    main()
