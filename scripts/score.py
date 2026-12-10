import dataclasses

import hydra
import omegaconf
from hydra.core import config_store


@dataclasses.dataclass
class ScoreConfig:
    """Settings of the score stage.

    Attributes:
        generate_dir: The folder of `generations.parquet` written by the generate stage.
        task_root: A local folder holding the task the generations were drawn on, opened with
            `pseval.Task.from_directory` instead of `pseval.Task.from_hub`.
        output_dir: The folder `scores.parquet` is written to.
        workers: Scoring processes, pseval's default when None.
    """

    generate_dir: str = omegaconf.MISSING
    task_root: str | None = None
    output_dir: str = omegaconf.MISSING
    workers: int | None = None


config_store.ConfigStore.instance().store(name='score_schema', node=ScoreConfig)


@hydra.main(version_base=None, config_path='../config', config_name='score')
def main(config: ScoreConfig) -> None:
    """Score the generations with `pseval.score` and save the scores.

    Args:
        config: The composed stage configuration.
    """
    raise NotImplementedError


if __name__ == '__main__':
    main()
