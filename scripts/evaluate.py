import dataclasses

import hydra
import omegaconf
from hydra.core import config_store


@dataclasses.dataclass
class EvaluateConfig:
    """Settings of the evaluate stage.

    Attributes:
        data_dir: The folder of preprocessed splits written by the preprocess stage.
        checkpoint_dir: The folder of the checkpoint written by the train stage.
        output_dir: The folder the scores are written to.
    """

    data_dir: str = omegaconf.MISSING
    checkpoint_dir: str = omegaconf.MISSING
    output_dir: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(name='evaluate_schema', node=EvaluateConfig)


@hydra.main(version_base=None, config_path='../config', config_name='evaluate')
def main(config: EvaluateConfig) -> None:
    """Score a trained model on the test split and save its metrics.

    Args:
        config: The composed stage configuration.
    """
    raise NotImplementedError


if __name__ == '__main__':
    main()
