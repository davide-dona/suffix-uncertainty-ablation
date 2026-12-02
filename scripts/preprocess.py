import dataclasses

import hydra
import omegaconf
from hydra.core import config_store


@dataclasses.dataclass
class PreprocessConfig:
    """Settings of the preprocess stage.

    Attributes:
        raw_log: The raw event log file to read.
        output_dir: The folder the preprocessed splits are written to.
    """

    raw_log: str = omegaconf.MISSING
    output_dir: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(name='preprocess_schema', node=PreprocessConfig)


@hydra.main(version_base=None, config_path='../config', config_name='preprocess')
def main(config: PreprocessConfig) -> None:
    """Turn a raw event log into the splits the training stage reads.

    Args:
        config: The composed stage configuration.
    """
    raise NotImplementedError


if __name__ == '__main__':
    main()
