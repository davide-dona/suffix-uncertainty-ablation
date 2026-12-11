import dataclasses
import pathlib
import time

import hydra
import omegaconf
import pseval
from hydra.core import config_store

from suffix_uncertainty import console
from suffix_uncertainty.data import tasks


@dataclasses.dataclass
class ScoreConfig:
    """Settings of the score stage.

    Attributes:
        generation_dir: Folder of `generations.parquet` written by the generate stage,
            `.../<task>/<network>/seed_<n>/<sampling>`.
        task_root: Local folder holding `<task>/`; None loads the task from the hub.
        output_dir: Folder `scores.parquet` is written to.
        workers: Scoring processes; None uses pseval's default.
        device: The device the signature kernels are solved on, such as `cuda`.
    """

    generation_dir: str = omegaconf.MISSING
    task_root: str | None = None
    output_dir: str = omegaconf.MISSING
    workers: int | None = None
    device: str = 'cuda'


config_store.ConfigStore.instance().store(name='score_schema', node=ScoreConfig)
# The run path `<task>/<network>/seed_<n>/<sampling>` of a generation folder, which the outputs
# mirror.
omegaconf.OmegaConf.register_new_resolver(
    'run_path', lambda directory: '/'.join(pathlib.Path(directory).parts[-4:])
)


@hydra.main(version_base=None, config_path='../config', config_name='score')
def main(config: ScoreConfig) -> None:
    """Score the generations with `pseval.score` and save the scores.

    Args:
        config: The composed stage configuration.
    """
    generation_dir = pathlib.Path(config.generation_dir)
    generations = generation_dir / 'generations.parquet'
    path = pathlib.Path(config.output_dir) / 'scores.parquet'
    with pseval.GenerationsReader(generations) as reader:
        provenance, num_prefixes = reader.provenance, reader.num_prefixes
    console.banner(
        title='Scoring generated suffixes',
        fields={
            'generations': f'{generations} ({num_prefixes:,} prefixes)',
            'task': generation_dir.parts[-4],
            'model': provenance.model,
            'workers': config.workers if config.workers is not None else "pseval's default",
            'device': config.device,
            'scores': path,
        },
    )
    with console.step(message='Loading the task'):
        task = tasks.load(name=generation_dir.parts[-4], root=config.task_root)
    started = time.perf_counter()
    pseval.score(
        generations=generations,
        task=task,
        path=path,
        workers=config.workers,
        device=config.device,
    )
    print(
        f'Scored {num_prefixes:,} prefixes in {console.duration(time.perf_counter() - started)} '
        f'to {path}\n\nMeans',
        flush=True,
    )
    with pseval.ScoresReader(path) as reader:
        means = pseval.Summary.of(reader.read()).overall
    width = max(len(name) for name in means)
    for name, mean in means.items():
        print(f'  {name:<{width}}  {mean:.4f}')


if __name__ == '__main__':
    main()
