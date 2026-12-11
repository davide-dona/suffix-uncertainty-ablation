import dataclasses
import pathlib
import time

import hydra
import omegaconf
import pseval
import torch
from hydra.core import config_store

from suffix_uncertainty import console
from suffix_uncertainty.data import tasks
from suffix_uncertainty.models import adapter, checkpoint, dropout


@dataclasses.dataclass
class GenerateConfig:
    """Settings of the generate stage.

    Attributes:
        train_dir: Checkpoint folder written by the train stage, `.../<task>/<network>/seed_<n>`.
        task_root: Local folder holding `<task>/`; None loads the task from the hub.
        output_dir: Folder `generations.parquet` is written to.
        sampling: Epistemic switch, `mc_dropout` or `deterministic`.
        num_samples: Suffix samples per test prefix.
        seed: Seed of the model's samples.
        batch_size: Prefixes per `sample` call; each holds `num_samples` rows at once.
        device: The device the network samples on, such as `cuda`.
    """

    train_dir: str = omegaconf.MISSING
    task_root: str | None = None
    output_dir: str = omegaconf.MISSING
    sampling: dropout.Sampling = omegaconf.MISSING
    num_samples: int = 100
    seed: int = 42
    batch_size: int = 64
    device: str = 'cuda'


config_store.ConfigStore.instance().store(name='generate_schema', node=GenerateConfig)
# The run path `<task>/<network>/seed_<n>` of a training folder, which the outputs mirror.
omegaconf.OmegaConf.register_new_resolver(
    'run_path', lambda directory: '/'.join(pathlib.Path(directory).parts[-3:])
)


@hydra.main(version_base=None, config_path='../config', config_name='generate')
def main(config: GenerateConfig) -> None:
    """Sample suffixes for every test prefix with `pseval.generate` and save the generations.

    Args:
        config: The composed stage configuration.
    """
    train_dir = pathlib.Path(config.train_dir)
    task_name, network_name, _ = train_dir.parts[-3:]
    path = pathlib.Path(config.output_dir) / 'generations.parquet'
    console.banner(
        title='Generating suffixes',
        fields={
            'checkpoint': train_dir,
            'task': task_name,
            'network': network_name,
            'sampling': config.sampling,
            'samples': f'{config.num_samples} suffixes per prefix',
            'batch': f'{config.batch_size} prefixes',
            'seed': config.seed,
            'device': config.device,
            'generations': path,
        },
    )
    with console.step(message='Loading the task'):
        task = tasks.load(name=task_name, root=config.task_root)
    device = torch.device(config.device)
    with console.step(message=f'Loading the checkpoint and moving it onto {config.device}'):
        saved = checkpoint.load(directory=train_dir, task=task)
        codec = saved.codec
        suffix_network = hydra.utils.instantiate(
            config=saved.model_config,
            prefix_embedding=codec.prefix_embedding_sizes(),
            suffix_embedding={'vocabulary_size': codec.vocabulary_size},
            activity_head={'vocabulary_size': codec.vocabulary_size},
        )
        suffix_network.load_state_dict(saved.state_dict)
        suffix_network.to(device)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    pseval.generate(
        model=adapter.TorchSuffixModel(
            suffix_network=suffix_network,
            codec=codec,
            sampling=config.sampling,
            max_steps=task.max_suffix_length,
            seed=config.seed,
            device=device,
        ),
        task=task,
        path=path,
        model_name=f'{network_name}-{config.sampling}',
        num_samples=config.num_samples,
        batch_size=config.batch_size,
    )
    print(
        f'Wrote the generations in {console.duration(time.perf_counter() - started)} to {path}',
        flush=True,
    )
    if device.type == 'cuda':
        print(f'Peak CUDA memory {torch.cuda.max_memory_allocated(device) / 1024**2:.1f} MiB')


if __name__ == '__main__':
    main()
