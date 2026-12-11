import dataclasses
import pathlib
from typing import Any

import hydra
import numpy as np
import omegaconf
import pseval
import torch
import wandb
from hydra.core import config_store
from torch.utils import data as torch_data

from suffix_uncertainty.data import codec as codec_lib
from suffix_uncertainty.data import collation, prefix_suffix, tasks
from suffix_uncertainty.models import checkpoint, network
from suffix_uncertainty.training import loop, validation
from suffix_uncertainty.training import setup as setup_lib


@dataclasses.dataclass
class TaskConfig:
    """A pseval task and the attributes the encoder reads of it.

    Attributes:
        name: pseval task name, such as `sepsis`.
        categorical_attributes: The case or event attributes read as categories.
        numeric_attributes: The case or event attributes read as numbers.
        log_scaled_attributes: The numeric attributes that go through log1p.
    """

    name: str = omegaconf.MISSING
    categorical_attributes: list[str] = dataclasses.field(default_factory=list)
    numeric_attributes: list[str] = dataclasses.field(default_factory=list)
    log_scaled_attributes: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class WandbConfig:
    """Where the run is logged.

    Attributes:
        project: The W&B project.
        mode: `online`, `offline`, or `disabled`.
    """

    project: str = omegaconf.MISSING
    mode: str = omegaconf.MISSING


@dataclasses.dataclass
class TrainConfig:
    """Settings of the train stage.

    Attributes:
        task: The task and the attributes the encoder reads.
        task_root: Local folder holding `<task>/`; None loads the task from the hub.
        model: The network, built with `hydra.utils.instantiate` given the codec's sizes.
        setup: How the network is trained, validated, and selected.
        wandb: Where the run is logged.
        output_dir: Folder the checkpoint is written to.
        seed: Seed of initialization, data order, dropout, and teacher forcing.
        device: The device the network trains on, such as `cuda`.
    """

    task: TaskConfig = omegaconf.MISSING
    task_root: str | None = None
    model: Any = omegaconf.MISSING
    setup: setup_lib.Setup = omegaconf.MISSING
    wandb: WandbConfig = omegaconf.MISSING
    output_dir: str = omegaconf.MISSING
    seed: int = 0
    device: str = 'cuda'


config_store.ConfigStore.instance().store(name='train_schema', node=TrainConfig)


class TrainingHooks:
    """Logs every step and validation to W&B and saves the network whenever its validation NLL
    is the lowest so far."""

    def __init__(
        self,
        *,
        run: wandb.Run,
        validator: validation.Validator,
        directory: pathlib.Path,
        codec: codec_lib.Codec,
        task_digest: str,
        model_config: dict[str, Any],
    ) -> None:
        """
        Args:
            run: The W&B run.
            validator: Validates the network after every epoch.
            directory: The folder the checkpoint is written to.
            codec: The codec the network is trained with.
            task_digest: The digest of the task.
            model_config: The resolved configuration that builds the network.
        """
        self.run = run
        self.validator = validator
        self.directory = directory
        self.codec = codec
        self.task_digest = task_digest
        self.model_config = model_config
        self.step = 0

    def on_step(self, *, step: int, loss: network.Loss, learning_rate: float) -> None:
        """Log the loss terms and the learning rate of a step.

        Args:
            step: The optimizer steps taken.
            loss: The loss of the step's batch.
            learning_rate: The learning rate of the step.
        """
        self.step = step
        self.run.log(
            data={f'train/{term}': value.item() for term, value in loss._asdict().items()}
            | {'train/learning_rate': learning_rate},
            step=step,
        )

    def on_epoch_end(
        self, *, epoch: int, suffix_network: network.SuffixNetwork, teacher_forcing: float
    ) -> None:
        """Validate the network, log the results, and save it when its NLL is the lowest so far.

        Args:
            epoch: The epochs completed.
            suffix_network: The network, holding the weights of the end of the epoch.
            teacher_forcing: The teacher forcing probability of the epoch.
        """
        record = self.validator.validate(epoch=epoch, suffix_network=suffix_network)
        self.run.log(
            data={
                'epoch': epoch,
                'train/teacher_forcing': teacher_forcing,
                'validation/nll/activity': record.activity_nll,
                'validation/nll/time': record.time_nll,
            }
            | {f'validation/{name}': value for name, value in record.metrics.items()},
            step=self.step,
        )
        print(
            f'epoch {epoch:>3}  validation NLL activity {record.activity_nll:.4f}  '
            f'time {record.time_nll:.4f}' + ('  saved' if record.improved else ''),
            flush=True,
        )
        if record.improved:
            checkpoint.save(
                directory=self.directory,
                suffix_network=suffix_network,
                codec=self.codec,
                task_digest=self.task_digest,
                model_config=self.model_config,
            )

    def should_stop(self) -> bool:
        """Whether the validation NLL stopped improving for `patience` validations.

        Returns:
            bool: True to stop training.
        """
        return self.validator.stopped


@hydra.main(version_base=None, config_path='../config', config_name='train')
def main(config: TrainConfig) -> None:
    """Train a network on a pseval task and save the weights with the lowest validation NLL.

    Args:
        config: The composed stage configuration.
    """
    task = tasks.load(name=config.task.name, root=config.task_root)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    setup: setup_lib.Setup = omegaconf.OmegaConf.to_object(config.setup)
    codec = codec_lib.Codec.fit(
        task=task,
        categorical_attributes=config.task.categorical_attributes,
        numeric_attributes=config.task.numeric_attributes,
        log_scaled_attributes=config.task.log_scaled_attributes,
    )
    model_config = omegaconf.OmegaConf.to_container(cfg=config.model, resolve=True)
    suffix_network = hydra.utils.instantiate(
        config=model_config,
        prefix_embedding=codec.prefix_embedding_sizes(),
        suffix_embedding={'vocabulary_size': codec.vocabulary_size},
        activity_head={'vocabulary_size': codec.vocabulary_size},
    ).to(device)
    parameters = sum(parameter.numel() for parameter in suffix_network.parameters())
    print(f'{parameters:,} parameters', flush=True)

    def batches(log: pseval.Log, *, shuffle: bool) -> torch_data.DataLoader:
        return torch_data.DataLoader(
            dataset=prefix_suffix.PrefixSuffixDataset(log=log, codec=codec),
            batch_size=setup.batch_size,
            shuffle=shuffle,
            collate_fn=collation.PrefixSuffixBatch.collate,
            generator=torch.Generator().manual_seed(config.seed),
        )

    directory = pathlib.Path(config.output_dir)
    run = wandb.init(
        project=config.wandb.project,
        mode=config.wandb.mode,
        name='/'.join(directory.parts[-3:]),
        dir=directory,
        config=omegaconf.OmegaConf.to_container(cfg=config, resolve=True),
    )
    try:
        loop.train(
            suffix_network=suffix_network,
            optimizer=torch.optim.AdamW(
                params=suffix_network.parameters(),
                lr=setup.optimizer.lr,
                betas=tuple(setup.optimizer.betas),
                weight_decay=setup.optimizer.weight_decay,
            ),
            batches=batches(log=task.train, shuffle=True),
            setup=setup,
            device=device,
            rng=np.random.default_rng(config.seed),
            hooks=TrainingHooks(
                run=run,
                validator=validation.Validator(
                    task=task,
                    codec=codec,
                    batches=batches(log=task.validation, shuffle=False),
                    setup=setup,
                    seed=config.seed,
                    device=device,
                ),
                directory=directory,
                codec=codec,
                task_digest=task.digest,
                model_config=model_config,
            ),
        )
    finally:
        run.finish()


if __name__ == '__main__':
    main()
