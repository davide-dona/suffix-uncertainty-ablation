import dataclasses
import logging
import math
import pathlib
import time
from typing import Any

import hydra
import numpy as np
import omegaconf
import pseval
import torch
import wandb
from hydra.core import config_store, hydra_config
from torch.utils import data as torch_data

from suffix_uncertainty import console
from suffix_uncertainty.data import collation, prefix_suffix, tasks
from suffix_uncertainty.data.encoding import codec as codec_lib
from suffix_uncertainty.models import checkpoint, dropout, network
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
    """Logs every step and validation to W&B and the terminal, and saves the network whenever its
    validation NLL is the lowest so far."""

    def __init__(
        self,
        *,
        run: wandb.Run,
        validator: validation.Validator,
        epochs: int,
        directory: pathlib.Path,
        codec: codec_lib.Codec,
        task_digest: str,
        model_config: dict[str, Any],
    ) -> None:
        """
        Args:
            run: The W&B run.
            validator: Validates the network after every epoch.
            epochs: The most epochs of the training, shown beside each epoch's number.
            directory: The folder the checkpoint is written to.
            codec: The codec the network is trained with.
            task_digest: The digest of the task.
            model_config: The resolved configuration that builds the network.
        """
        self.run = run
        self.validator = validator
        self.epochs = epochs
        self.directory = directory
        self.codec = codec
        self.task_digest = task_digest
        self.model_config = model_config
        self.step = 0
        self.epoch = 0
        self.best_epoch = 0
        self.best_nll = math.inf
        # The activity and time NLL summed over the epoch's steps, for the terminal.
        self.epoch_nll = np.zeros(2)
        self.epoch_steps = 0
        self.epoch_started = time.perf_counter()

    def on_step(self, *, step: int, loss: network.Loss, learning_rate: float) -> None:
        """Log the loss terms and the learning rate of a step.

        Args:
            step: The optimizer steps taken.
            loss: The loss of the step's batch.
            learning_rate: The learning rate of the step.
        """
        self.step = step
        terms = {term: value.item() for term, value in loss._asdict().items()}
        self.epoch_nll += (terms['activity'], terms['time'])
        self.epoch_steps += 1
        self.run.log(
            data={f'train/{term}': value for term, value in terms.items()}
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
        validation_nll = record.activity_nll + record.time_nll
        self.run.log(
            data={
                'epoch': epoch,
                'train/teacher_forcing': teacher_forcing,
                'val/activity': record.activity_nll,
                'val/time': record.time_nll,
                'val/total': validation_nll,
            }
            | {f'validation_{name}': value for name, value in record.metrics.items()},
            step=self.step,
        )
        if record.improved:
            checkpoint.save(
                directory=self.directory,
                suffix_network=suffix_network,
                codec=self.codec,
                task_digest=self.task_digest,
                model_config=self.model_config,
            )
            self.best_epoch = epoch
            self.best_nll = validation_nll
        # The epoch's time without pseval, which its own line reports.
        epoch_seconds = time.perf_counter() - self.epoch_started - record.metrics_seconds
        train_nll = self.epoch_nll.sum() / self.epoch_steps
        print(
            f'Epoch {epoch:>{len(str(self.epochs))}}/{self.epochs}  '
            f'train {train_nll:.4f}  val {validation_nll:.4f}  {console.duration(epoch_seconds)}',
            flush=True,
        )
        if record.metrics:
            kernel_scores = '  '.join(
                f'{sampling} kernel {record.metrics[f"joint/{sampling}/kernel_score"]:.4f}'
                for sampling in dropout.Sampling
            )
            print(
                f'  pseval  {kernel_scores}  scoring {console.duration(record.metrics_seconds)}',
                flush=True,
            )
        self.epoch = epoch
        self.epoch_nll = np.zeros(2)
        self.epoch_steps = 0
        self.epoch_started = time.perf_counter()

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
    # Hydra's logging lets through a line for every request the Hub client sends, through
    # either major version of httpx.
    for logger in ('httpx', 'httpx2'):
        logging.getLogger(logger).setLevel(logging.WARNING)
    setup: setup_lib.Setup = omegaconf.OmegaConf.to_object(config.setup)
    directory = pathlib.Path(config.output_dir)
    choices = hydra_config.HydraConfig.get().runtime.choices
    console.banner(
        title='Training a suffix network',
        fields={
            'output': directory,
            'task': config.task.name,
            'network': directory.parts[-2],
            'seed': config.seed,
            'device': config.device,
            'epochs': f'at most {setup.epochs}, stopping after {setup.patience} validations '
            f'without a {setup.min_relative_improvement:.2%} improvement of the NLL',
            'batch': f'{setup.batch_size} prefixes',
            'targets': 'whole suffixes'
            if setup.target_length is None
            else f'the first {setup.target_length} events of each suffix',
            'optimizer': f'AdamW, lr {setup.optimizer.lr} after '
            f'{setup.learning_rate.warmup_steps:,} warmup steps, cosine decay to '
            f'{setup.learning_rate.min_factor} of it, weight decay '
            f'{setup.optimizer.weight_decay}',
            'teacher forcing': f'{setup.teacher_forcing.start} to {setup.teacher_forcing.end} '
            f'over the first {setup.teacher_forcing.fraction:.0%} of the epochs',
            'metrics': f'pseval validation every {setup.metrics_interval} epochs, on at most '
            f'{setup.validation_prefixes:,} validation prefixes with '
            f'{setup.validation_samples} suffixes each',
        },
    )
    torch.manual_seed(config.seed)
    device = torch.device(config.device)

    with console.step(message='Loading the task'):
        task = tasks.load(name=config.task.name, root=config.task_root)
        print(f'  digest {task.digest}', flush=True)

    with console.step(message='Fitting the codec on the train split'):
        codec = codec_lib.Codec.fit(
            task=task,
            categorical_attributes=config.task.categorical_attributes,
            numeric_attributes=config.task.numeric_attributes,
            log_scaled_attributes=config.task.log_scaled_attributes,
        )
        print(f'  {codec.vocabulary_size} activity tokens', flush=True)

    with console.step(message=f'Building the network and moving it onto {config.device}'):
        model_config = omegaconf.OmegaConf.to_container(cfg=config.model, resolve=True)
        suffix_network = hydra.utils.instantiate(
            config=model_config,
            prefix_embedding=codec.prefix_embedding_sizes(),
            suffix_embedding={'vocabulary_size': codec.vocabulary_size},
            activity_head={'vocabulary_size': codec.vocabulary_size},
        ).to(device)
        parameters = sum(parameter.numel() for parameter in suffix_network.parameters())
        print(f'  {parameters:,} parameters', flush=True)

    def batches(log: pseval.Log, *, shuffle: bool) -> torch_data.DataLoader:
        return torch_data.DataLoader(
            dataset=prefix_suffix.PrefixSuffixDataset(log=log, codec=codec),
            batch_size=setup.batch_size,
            shuffle=shuffle,
            collate_fn=collation.PrefixSuffixBatch.collate,
            generator=torch.Generator().manual_seed(config.seed),
        )

    with console.step(message='Encoding the train split'):
        train_batches = batches(log=task.train, shuffle=True)
    with console.step(message='Encoding the validation split'):
        validation_batches = batches(log=task.validation, shuffle=False)
    print(
        f'Training on {len(train_batches.dataset):,} prefixes, {len(train_batches):,} steps an '
        f'epoch, and validating on {len(validation_batches.dataset):,} prefixes',
        flush=True,
    )

    run = wandb.init(
        project=config.wandb.project,
        mode=config.wandb.mode,
        name='/'.join(directory.parts[-3:]),
        group=f'{config.task.name}/{directory.parts[-2]}',
        job_type='train',
        tags=[
            config.task.name,
            choices['model/backbone'],
            choices['model/activity_head'],
            choices['setup'],
            f'seed_{config.seed}',
        ],
        dir=directory,
        config=omegaconf.OmegaConf.to_container(cfg=config, resolve=True),
    )
    # The per-epoch panels plot against the epoch; the lowest validation NLL selects the weights.
    run.define_metric(name='epoch')
    run.define_metric(name='val/*', step_metric='epoch')
    run.define_metric(name='validation_*', step_metric='epoch')
    run.define_metric(name='val/total', step_metric='epoch', summary='min')
    print(f'Logging to {run.url or config.wandb.mode}', flush=True)
    validator = validation.Validator(
        task=task,
        codec=codec,
        batches=validation_batches,
        setup=setup,
        seed=config.seed,
        device=device,
    )
    hooks = TrainingHooks(
        run=run,
        validator=validator,
        epochs=setup.epochs,
        directory=directory,
        codec=codec,
        task_digest=task.digest,
        model_config=model_config,
    )
    started = time.perf_counter()
    try:
        loop.train(
            suffix_network=suffix_network,
            optimizer=torch.optim.AdamW(
                params=suffix_network.parameters(),
                lr=setup.optimizer.lr,
                betas=tuple(setup.optimizer.betas),
                weight_decay=setup.optimizer.weight_decay,
            ),
            batches=train_batches,
            setup=setup,
            device=device,
            rng=np.random.default_rng(config.seed),
            hooks=hooks,
        )
    finally:
        run.finish()
    reason = (
        f'no significant improvement for {setup.patience} validations'
        if validator.stopped
        else 'reached the epoch limit'
    )
    print(
        f'Finished training after {hooks.epoch} epochs in '
        f'{console.duration(time.perf_counter() - started)} ({reason}); kept epoch '
        f'{hooks.best_epoch}, validation NLL {hooks.best_nll:.4f}, in {directory}',
        flush=True,
    )


if __name__ == '__main__':
    main()
