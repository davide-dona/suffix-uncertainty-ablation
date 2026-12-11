from typing import Protocol

import numpy as np
import torch
from torch.utils import data as torch_data

from suffix_uncertainty.models import dropout, network
from suffix_uncertainty.training import setup as setup_lib


class Hooks(Protocol):
    """What happens around training: logging, validation, checkpointing, and stopping."""

    def on_step(self, *, step: int, loss: network.Loss, learning_rate: float) -> None:
        """Called after every optimizer step.

        Args:
            step: The optimizer steps taken.
            loss: The loss of the step's batch.
            learning_rate: The learning rate of the step.
        """
        ...

    def on_epoch_end(
        self, *, epoch: int, suffix_network: network.SuffixNetwork, teacher_forcing: float
    ) -> None:
        """Called after every epoch.

        Args:
            epoch: The epochs completed.
            suffix_network: The network, holding the weights of the end of the epoch.
            teacher_forcing: The teacher forcing probability of the epoch.
        """
        ...

    def should_stop(self) -> bool:
        """Whether training stops after the epoch that just ended.

        Returns:
            bool: True to stop.
        """
        ...


def train(
    *,
    suffix_network: network.SuffixNetwork,
    optimizer: torch.optim.Optimizer,
    batches: torch_data.DataLoader,
    setup: setup_lib.Setup,
    device: torch.device,
    rng: np.random.Generator,
    hooks: Hooks,
) -> None:
    """Train for at most `setup.epochs` epochs, with dropout active at every step.

    Args:
        suffix_network: The network, on `device`.
        optimizer: Steps the parameters of `suffix_network`.
        batches: The train batches, reshuffled every epoch.
        setup: The training settings.
        device: The device the network is on.
        rng: Decides which decoding steps are teacher forced.
        hooks: Called after every step and every epoch.
    """
    total_steps = setup.epochs * len(batches)
    step = 0
    for epoch in range(setup.epochs):
        probability = setup.teacher_forcing.probability(epoch=epoch, epochs=setup.epochs)
        for batch in batches:
            batch = batch.to(device)
            targets = batch.targets(setup.target_length)
            forced = rng.random(size=targets.tokens.size(dim=1) - 1) < probability
            features = suffix_network(
                prefixes=batch.prefixes,
                targets=targets,
                sampling=dropout.Sampling.mc_dropout,
                forced=forced.tolist(),
            )
            loss = suffix_network.loss(
                features=features, targets=targets, weight_penalty=setup.weight_penalty
            )
            learning_rate = setup.optimizer.lr * setup.learning_rate.factor(
                step=step, total_steps=total_steps
            )
            for group in optimizer.param_groups:
                group['lr'] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters=suffix_network.parameters(), max_norm=setup.grad_clip_norm
            )
            optimizer.step()
            step += 1
            hooks.on_step(step=step, loss=loss, learning_rate=learning_rate)
        hooks.on_epoch_end(
            epoch=epoch + 1, suffix_network=suffix_network, teacher_forcing=probability
        )
        if hooks.should_stop():
            return
