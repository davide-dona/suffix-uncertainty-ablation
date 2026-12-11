import math
from typing import NamedTuple

import pseval
import torch
from torch.utils import data as torch_data

from suffix_uncertainty.data import codec as codec_lib
from suffix_uncertainty.models import adapter, dropout, network
from suffix_uncertainty.training import setup as setup_lib


class ValidationRecord(NamedTuple):
    """The result of one validation.

    Attributes:
        activity_nll: The mean negative log-likelihood of the validation activity targets.
        time_nll: The mean negative log-likelihood of the validation time targets.
        metrics: pseval's validation metrics, `<sampling>/<group>/<metric>`, empty on a
            validation that does not run them.
        improved: Whether the validation NLL is the lowest so far, so the weights are kept.
    """

    activity_nll: float
    time_nll: float
    metrics: dict[str, float]
    improved: bool


@torch.no_grad()
def negative_log_likelihoods(
    suffix_network: network.SuffixNetwork,
    batches: torch_data.DataLoader,
    *,
    target_length: int | None,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    """The teacher-forced negative log-likelihood of the validation targets under the one
    deterministic network, which does not depend on how the network samples.

    Args:
        suffix_network: The network, on `device`.
        batches: The validation batches.
        target_length: The suffix positions every prefix is scored on, None for all.
        seed: Seeds the heteroscedastic head's logit samples, so equal weights give equal NLLs.
        device: The device the network is on.

    Returns:
        tuple[float, float]: The mean NLL of the activity targets and of the time targets.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    sums = torch.zeros(2, device=device)
    counts = torch.zeros(2, device=device)
    for batch in batches:
        batch = batch.to(device)
        targets = batch.targets(target_length)
        features = suffix_network(
            prefixes=batch.prefixes,
            targets=targets,
            sampling=dropout.Sampling.deterministic,
            forced=[True] * (targets.tokens.size(dim=1) - 1),
        )
        likelihoods = suffix_network.negative_log_likelihoods(
            features=features, targets=targets, generator=generator
        )
        sums += torch.stack([likelihoods.activity.sum(), likelihoods.time.sum()])
        counts += torch.tensor([len(likelihoods.activity), len(likelihoods.time)], device=device)
    activity, time = (sums / counts).tolist()
    return activity, time


def metrics(
    suffix_network: network.SuffixNetwork,
    *,
    codec: codec_lib.Codec,
    task: pseval.Task,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """pseval's validation metrics under each setting of the epistemic switch, since one network
    serves both of its cells.

    Args:
        suffix_network: The network, on `device`.
        codec: The codec the network is trained with.
        task: The task whose validation split is scored.
        num_samples: The suffixes sampled per validation prefix.
        seed: The seed of the samples.
        device: The device the network is on and the metrics are computed on.

    Returns:
        dict[str, float]: Every metric's mean, keyed `<sampling>/<group>/<metric>`.
    """
    values = {}
    for sampling in dropout.Sampling:
        model = adapter.TorchSuffixModel(
            suffix_network=suffix_network,
            codec=codec,
            sampling=sampling,
            max_steps=task.max_suffix_length,
            seed=seed,
            device=device,
        )
        summary = pseval.validate(model=model, task=task, num_samples=num_samples, device=device)
        values |= {f'{sampling}/{name}': value for name, value in summary.overall.items()}
    return values


class Validator:
    """Validates a network after every epoch: the validation NLL alone selects the weights and
    stops training early, and pseval's metrics are reported every `metrics_interval` epochs."""

    def __init__(
        self,
        *,
        task: pseval.Task,
        codec: codec_lib.Codec,
        batches: torch_data.DataLoader,
        setup: setup_lib.Setup,
        seed: int,
        device: torch.device,
    ) -> None:
        """
        Args:
            task: The task.
            codec: The codec the network is trained with.
            batches: The validation batches.
            setup: The training settings.
            seed: The seed of every validation's randomness.
            device: The device the network is on.
        """
        self.task = task
        self.codec = codec
        self.batches = batches
        self.setup = setup
        self.seed = seed
        self.device = device
        self.best = math.inf
        self.validations_without_improvement = 0

    @property
    def stopped(self) -> bool:
        """Whether the validation NLL went `patience` validations without a significant
        improvement."""
        return self.validations_without_improvement >= self.setup.patience

    def validate(self, *, epoch: int, suffix_network: network.SuffixNetwork) -> ValidationRecord:
        """Validate the network at the end of an epoch.

        Args:
            epoch: The epochs completed.
            suffix_network: The network.

        Returns:
            ValidationRecord: The validation's results.

        Raises:
            ValueError: If the validation NLL is not finite.
        """
        activity_nll, time_nll = negative_log_likelihoods(
            suffix_network=suffix_network,
            batches=self.batches,
            target_length=self.setup.target_length,
            seed=self.seed,
            device=self.device,
        )
        nll = activity_nll + time_nll
        if not math.isfinite(nll):
            raise ValueError(f'The validation NLL is {nll} after epoch {epoch}')
        margin = abs(self.best) * self.setup.min_relative_improvement
        if math.isinf(self.best) or self.best - nll > margin:
            self.validations_without_improvement = 0
        else:
            self.validations_without_improvement += 1
        improved = nll < self.best
        self.best = min(self.best, nll)
        reported = (
            metrics(
                suffix_network=suffix_network,
                codec=self.codec,
                task=self.task,
                num_samples=self.setup.validation_samples,
                seed=self.seed,
                device=self.device,
            )
            if epoch % self.setup.metrics_interval == 0
            else {}
        )
        return ValidationRecord(
            activity_nll=activity_nll, time_nll=time_nll, metrics=reported, improved=improved
        )
