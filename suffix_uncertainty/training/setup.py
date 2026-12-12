import dataclasses
import math


@dataclasses.dataclass
class OptimizerSettings:
    """The settings of the AdamW optimizer.

    Attributes:
        lr: The peak learning rate.
        betas: The decay rates of the first and second moment estimates.
        weight_decay: The decoupled weight decay.
    """

    lr: float
    betas: list[float]
    weight_decay: float


@dataclasses.dataclass
class LearningRateSchedule:
    """A linear warmup to the peak learning rate, then a cosine decay to `min_factor` of it.

    Attributes:
        warmup_steps: The optimizer steps of the warmup, 0 for none.
        min_factor: The fraction of the peak the decay ends at, 1 for a constant learning rate.
    """

    warmup_steps: int
    min_factor: float

    def factor(self, step: int, total_steps: int) -> float:
        """The fraction of the peak learning rate at a step.

        Args:
            step: The optimizer step, counted from 0.
            total_steps: The optimizer steps of the whole training.

        Returns:
            float: The multiplier of the peak learning rate.
        """
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(total_steps - self.warmup_steps, 1)
        cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return self.min_factor + (1 - self.min_factor) * cosine


@dataclasses.dataclass
class TeacherForcing:
    """How often the decoder reads the true previous event instead of its own prediction, over
    training. The probability falls in a straight line from `start` to `end` over the first
    `fraction` of the epochs, then stays at `end`.

    Attributes:
        start: The probability in the first epoch.
        end: The probability once the decline is over.
        fraction: The share of the epochs the decline lasts.
    """

    start: float
    end: float
    fraction: float

    def probability(self, epoch: int, epochs: int) -> float:
        """The teacher forcing probability of one epoch.

        Args:
            epoch: The epoch, counted from 0.
            epochs: The number of epochs of the training.

        Returns:
            float: The probability that a decoding step reads the true previous event.
        """
        progress = epoch / (self.fraction * epochs)
        return max(self.end, self.start - (self.start - self.end) * progress)


@dataclasses.dataclass
class Setup:
    """How a network is trained, validated, and selected.

    Attributes:
        optimizer: The optimizer settings.
        learning_rate: The learning-rate schedule.
        teacher_forcing: The teacher forcing schedule.
        target_length: The suffix positions every prefix is trained and validated on, EOS past
            the end of the case; None trains on every suffix whole.
        batch_size: The prefixes of a batch.
        epochs: The most passes over the train prefixes.
        weight_penalty: The weight of the sum of the squared parameters in the loss.
        grad_clip_norm: The largest norm of the gradient, which is rescaled when longer.
        patience: The validations without a significant improvement that stop training.
        min_relative_improvement: The share by which the validation NLL must fall below its value
            at the last significant improvement to count as the next one.
        validation_samples: The suffixes per validation prefix `pseval.validate` samples.
        validation_prefixes: The validation prefixes `pseval.validate` scores, the same seeded
            subset on every run; the NLL reads the whole validation split.
        score_batch_size: The forecasts per signature kernel solve of `pseval.validate`.
        metrics_interval: The epochs between two runs of `pseval.validate`.
    """

    optimizer: OptimizerSettings
    learning_rate: LearningRateSchedule
    teacher_forcing: TeacherForcing
    target_length: int | None
    batch_size: int
    epochs: int
    weight_penalty: float
    grad_clip_norm: float
    patience: int
    min_relative_improvement: float
    validation_samples: int
    validation_prefixes: int
    score_batch_size: int
    metrics_interval: int
