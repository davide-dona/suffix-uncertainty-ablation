from collections.abc import Sequence
from typing import NamedTuple

import torch
from jaxtyping import Float, Int64
from torch import nn

from suffix_uncertainty.data import collation
from suffix_uncertainty.data.encoding import events as events_lib
from suffix_uncertainty.models import dropout, embedding
from suffix_uncertainty.models import time_head as time_head_lib
from suffix_uncertainty.models.activity_heads import base as activity_head_base
from suffix_uncertainty.models.backbones import base as backbone_base


class Loss(NamedTuple):
    """The training objective of one batch and its terms.

    Attributes:
        total: The value to backpropagate, the sum of the other three.
        activity: The mean negative log-likelihood of the activity targets.
        time: The mean negative log-likelihood of the time targets.
        penalty: The weight penalty, the weighted sum of the squared parameters.
    """

    total: Float[torch.Tensor, '']
    activity: Float[torch.Tensor, '']
    time: Float[torch.Tensor, '']
    penalty: Float[torch.Tensor, '']


class NegativeLogLikelihoods(NamedTuple):
    """The negative log-likelihood of every target of a batch.

    Attributes:
        activity: One per activity target, PAD positions left out.
        time: One per time target, at the real suffix events.
    """

    activity: Float[torch.Tensor, ' K']
    time: Float[torch.Tensor, ' E']


class SampledSuffixes(NamedTuple):
    """Suffixes sampled for a batch of prefixes.

    Attributes:
        tokens: The activity tokens of every suffix, meaningful before its length only.
        times: The encoded times of every suffix, meaningful before its length only.
        lengths: The number of events of every suffix, EOS excluded.
    """

    tokens: Int64[torch.Tensor, 'B S L']
    times: Float[torch.Tensor, 'B S L']
    lengths: Int64[torch.Tensor, 'B S']


class SuffixNetwork(nn.Module):
    """An encoder-decoder that writes a suffix one event at a time.

    The encoder reads the prefix; the decoder starts from the last prefix event and predicts the
    activity and the time of every next event, until it emits EOS. Every forward call draws the
    dropout masks of its rows as values and passes them to the backbone.
    """

    def __init__(
        self,
        *,
        prefix_embedding: embedding.PrefixEmbedding,
        suffix_embedding: embedding.SuffixEmbedding,
        backbone: backbone_base.Backbone,
        activity_head: activity_head_base.ActivityHead,
        time_head: time_head_lib.TimeHead,
        mask_schedule: dropout.MaskSchedule,
    ) -> None:
        """
        Args:
            prefix_embedding: Embeds the prefix events the encoder reads.
            suffix_embedding: Embeds the events the decoder reads.
            backbone: The encoder and the decoder.
            activity_head: Predicts the next activity: the aleatoric switch.
            time_head: Predicts the time before the next event.
            mask_schedule: When sampling draws new decoder masks.
        """
        super().__init__()
        self.prefix_embedding = prefix_embedding
        self.suffix_embedding = suffix_embedding
        self.backbone = backbone
        self.activity_head = activity_head
        self.time_head = time_head
        self.mask_schedule = dropout.MaskSchedule(mask_schedule)

    def forward(
        self,
        prefixes: collation.Prefixes,
        targets: collation.Targets,
        *,
        sampling: dropout.Sampling,
        forced: Sequence[bool],
    ) -> Float[torch.Tensor, 'B T D']:
        """Compute the decoder features of every target position, one set of masks per row.

        Args:
            prefixes: The prefixes.
            targets: The tokens and times following each prefix.
            sampling: `mc_dropout` samples dropout masks, `deterministic` switches dropout off.
            forced: Whether each step after the first is teacher forced, `T - 1` flags. Entry
                `t` decides what step `t + 1` reads: the true event at position `t` if True, the
                most likely token and the mean time predicted at step `t` if False.

        Returns:
            torch.Tensor: The decoder features of every target position.
        """
        masks = self.backbone.sample_masks(
            rows=len(prefixes.lengths), sampling=sampling, generator=None
        )
        encoded = self.backbone.encode(
            prefixes=self.prefix_embedding(prefixes.events), lengths=prefixes.lengths, masks=masks
        )
        last_tokens, last_times = prefixes.last_events()
        if all(forced):
            # Step 0 reads the last prefix event and step t the target at position t - 1.
            tokens = torch.cat([last_tokens.unsqueeze(dim=1), targets.tokens[:, :-1]], dim=1)
            times = torch.cat([last_times.unsqueeze(dim=1), targets.times[:, :-1]], dim=1)
            return self.backbone.decode(
                inputs=self.suffix_embedding(tokens=tokens, times=times),
                encoded=encoded,
                masks=masks,
            )
        state = self.backbone.start(encoded=encoded, masks=masks)
        tokens, times = last_tokens, last_times
        outputs = []
        for position in range(targets.tokens.size(dim=1)):
            features, state = self.backbone.step(
                inputs=self.suffix_embedding(tokens=tokens, times=times), state=state, masks=masks
            )
            outputs.append(features)
            if position == len(forced):
                break
            if forced[position]:
                tokens, times = targets.tokens[:, position], targets.times[:, position]
            else:
                tokens = self.activity_head.most_likely(features)
                times = self.time_head.mean(features).detach()
        return torch.stack(outputs, dim=1)  # T x [B, D] -> [B, T, D]

    def negative_log_likelihoods(
        self,
        features: Float[torch.Tensor, 'B T D'],
        targets: collation.Targets,
        *,
        generator: torch.Generator | None,
    ) -> NegativeLogLikelihoods:
        """The negative log-likelihood of every activity and time target.

        Args:
            features: The decoder features of every target position.
            targets: The targets.
            generator: The source of the activity head's randomness, the global one when None.

        Returns:
            NegativeLogLikelihoods: The negative log-likelihoods.
        """
        scored = targets.tokens != events_lib.SpecialToken.PAD
        return NegativeLogLikelihoods(
            activity=self.activity_head.loss(
                features=features[scored], targets=targets.tokens[scored], generator=generator
            ),
            time=self.time_head.loss(
                features=features[targets.timed], targets=targets.times[targets.timed]
            ),
        )

    def loss(
        self,
        features: Float[torch.Tensor, 'B T D'],
        targets: collation.Targets,
        *,
        weight_penalty: float,
    ) -> Loss:
        """The training objective: the mean negative log-likelihoods of the activity and the time
        targets, plus `weight_penalty` times the sum of the squared parameters.

        Args:
            features: The decoder features of every target position.
            targets: The targets.
            weight_penalty: The weight of the sum of the squared parameters.

        Returns:
            Loss: The total to backpropagate and its terms.
        """
        likelihoods = self.negative_log_likelihoods(
            features=features, targets=targets, generator=None
        )
        activity, time = likelihoods.activity.mean(), likelihoods.time.mean()
        penalty = weight_penalty * sum(parameter.square().sum() for parameter in self.parameters())
        return Loss(
            total=activity + time + penalty,
            activity=activity.detach(),
            time=time.detach(),
            penalty=penalty.detach(),
        )

    @torch.no_grad()
    def sample_suffixes(
        self,
        prefixes: collation.Prefixes,
        *,
        num_samples: int,
        max_steps: int,
        sampling: dropout.Sampling,
        generator: torch.Generator | None,
    ) -> SampledSuffixes:
        """Sample `num_samples` suffixes per prefix, each one event at a time until EOS.

        Every suffix encodes its prefix under its own dropout masks. At every step it samples an
        activity from the activity head and a time from the time head, and the decoder reads
        both back at the next step.

        Args:
            prefixes: The prefixes, `B` of them.
            num_samples: The number of suffixes sampled for each prefix, `S`.
            max_steps: The most events a suffix holds, EOS excluded.
            sampling: `mc_dropout` samples dropout masks, `deterministic` switches dropout off.
            generator: The source of randomness, the global one when None.

        Returns:
            SampledSuffixes: The suffixes, `L = max_steps`.
        """
        batch_size = len(prefixes.lengths)
        rows, device = batch_size * num_samples, prefixes.lengths.device
        prefixes = prefixes.repeat_interleave(num_samples)
        masks = self.backbone.sample_masks(rows=rows, sampling=sampling, generator=generator)
        encoded = self.backbone.encode(
            prefixes=self.prefix_embedding(prefixes.events), lengths=prefixes.lengths, masks=masks
        )
        state = self.backbone.start(encoded=encoded, masks=masks)
        tokens, times = prefixes.last_events()
        sampled_tokens = torch.full((rows, max_steps), events_lib.SpecialToken.PAD, device=device)
        sampled_times = torch.zeros((rows, max_steps), device=device)
        lengths = torch.full((rows,), max_steps, device=device)
        # The row of the outputs of every suffix still decoding.
        live = torch.arange(rows, device=device)
        redraw = (
            sampling is dropout.Sampling.mc_dropout
            and self.mask_schedule is dropout.MaskSchedule.per_step
        )
        for position in range(max_steps):
            if redraw:
                masks = self.backbone.sample_masks(
                    rows=len(live), sampling=sampling, generator=generator
                )
            features, state = self.backbone.step(
                inputs=self.suffix_embedding(tokens=tokens, times=times), state=state, masks=masks
            )
            tokens = self.activity_head.sample(features=features, generator=generator)
            times = self.time_head.sample(features=features, generator=generator)
            sampled_tokens[live, position] = tokens
            sampled_times[live, position] = times
            ended = tokens == events_lib.SpecialToken.EOS
            lengths[live[ended]] = position
            continuing = (~ended).nonzero().squeeze(dim=1)
            if len(continuing) == 0:
                break
            live, tokens, times = live[continuing], tokens[continuing], times[continuing]
            state, masks = state.select(continuing), masks.select(continuing)
        # [B * S, L] -> [B, S, L]
        return SampledSuffixes(
            tokens=sampled_tokens.view(batch_size, num_samples, max_steps),
            times=sampled_times.view(batch_size, num_samples, max_steps),
            lengths=lengths.view(batch_size, num_samples),
        )
