import json
import pathlib
from typing import Any, NamedTuple

import pseval
import torch
from safetensors import torch as safetensors_torch
from torch import nn

from suffix_uncertainty.data.encoding import codec as codec_lib


class Checkpoint(NamedTuple):
    """A saved network, ready to be rebuilt.

    Attributes:
        state_dict: The weights.
        codec: The codec the network was trained with.
        model_config: The resolved configuration that builds the network, given the codec's
            sizes.
    """

    state_dict: dict[str, torch.Tensor]
    codec: codec_lib.Codec
    model_config: dict[str, Any]


def save(
    directory: pathlib.Path,
    *,
    suffix_network: nn.Module,
    codec: codec_lib.Codec,
    task_digest: str,
    model_config: dict[str, Any],
) -> None:
    """Write a network's weights, the configuration that builds it, the digest of its task, and
    its codec.

    Args:
        directory: The directory written into, created if it does not exist.
        suffix_network: The network.
        codec: The codec the network was trained with.
        task_digest: The digest of the task the network was trained on.
        model_config: The resolved configuration that builds the network.
    """
    directory.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(suffix_network.state_dict(), directory / 'model.safetensors')
    arguments = {'task_digest': task_digest, 'model': model_config}
    (directory / 'arguments.json').write_text(json.dumps(arguments, indent=2) + '\n')
    codec.save(directory / 'codec.json')


def load(directory: pathlib.Path, *, task: pseval.Task) -> Checkpoint:
    """Read a network written by `save`, on the CPU.

    Args:
        directory: The directory `save` wrote into.
        task: The task the network is used on.

    Returns:
        Checkpoint: The weights, the codec, and the configuration.

    Raises:
        ValueError: If the network was trained on another task.
    """
    arguments = json.loads((directory / 'arguments.json').read_text())
    if arguments['task_digest'] != task.digest:
        raise ValueError(f'{directory} was trained on another task than {task.recipe.name}')
    return Checkpoint(
        state_dict=safetensors_torch.load_file(directory / 'model.safetensors'),
        codec=codec_lib.Codec.load(directory / 'codec.json'),
        model_config=arguments['model'],
    )
