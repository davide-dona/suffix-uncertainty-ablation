import pathlib

import pseval


def load(name: str, *, root: str | None) -> pseval.Task:
    """Load a pseval task from a local folder or from the Hugging Face Hub.

    Args:
        name: The task's name, such as `sepsis`.
        root: A local folder holding `<name>/`; None loads the published task.

    Returns:
        pseval.Task: The task.
    """
    if root is None:
        return pseval.Task.from_hub(name)
    return pseval.Task.from_directory(pathlib.Path(root) / name)
