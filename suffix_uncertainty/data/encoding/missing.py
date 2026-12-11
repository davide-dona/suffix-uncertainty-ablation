import math
from typing import Any


def is_missing(value: Any) -> bool:
    """Whether an attribute value is absent.

    Args:
        value: A value read from a case or event attribute.

    Returns:
        bool: True for None and for a float NaN.
    """
    return value is None or (isinstance(value, float) and math.isnan(value))
