import numpy as np
import pseval

# The features derived from the timestamps of every case, offered to the encoder as numeric
# attributes. The calendar features are cyclical, so the encoder reads Sunday next to Monday and
# midnight next to midnight.
CASE_ELAPSED_MINUTES = 'case_elapsed_minutes'
WEEKDAY_SIN = 'weekday_sin'
WEEKDAY_COS = 'weekday_cos'
TIME_OF_DAY_SIN = 'time_of_day_sin'
TIME_OF_DAY_COS = 'time_of_day_cos'
NAMES = (CASE_ELAPSED_MINUTES, WEEKDAY_SIN, WEEKDAY_COS, TIME_OF_DAY_SIN, TIME_OF_DAY_COS)
# The derived features whose values are spread over orders of magnitude.
LOG_SCALED = (CASE_ELAPSED_MINUTES,)


def derive(case: pseval.Case) -> dict[str, np.ndarray]:
    """Derive the elapsed time and the calendar position of every event of a case.

    Args:
        case: The case, or a prefix of it.

    Returns:
        dict[str, np.ndarray]: `[L]` float64 values of each feature of `NAMES`, by name.
    """
    days = case.timestamps.astype('datetime64[D]')
    # 1970-01-01 was a Thursday, so shifting by 3 days makes Monday weekday 0.
    weekday = (days.astype(np.int64) + 3) % 7
    seconds = (case.timestamps - days) / np.timedelta64(1, 's')
    weekday_angle = 2 * np.pi * weekday / 7
    time_of_day_angle = 2 * np.pi * seconds / 86_400
    return {
        CASE_ELAPSED_MINUTES: (case.timestamps - case.start) / np.timedelta64(1, 'm'),
        WEEKDAY_SIN: np.sin(weekday_angle),
        WEEKDAY_COS: np.cos(weekday_angle),
        TIME_OF_DAY_SIN: np.sin(time_of_day_angle),
        TIME_OF_DAY_COS: np.cos(time_of_day_angle),
    }
