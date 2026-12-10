"""Raw-report pause and disconnect timing, separate from the process watchdog."""
import math

INPUT_HOLD_S = .15
DEFAULT_INPUT_TIMEOUT_S = 30.
MIN_INPUT_TIMEOUT_S = .5
MAX_INPUT_TIMEOUT_S = 60.


def input_timeout(value):
    if (isinstance(value, bool) or not math.isfinite(value) or
            not MIN_INPUT_TIMEOUT_S <= value <= MAX_INPUT_TIMEOUT_S):
        raise ValueError(f'input_timeout_s 必须在 [{MIN_INPUT_TIMEOUT_S}, {MAX_INPUT_TIMEOUT_S}] 秒内')
    return float(value)
