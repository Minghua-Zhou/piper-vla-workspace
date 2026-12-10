"""Fresh, sequenced messages for the two-process application watchdog."""
import json
import math
import time


class Lease:
    def __init__(self, session, timeout=0.3):
        self.session = session
        self.timeout = timeout
        self.sequence = -1
        self.received = None
        self.payload = None

    def accept(self, data, now, wall_ns=None):
        try:
            value = json.loads(data)
            age = ((time.time_ns() if wall_ns is None else wall_ns) - value['stamp_ns']) / 1e9
            seq = value['seq']
            if (value['session'] != self.session or type(seq) is not int or seq <= self.sequence or
                not math.isfinite(age) or not -0.05 <= age <= self.timeout):
                return False
        except (ValueError, TypeError, KeyError, OverflowError):
            return False
        self.sequence = seq
        self.received = now
        self.payload = value
        return True

    def fresh(self, now):
        return self.received is not None and 0 <= now - self.received <= self.timeout


def packet(session, seq, **fields):
    return json.dumps(dict(session=session, seq=seq, stamp_ns=time.time_ns(), **fields), allow_nan=False)
