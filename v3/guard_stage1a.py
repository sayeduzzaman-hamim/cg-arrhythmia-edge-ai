"""Runtime guard for STEP-1A: blocks direct calls to wfdb.rdrecord."""

import wfdb


def _forbid_signal_load(*args, **kwargs):
    raise RuntimeError("signal loading forbidden in STEP-1A")


wfdb.rdrecord = _forbid_signal_load
