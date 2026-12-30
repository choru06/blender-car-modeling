"""Answers that are kept. The desk asks the same questions again and again, with one line changed: what is asked about lines that did not change was answered before.

Off, everything is worked out as ever. What is kept is found by the very numbers it was asked with, so it can never be out of date."""

from collections import OrderedDict
from functools import wraps
import pickle

import numpy as np

ON, ROOM = False, 60000  # answers
BOOK = OrderedDict()


def on(yes=True):
    global ON
    ON = yes
    if not yes:
        BOOK.clear()


def sign(x):
    """Numbers by their bytes, all else by what it says"""
    if isinstance(x, np.ndarray):
        return x.shape, x.dtype.str, x.tobytes()
    if isinstance(x, (list, tuple)):
        return tuple(sign(y) for y in x)
    if isinstance(x, dict):
        return tuple((k, sign(v)) for k, v in x.items())
    return x


def ask(key, work):
    """The answer to this question, from the book or worked out"""
    if not ON:
        return work()
    if key in BOOK:
        BOOK.move_to_end(key)
        return pickle.loads(BOOK[key])  # a copy: whoever gets it may change it
    out = work()
    BOOK[key] = pickle.dumps(out, 5)
    if len(BOOK) > ROOM:
        for _ in range(ROOM // 10):
            BOOK.popitem(last=False)
    return out


def kept(f):
    """For work that depends on nothing but what it is given"""

    @wraps(f)
    def same(*a, **k):
        return ask((f.__module__, f.__name__, sign(a), sign(k)), lambda: f(*a, **k)) if ON else f(*a, **k)

    return same
