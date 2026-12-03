"""Runtime guard: P3 code must not open the test answers or the raw ratings.

The raw ratings file (data/source/) contains 2020-2021 interactions and the
test answers are locked until every design decision is frozen. `install()`
adds a Python audit hook, so ANY attempt to open those files from this
process (open(), pandas, numpy, os.open ...) raises PermissionError.
An audit hook cannot be removed once installed, which is the point.
"""
import os
import sys

BLOCKED_SUFFIXES = ("test_answers.jsonl",)
BLOCKED_PARTS = ("/data/source/", "XWines_Slim_150K_ratings", "XWines_Full")
_installed = False


def is_blocked(path):
    try:
        p = os.fsdecode(os.fspath(path))
    except TypeError:  # file descriptors etc.
        return False
    p = p.replace("\\", "/")
    return p.endswith(BLOCKED_SUFFIXES) or any(part in p for part in BLOCKED_PARTS)


def _hook(event, args):
    if event == "open" and args and is_blocked(args[0]):
        raise PermissionError(
            f"P3 guard: opening '{args[0]}' is not allowed in this phase "
            "(test answers / raw post-2019 ratings are locked).")


def install():
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
