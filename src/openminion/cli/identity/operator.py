from __future__ import annotations

import getpass
import os


def local_operator_id() -> str:
    """Return the local OS identity used by operator-only CLI actions."""

    try:
        return f"local:{getpass.getuser()}"
    except (KeyError, OSError):
        # No passwd entry for this uid and no `USER` / `LOGNAME`, as under
        # `docker run --user 1000`: KeyError up to Python 3.12, OSError from 3.13.
        if not hasattr(os, "getuid"):
            raise
        return f"local:uid-{os.getuid()}"


__all__ = ["local_operator_id"]
