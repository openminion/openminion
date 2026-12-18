from __future__ import annotations

import getpass
import os


def local_operator_id() -> str:
    """Return the local OS identity used by operator-only CLI actions."""

    try:
        return f"local:{getpass.getuser()}"
    except (KeyError, OSError):
        # Raised when this uid has no passwd entry and `USER` / `LOGNAME` are
        # unset, as under `docker run --user 1000`: KeyError up to Python 3.12,
        # OSError from 3.13. Any other OSError, such as PermissionError, also
        # reaches this fallback.
        if not hasattr(os, "getuid"):
            raise
        return f"local:uid-{os.getuid()}"


__all__ = ["local_operator_id"]
