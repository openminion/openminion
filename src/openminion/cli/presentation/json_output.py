import json
import sys
from typing import Any, TextIO


def print_json_payload(
    payload: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    default: Any | None = None,
    ensure_ascii: bool = False,
    stream: TextIO | None = None,
) -> None:
    target = sys.stdout if stream is None else stream
    line = (
        json.dumps(
            payload,
            indent=indent,
            sort_keys=sort_keys,
            default=default,
            ensure_ascii=ensure_ascii,
        )
        + "\n"
    )
    if not ensure_ascii:
        # Check representability strictly before the single write so lossy stream
        # policies (replace/ignore) cannot corrupt JSON and no partial write is retried.
        target_encoding = str(getattr(target, "encoding", "") or "").strip()
        if target_encoding:
            try:
                line.encode(target_encoding, errors="strict")
            except (UnicodeEncodeError, LookupError):
                line = (
                    json.dumps(
                        payload,
                        indent=indent,
                        sort_keys=sort_keys,
                        default=default,
                        ensure_ascii=True,
                    )
                    + "\n"
                )
    target.write(line)
