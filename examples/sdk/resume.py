"""SDK ``resume=True`` parity with CLI ``run --resume``."""

from __future__ import annotations

import argparse

from openminion import Agent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="resume-demo")
    args = parser.parse_args()

    with Agent(name="resume-demo", session_id=args.session) as first:
        one = first.run("first message")

    with Agent(name="resume-demo", session_id=args.session) as second:
        two = second.run("second message", resume=True)
        three = second.run("third message")

    print("resumed turn on turn 1 thread:", two.thread_id == one.thread_id)
    print("fresh turn on a new thread:", three.thread_id != one.thread_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
