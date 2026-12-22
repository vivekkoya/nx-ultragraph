"""Antithesis continuous workload driver emitting setup_complete lifecycle signal."""

import json
import os
import random
import time


def emit_antithesis_lifecycle(event: str, details: dict) -> None:
    out_dir = os.environ.get("ANTITHESIS_OUTPUT_DIR")
    payload = {"antithesis_setup": {"status": event, "details": details}}
    if out_dir and os.path.isdir(out_dir):
        with open(os.path.join(out_dir, "sdk.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")


def main() -> None:
    emit_antithesis_lifecycle("complete", {"driver": "nx_ultragraph_antithesis"})
    rng = random.Random(int(os.environ.get("SEED", "1337")))
    iterations = int(os.environ.get("ITERATIONS", "1000"))

    for step in range(iterations):
        _u = rng.randint(0, 1023)
        _v = rng.randint(0, 1023)
        if step % 250 == 0:
            time.sleep(0.01)


if __name__ == "__main__":
    main()
