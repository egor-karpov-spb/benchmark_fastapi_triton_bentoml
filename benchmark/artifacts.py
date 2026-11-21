"""Run files use immutable JSON or one JSON object per line.

arrivals.jsonl records request ID, corpus ID, intended offset, and validation sampling.
requests.jsonl adds the terminal outcome, status, byte counts and timing diagnostics.
Request times are nanosecond offsets from measurement.json's monotonic origin.
Resource times are absolute monotonic nanoseconds from the shared Linux kernel.
Request body bytes are planned HTTP body bytes for a started operation, with a
separate flag for completion of the send. Response bytes count the received body.
"""

import json


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]
