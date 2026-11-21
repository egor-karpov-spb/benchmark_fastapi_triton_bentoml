import json
import time
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def keyed_counters(file):
    return {key: int(value) for key, value in map(str.split, file.read_text().splitlines())}


def sample_resources():
    sample = {"monotonic_ns": time.monotonic_ns()}
    try:
        sample.update({
            "boot_id": BOOT_ID.read_text().strip(),
            "cpu_stat": keyed_counters(CGROUP / "cpu.stat"),
            "cpu_max": (CGROUP / "cpu.max").read_text().strip(),
            "memory_current_bytes": int((CGROUP / "memory.current").read_text()),
            "memory_max": (CGROUP / "memory.max").read_text().strip(),
            "memory_events": keyed_counters(CGROUP / "memory.events"),
        })
    except (OSError, ValueError) as error:
        sample["error"] = str(error)
    return sample


if __name__ == "__main__":
    next_sample = time.monotonic()
    while True:
        print(json.dumps(sample_resources()), flush=True)
        next_sample += 1
        time.sleep(max(0, next_sample - time.monotonic()))
