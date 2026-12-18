"""Select four idle physical GPUs for the nightly multirank suite."""
import os
import subprocess
import time


def query(fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=60)
    return [line.strip() for line in output.splitlines() if line.strip()]


def candidates(inventory, requested, visible):
    # Use UUIDs for CUDA too, so that CUDA enumeration order cannot change
    # which physical devices the launcher uses after nvidia-smi checked them.
    devices = {}
    for row in inventory:
        index, uuid = map(str.strip, row.split(","))
        if not index.isdigit() or not uuid.startswith("GPU-"):
            raise ValueError(f"Invalid GPU inventory row: {row}")
        devices[index] = devices[uuid] = uuid

    def resolve(spec):
        if spec is None:
            return list(dict.fromkeys(devices.values()))
        try:
            return [devices[item.strip()] for item in spec.split(",")]
        except KeyError as exc:
            raise ValueError(f"Unknown GPU {exc} in {spec!r}") from exc

    allowed = resolve(visible)
    pool = resolve(requested) if requested else allowed
    if not set(pool).issubset(allowed):
        raise ValueError("VVM_TEST_GPUS includes devices outside CUDA_VISIBLE_DEVICES")
    if len(set(pool)) != len(pool) or len(pool) < 4:
        raise ValueError("Nightly requires at least four distinct physical GPUs")
    return pool


def wait_for_gpus(pool, timeout):
    deadline = time.monotonic() + timeout
    while True:
        busy = set(query("compute-apps=gpu_uuid"))
        if any(not gpu.startswith("GPU-") for gpu in busy):
            raise ValueError("nvidia-smi did not return physical GPU UUIDs")
        idle = [gpu for gpu in pool if gpu not in busy]
        if len(idle) >= 4:
            return ",".join(idle[:4])
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Only {len(idle)} of {len(pool)} GPUs free after {timeout}s")
        print(f"{len(idle)} of {len(pool)} GPUs free, waiting for four", flush=True)
        time.sleep(min(30, remaining))


def main():
    pool = candidates(query("gpu=index,uuid"), os.getenv("VVM_TEST_GPUS"),
                      os.getenv("CUDA_VISIBLE_DEVICES"))
    selected = wait_for_gpus(pool, 7200)
    print(f"Selected {selected}")
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        print(f"VVM_TEST_GPUS={selected}", file=env)
        print(f"CUDA_VISIBLE_DEVICES={selected}", file=env)


if __name__ == "__main__":
    main()
