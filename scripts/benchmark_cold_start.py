import json
import time
import subprocess
import statistics

from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]

URL = "http://127.0.0.1:18000/ready"

RUNS = 3

results = []

for run in range(1, RUNS + 1):

    print(f"\nCold-start run {run}/{RUNS}")

    started = time.perf_counter()

    subprocess.run(
        ["docker", "compose", "restart", "api"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL
    )

    deadline = started + 180

    while time.perf_counter() < deadline:

        try:
            with urlopen(URL, timeout=3) as response:
                payload = json.load(response)

            if payload.get("assessment_ready") is True:

                elapsed = time.perf_counter() - started

                result = {
                    "run": run,
                    "ready_seconds": round(elapsed, 4),
                    "assessment_ready": True,
                    "evidence_initialized": payload.get(
                        "evidence_initialized"
                    )
                }

                results.append(result)

                print(json.dumps(result, indent=2))

                break

        except Exception:
            pass

        time.sleep(0.25)

    else:
        raise RuntimeError(
            f"Readiness timeout on run {run}"
        )


times = [r["ready_seconds"] for r in results]

summary = {
    "runs": results,
    "mean_seconds": statistics.mean(times),
    "median_seconds": statistics.median(times),
    "min_seconds": min(times),
    "max_seconds": max(times),
    "scope": (
        "Container restart to assessment readiness; "
        "excludes image build, download and lazy "
        "evidence initialization."
    )
}

output = (
    ROOT / "reports" / "verification"
    / "container_cold_start.json"
)

output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(json.dumps(summary, indent=2))

print("\n===== COLD-START SUMMARY =====")
print(json.dumps(summary, indent=2))
