#run simulator.py autoplay benchmarks and log results to results.csv
import argparse
import csv
import datetime
from html import parser
import re
import subprocess
import sys
from pathlib import Path

LOG_PATH = Path("logs")
RESULTS_PATH = Path("results.csv")
CSV_HEADER = [
    "timestamp",
    "commit",
    "note",
    "player_1",
    "player_2",
    "games",
    "strict",
    "extra_flags",
    "elapsed_s",
    "summary_snippet",
    "raw_log",
]
def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "no-git"

def extract_summary(stdout: str) -> str:
    """Grab the last non-empty summary lines from simulator.py output."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    useful = [ln for ln in lines if not ln.startswith("WARNING: not available")]
    return " | ".join(useful[-4:]) if useful else "no output"

def main():
    parser = argparse.ArgumentParser(description="Run & log simulator.py benchmarks")
    parser.add_argument("--p1", default="student_agent", help="Player 1 agent or py path")
    parser.add_argument("--p2", default="random_agent", help="Player 2 agent or py path")
    parser.add_argument("--runs", type=int, default=20, help="Total games (even number for pairs)")
    parser.add_argument("--strict", action="store_true", help="--strict to simulator.py")
    parser.add_argument("--note", required=True, help="description of experiment and what changed")
    parser.add_argument("--seed",type=int, default=None)
    parser.add_argument("--obstacle", type=str, default=None, help="e.g. 1,1")
    parser.add_argument("--removed", type=str, default=None, choices=["S","M", "L"])
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "simulator.py",
        "--player_1", args.p1,
        "--player_2", args.p2,
        "--autoplay",
        "--autoplay_runs", str(args.runs),
    ]
    extra_flags = []
    if args.strict:
        cmd.append("--strict")
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
        extra_flags.append(f"--seed {args.seed}")
    if args.obstacle is not None:
        cmd+=["--obstacle", args.obstacle]
        extra_flags.append(f"--obstacle {args.obstacle}")
    if args.removed is not None:
        cmd += ["--removed", args.removed]
        extra_flags.append(f"rem={args.removed}")

    print("Running command:", " ".join(cmd))
    start_time = datetime.datetime.now()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = (datetime.datetime.now() - start_time).total_seconds()

    full_output = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    print(full_output)

    LOG_PATH.mkdir(exist_ok=True)
    timestamp = start_time.strftime("%Y%m%d_%H%M%S")
    safe_p1 = re.sub(r"[^a-zA-Z0-9_-]", "_", args.p1)
    safe_p2 = re.sub(r"[^a-zA-Z0-9_-]", "_", args.p2)
    raw_log_path = LOG_PATH / f"{timestamp}_{safe_p1}_vs_{safe_p2}.txt"
    raw_log_path.write_text(full_output, encoding="utf-8")

    write_header = not RESULTS_PATH.exists()
    with RESULTS_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_HEADER)
        writer.writerow([
            start_time.isoformat(timespec="seconds"),
            get_git_commit(),
            args.note,
            args.p1,
            args.p2,
            args.runs,
            args.strict,
            " ".join(extra_flags),
            f"{elapsed:.1f}",
            extract_summary(proc.stdout),
            str(raw_log_path),
        ])

        print(f"\nLogged to {RESULTS_PATH} (raw output: {raw_log_path})")
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
