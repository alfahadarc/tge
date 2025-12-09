import subprocess
import re
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

# === CONFIG ===
PYTHON_BIN = "python"   # or "python3" if needed
GRAPHMATCH_SCRIPT = "graphMatching.py"

DATASETS = [
    # "cora",
    "maayan",
    "moreno",
    # "pgp",
    "powergrid",
    # "tntp",
]

# LEVELS = [0]
LEVELS = [0, 0.05]

EXTRA_ARGS = [
    "--model", "uniform",
    "--algorithm", "approxNN",
    "--eval_interval", "5",
]

LOG_DIR = "logs"


def run_single(dataset, level):
    """Run graphMatching.py for one (dataset, level) and save logs."""
    os.makedirs(LOG_DIR, exist_ok=True)

    cmd = [
        PYTHON_BIN,
        GRAPHMATCH_SCRIPT,
        "--dataset", dataset,
        "--level", str(level),
    ] + EXTRA_ARGS

    print(f"\n[RUN] {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    stdout = result.stdout
    stderr = result.stderr

    # --- Write log file ---
    log_path = os.path.join(LOG_DIR, f"{dataset}_level{level}.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("COMMAND:\n")
        f.write(" ".join(cmd) + "\n\n")
        f.write(f"RETURN CODE: {result.returncode}\n\n")
        f.write("===== STDOUT =====\n")
        f.write(stdout)
        f.write("\n\n===== STDERR =====\n")
        f.write(stderr or "")
    print(f"[LOG] Saved log to {log_path}")

    if result.returncode != 0:
        print(f"[ERROR] {dataset}, level={level} exited with code {result.returncode}")
        return {
            "dataset": dataset,
            "level": level,
            "hit5": None,
            "hit10": None,
            "stdout": stdout,
            "stderr": stderr,
            "log_path": log_path,
        }

    # --- Parse hit@5 / hit@10 from stdout (adjust regex if needed) ---
    hit5 = None
    hit10 = None

    m5 = re.search(r"hit@5\s*[:=]\s*([0-9.]+)", stdout)
    if m5:
        hit5 = float(m5.group(1))

    m10 = re.search(r"hit@10\s*[:=]\s*([0-9.]+)", stdout)
    if m10:
        hit10 = float(m10.group(1))

    if hit5 is None or hit10 is None:
        print(f"[WARN] Could not parse hit@5/hit@10 for {dataset}, level={level}")
        # No need to print stdout here since it's already in the log

    return {
        "dataset": dataset,
        "level": level,
        "hit5": hit5,
        "hit10": hit10,
        "stdout": stdout,
        "stderr": stderr,
        "log_path": log_path,
    }


def run_level_parallel(level):
    """Run all datasets for one perturbation level in parallel."""
    print(f"\n======================")
    print(f"  LEVEL {level} (parallel)")
    print(f"======================")

    results = []
    with ThreadPoolExecutor(max_workers=1) as ex:
        future_to_cfg = {
            ex.submit(run_single, ds, level): (ds, level)
            for ds in DATASETS
        }

        for fut in as_completed(future_to_cfg):
            ds, lvl = future_to_cfg[fut]
            try:
                res = fut.result()
                results.append(res)
            except Exception as e:
                print(f"[EXCEPTION] {ds}, level={lvl}: {e}")

    return results


def main():
    all_results = []

    for level in LEVELS:
        results = run_level_parallel(level)
        all_results.extend(results)

    print("\n====================== SUMMARY ======================")
    print(f"{'DATASET':<15} {'LEVEL':<7} {'hit@5':<10} {'hit@10':<10} {'LOG FILE'}")
    print("---------------------------------------------------------------")
    for res in sorted(all_results, key=lambda x: (x["level"], x["dataset"])):
        hit5 = "N/A" if res["hit5"] is None else f"{res['hit5']:.4f}"
        hit10 = "N/A" if res["hit10"] is None else f"{res['hit10']:.4f}"
        log_path = res.get("log_path", "")
        print(f"{res['dataset']:<15} {res['level']:<7} {hit5:<10} {hit10:<10} {log_path}")
    print("====================================================")


if __name__ == "__main__":
    main()
