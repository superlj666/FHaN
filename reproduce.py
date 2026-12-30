"""Produce the paper's numerical results and figures without raw data or PyTorch."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--runs", type=Path, help="Replace the 648 archived linear-head trajectories")
    parser.add_argument("--timing", type=Path, help="Replace the 10 archived GPU measurements")
    parser.add_argument("--mlp-records", type=Path, help="Replace the archived MLP validation and test logs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for module, options in (
        ("analysis", {"--runs": args.runs, "--timing": args.timing}),
        ("mlp", {"--records": args.mlp_records}),
        ("theory", {}),
    ):
        command = [sys.executable, ROOT / module / "reproduce.py", "--out", args.out]
        for flag, value in options.items():
            if value is not None:
                command.extend([flag, value])
        subprocess.run(command, check=True)
    shutil.copyfile(ROOT / "diagram" / "flow.pdf", args.out / "flow.pdf")
    print(f"Paper tables and figures are in {args.out.resolve()}")


if __name__ == "__main__":
    main()
