"""FE reference chain for one tmcore configuration (CPU).

    python tools/fe_chain.py <config.toml> <output dir> [--am-max 20000]

Runs verification.chain.run_chain with the FE heat solve and the improved
obstacle solver (PDAS with the KKT-residual exit) to the end of the
configured load path.  Re-running the same command resumes a chain whose
output directory already holds committed steps.  The default AM cap 20000
is that of the reference chains of the article (unstable steps need up to a
few thousand alternations).  Run it on the CPU with one thread per chain:

    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL ...
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tmcore.config import load_config  # noqa: E402
from verification.chain import run_chain  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("out_dir")
    parser.add_argument("--am-max", type=int, default=20000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = run_chain(cfg, Path(args.out_dir), phase_solver="improved", name="chain",
                       am_max=args.am_max)
    print(result, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
