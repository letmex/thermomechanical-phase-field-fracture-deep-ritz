"""Locations of the data record behind the figures and tables of the article.

The figure scripts read their input from the unpacked data record (layout in
its README.md) and write the figures to a separate folder:

    TM_DATA_ROOT    folder of the data record (default: data_record/ in the
                    repository root)
    TM_FIGURE_DIR   output folder of the figures (default: figures/); the PNG
                    previews and the numbers shown in each figure (JSON) go to
                    its subfolder preview/
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TM_DATA_ROOT", ROOT / "data_record"))
FIGURE_DIR = Path(os.environ.get("TM_FIGURE_DIR", ROOT / "figures"))
PREVIEW_DIR = FIGURE_DIR / "preview"

FE = DATA / "fe"                        # finite element reference chains
FE_MICRO = FE / "microstructures"       # chains of the further copper microstructures
NETWORK = DATA / "network"              # deep Ritz runs
PUBLIC = DATA / "public_code"           # stopping-rule study in a public deep Ritz code
ANALYSIS = DATA / "analysis"            # replays and model-problem series
CACHE = DATA / "cache"                  # energies recomputed from the stored fields
