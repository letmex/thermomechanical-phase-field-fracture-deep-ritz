"""Path bootstrap for the verification subpackage.

The verification tools import tmcore (allowed; tmcore never imports
verification).  Importing this module makes ``import tmcore`` work from any
working directory by adding the repository's src/ to sys.path.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

tmcore = __import__("tmcore")
