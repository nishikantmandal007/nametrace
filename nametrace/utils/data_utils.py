# nametrace: Human name detection and demographic prediction package.
# Copyright (C) 2025 Paul Bose
# Licensed under the GNU General Public License v3 or later (see LICENSE).

"""Data utilities (kept for backwards compatibility)."""

from pathlib import Path
from typing import Set

import numpy as np


def load_name_lists(data_dir: Path) -> Set[str]:
    """Return the set of known first names (lowercase ASCII keys)."""
    d = np.load(Path(data_dir) / "first_names.npz", allow_pickle=False)
    return {k.decode() for k in d["keys"]}
