"""Clips whose rest forward is the default for want of an L/R pair (#234),
shared by ``test_reorient.py`` and ``test_bvh.py``.

- :func:`example_without_lr_mapping`: ``bvh_test1.bvh`` with no L/R mapping.
- :data:`NO_PAIR_CLIPS`: such clips by name, each with its default and an
  axis that is not.
"""

from __future__ import annotations

from pathlib import Path

from pybvh import Bvh, read_bvh_file

BVH_DIR = Path(__file__).parent.parent / "bvh_data"


def example_without_lr_mapping() -> Bvh:
    clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
    clip.lr_mapping = None
    return clip


# Clips whose rest forward is the default for want of an L/R pair (#234),
# each with its default and an axis that is not, both perpendicular to its
# rest up: no_lr_pairs.bvh has rest up +y and the default +z, bvh_test1.bvh
# with no mapping rest up +z and the default +x.
NO_PAIR_CLIPS = {
    "no_lr_pairs": (
        lambda: read_bvh_file(BVH_DIR / "synthetic" / "no_lr_pairs.bvh"),
        "+z",
        "-z",
    ),
    "bvh_test1, lr_mapping=None": (example_without_lr_mapping, "+x", "-x"),
}
