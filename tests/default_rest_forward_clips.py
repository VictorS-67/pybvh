"""Clips whose rest forward is the default (#234), shared by
``test_reorient.py`` and ``test_bvh.py``.

- :func:`example_without_lr_mapping`: ``bvh_test1.bvh`` with no L/R mapping.
- :data:`NO_PAIR_CLIPS`: such clips for want of an L/R pair, by name, each
  with its default and an axis that is not.
- :func:`clip_with_a_pair_along_rest_up`: a clip whose one L/R pair gives
  no left once its spread along rest up is removed.
- :data:`PAIR_ALONG_REST_UP_CLIPS`: such clips, by name, as
  :data:`NO_PAIR_CLIPS` gives them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pybvh import Bvh, nodes_from_table, read_bvh_file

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


def clip_with_a_pair_along_rest_up(right_arm_offset=(0, -5, 0)) -> Bvh:
    """A clip whose one L/R pair is in the body, its left above its right:
    the spread lies along rest up, which the head gives as +y. With
    ``right_arm_offset=(0, 5, 0)`` the two arms coincide: no spread."""
    table = [
        {
            "name": "Hips",
            "parent": None,
            "offset": [0, 0, 0],
            "pos_channels": "XYZ",
            "rot_channels": "ZYX",
        },
        {"name": "Spine", "parent": 0, "offset": [0, 10, 0], "rot_channels": "ZYX"},
        {"name": "Head", "parent": 1, "offset": [0, 10, 0], "rot_channels": "ZYX"},
        {"parent": 2, "offset": [0, 5, 0]},
        {"name": "LeftArm", "parent": 1, "offset": [0, 5, 0], "rot_channels": "ZYX"},
        {"parent": 4, "offset": [1, 0, 0]},
        {"name": "RightArm", "parent": 1, "offset": list(right_arm_offset), "rot_channels": "ZYX"},
        {"parent": 6, "offset": [1, 0, 0]},
    ]
    return Bvh(
        nodes=nodes_from_table(table),
        root_pos=np.zeros((2, 3)),
        joint_angles=np.zeros((2, 5, 3)),
        world_up="+y",
    )


# Clips whose rest forward is the default because their pair gives no left
# (#234), rest up +y and the default +z, with +x, which is not.
PAIR_ALONG_REST_UP_CLIPS = {
    "along rest up": (clip_with_a_pair_along_rest_up, "+z", "+x"),
    "coincide": (lambda: clip_with_a_pair_along_rest_up((0, 5, 0)), "+z", "+x"),
}
