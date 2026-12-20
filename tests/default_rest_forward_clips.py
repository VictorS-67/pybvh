"""Clips whose rest forward is the default (#234), shared by
``test_reorient.py`` and ``test_bvh.py``.

- :func:`example_without_lr_mapping`: ``bvh_test1.bvh`` with no L/R mapping.
- :func:`hand`: a skeleton shaped like a hand alone, with no left and right
  joints.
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


def hand() -> Bvh:
    """A hand alone: a wrist and three finger chains along +x, no L/R pair.

    No joint is named head, neck, chest or spine, and the fingers reach
    9 along x and spread 3 along z, so rest up is +x, from the largest
    spread, and rest forward the default for it, +y, as on MocapNET's
    ``lhand.bvh`` (#237), which is not copied: its licence forbids
    distribution. The wrist moves and every joint turns after frame 0;
    frame 0 holds no rotation, so world up is guessed from rest up
    without a warning.
    """
    table = [
        {
            "name": "Wrist",
            "parent": None,
            "offset": [0, 0, 0],
            "pos_channels": "XYZ",
            "rot_channels": "ZXY",
        }
    ]
    for name, side in (("Index", 1.5), ("Middle", 0.0), ("Pinky", -1.5)):
        first = len(table)
        table += [
            {"name": f"{name}1", "parent": 0, "offset": [4, 0, side], "rot_channels": "ZXY"},
            {"name": f"{name}2", "parent": first, "offset": [3, 0, 0], "rot_channels": "ZXY"},
            {"parent": first + 1, "offset": [2, 0, 0]},
        ]
    rng = np.random.default_rng(237)
    joint_angles = rng.uniform(-0.5, 0.5, (4, 7, 3))
    joint_angles[0] = 0
    return Bvh(
        nodes=nodes_from_table(table),
        root_pos=np.cumsum(rng.uniform(-1, 1, (4, 3)), axis=0),
        joint_angles=joint_angles,
        frame_time=1 / 30,
    )


# Clips whose rest forward is the default for want of an L/R pair (#234),
# each with its default and an axis that is not, both perpendicular to its
# rest up: no_lr_pairs.bvh has rest up +y and the default +z, bvh_test1.bvh
# with no mapping rest up +z and the default +x, the hand rest up +x and the
# default +y.
NO_PAIR_CLIPS = {
    "no_lr_pairs": (
        lambda: read_bvh_file(BVH_DIR / "synthetic" / "no_lr_pairs.bvh"),
        "+z",
        "-z",
    ),
    "bvh_test1, lr_mapping=None": (example_without_lr_mapping, "+x", "-x"),
    "hand": (hand, "+y", "+z"),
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
