"""The world rotation of a joint, read on a clip.

A joint's world rotation is the rotation that forward kinematics
accumulates for it: the rotations of the chain from the root to the joint,
composed parent first. The body anchor's world rotation is the one for the
anchor (ADR 0004), and ``extract_subtree`` (#201) writes the one for its
joint as the new root's angles. The expected value is read from the
positions forward kinematics gives: a child placed at a unit offset lies at
the joint's world rotation times that offset from it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pybvh import read_bvh_file

WALK = Path(__file__).resolve().parent.parent / "bvh_data" / "cmu_12_01_walk.bvh"


def test_a_joint_s_world_rotation_is_the_one_forward_kinematics_accumulates():
    walk = read_bvh_file(WALK)
    # LeftArm hangs below Hips, LowerBack, Spine, Spine1 and LeftShoulder,
    # which all rotate; LeftForeArm, its only child, does not translate.
    joint = walk.index("LeftArm", space="node")
    child = walk.index("LeftForeArm", space="node")
    columns = []
    for axis in np.eye(3):
        table = walk.to_node_table()
        table[child]["offset"] = axis
        positions = walk.copy(nodes=table).node_positions()
        columns.append(positions[:, child] - positions[:, joint])
    accumulated = np.stack(columns, axis=-1)

    np.testing.assert_allclose(walk._world_rotmats(joint), accumulated, atol=1e-12)
