"""``Bvh.extract_subtree``: one joint and every node below it, as a clip of its own (#201).

The seam is the public method, on clips read from files. The tests read what
a caller sees: the result's nodes and their order, its motion arrays, its
``node_positions()``, and the file it writes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pybvh import Bvh, nodes_from_table, read_bvh_file

BVH_DATA = Path(__file__).resolve().parent.parent / "bvh_data"

# Joints whose every ancestor rotates, each with the positions in its clip's
# ``nodes`` of the joint and the nodes below it. In the bundled walk, Spine1
# (node 15) carries the neck and both arms, nodes 16 to 37, the last of the
# file. In bvh_test1, whose joints use four Euler orders, Spine2 (node 3)
# carries Spine3, the neck and both arms, nodes 4 to 18; the legs follow. In
# synthetic_stretch, LeftShoulder (node 7) translates below a rotating root,
# and so does LeftArm (node 8), the first of the nodes 8 to 11 below it.
UNDER_ROTATING_ANCESTORS = {
    "walk Spine1": ("cmu_12_01_walk.bvh", "Spine1", range(15, 38)),
    "bvh_test1 Spine2": ("bvh_test1.bvh", "Spine2", range(3, 19)),
    "stretch LeftShoulder": ("synthetic/synthetic_stretch.bvh", "LeftShoulder", range(7, 12)),
}


@pytest.fixture(params=UNDER_ROTATING_ANCESTORS.values(), ids=UNDER_ROTATING_ANCESTORS)
def case(request):
    """The source clip, the joint, and the positions of the nodes it keeps."""
    file, joint, kept = request.param
    return read_bvh_file(BVH_DATA / file), joint, list(kept)


class TestUnderRotatingAncestors:
    def test_the_joint_becomes_a_root_with_position_channels_and_its_own_order(self, case):
        source, joint, kept = case
        subtree = source.extract_subtree(joint)
        assert subtree.root.name == joint
        assert subtree.root.pos_channels == ("X", "Y", "Z")
        assert subtree.root.rot_channels == source.nodes[kept[0]].rot_channels

    def test_the_nodes_are_the_joint_and_its_descendants_in_the_source_s_order(self, case):
        source, joint, kept = case
        subtree = source.extract_subtree(joint)
        assert [node.name for node in subtree.nodes] == [source.nodes[i].name for i in kept]

    def test_every_kept_node_keeps_its_world_position_in_every_frame(self, case):
        # The new root's angles go from a rotation matrix to Euler angles and
        # back, hence a tolerance rather than equality.
        source, joint, kept = case
        subtree = source.extract_subtree(joint)
        np.testing.assert_allclose(
            subtree.node_positions(), source.node_positions()[:, kept], rtol=0, atol=1e-9
        )

    def test_every_kept_node_keeps_its_rest_pose_position_at_the_new_root_s_offset(self, case):
        source, joint, kept = case
        subtree = source.extract_subtree(joint)
        np.testing.assert_allclose(
            subtree.rest_pose_positions() + subtree.root.offset,
            source.rest_pose_positions()[kept],
            rtol=0,
            atol=1e-9,
        )

    def test_the_root_is_written_position_first_and_read_back_as_the_same_clip(
        self, case, tmp_path
    ):
        source, joint, kept = case
        subtree = source.extract_subtree(joint)
        path = tmp_path / "subtree.bvh"
        subtree.write(path)
        lines = path.read_text().splitlines()
        rotation = " ".join(f"{axis}rotation" for axis in source.nodes[kept[0]].rot_channels)
        assert lines[1] == f"ROOT {joint}"
        root_channels = next(line.strip() for line in lines if "CHANNELS" in line)
        assert root_channels == f"CHANNELS 6 Xposition Yposition Zposition {rotation}"
        reread = read_bvh_file(path)
        # The file holds 6 decimals (CODING_STANDARDS, "Tests").
        assert reread.matches_hierarchy(subtree, atol=1e-5)
        assert reread.matches_channels(subtree)
        for name in ("root_pos", "joint_angles", "joint_translations"):
            np.testing.assert_allclose(
                getattr(reread, name), getattr(subtree, name), rtol=0, atol=1e-5
            )

    def test_every_other_kept_joint_keeps_its_angles(self, case):
        source, joint, kept = case
        subtree = source.extract_subtree(joint)
        columns = [
            source.index(source.nodes[i], space="joint")
            for i in kept[1:]
            if not source.nodes[i].is_end_site()
        ]
        np.testing.assert_array_equal(subtree.joint_angles[:, 1:], source.joint_angles[:, columns])


def test_the_joint_s_translation_goes_to_the_root_and_its_descendants_keep_theirs():
    # The translating joints of synthetic_stretch are LeftShoulder, LeftArm
    # and RightShoulder, columns 0 to 2: the subtree of LeftShoulder keeps
    # LeftArm's alone.
    source = read_bvh_file(BVH_DATA / "synthetic" / "synthetic_stretch.bvh")
    subtree = source.extract_subtree("LeftShoulder")
    translating = [n.name for n in subtree.nodes if not n.is_end_site() and n.pos_channels]
    assert translating == ["LeftShoulder", "LeftArm"]
    np.testing.assert_array_equal(subtree.joint_translations, source.joint_translations[:, [1]])
    np.testing.assert_array_equal(
        subtree.root_pos, source.node_positions()[:, source.index("LeftShoulder", space="node")]
    )


class TestTheRoot:
    @pytest.mark.parametrize("file", ["cmu_12_01_walk.bvh", "synthetic/ik_targets_static_root.bvh"])
    def test_the_root_gives_a_clip_equal_to_the_source(self, file):
        source = read_bvh_file(BVH_DATA / file)
        result = source.extract_subtree(source.root)
        assert result is not source
        assert result == source

    def test_a_static_root_stays_static(self):
        source = read_bvh_file(BVH_DATA / "synthetic" / "ik_targets_static_root.bvh")
        assert source.extract_subtree("__0").root.is_static()


class TestRefusals:
    def test_an_end_site_is_refused_by_name(self):
        source = read_bvh_file(BVH_DATA / "cmu_12_01_walk.bvh")
        with pytest.raises(ValueError, match="'Head_EndSite'.* is an end site"):
            source.extract_subtree(source.nodes[19])

    def test_a_name_two_joints_share_is_refused_as_index_refuses_it(self):
        source = read_bvh_file(BVH_DATA / "cmu_12_01_walk.bvh")
        table = source.to_node_table()
        table[30]["name"] = "LeftArm"  # RightArm
        twins = source.copy(nodes=table)
        with pytest.raises(ValueError) as index_error:
            twins.index("LeftArm", space="joint")
        with pytest.raises(ValueError) as refusal:
            twins.extract_subtree("LeftArm")
        assert str(refusal.value) == str(index_error.value)

    def test_keep_ancestors_is_not_implemented_yet(self):
        source = read_bvh_file(BVH_DATA / "cmu_12_01_walk.bvh")
        with pytest.raises(NotImplementedError, match="keep_ancestors=True"):
            source.extract_subtree("Spine1", keep_ancestors=True)


class TestWhatTheResultCarries:
    """What ``extract_joints`` carries, the result carries (``TestExtractJointsMetadata``)."""

    @pytest.fixture
    def example(self):
        return read_bvh_file(BVH_DATA / "bvh_test1.bvh")

    def test_the_source_path(self, example):
        assert example.extract_subtree("Spine2").source_path == example.source_path

    def test_a_manual_world_up(self, example):
        example.world_up = "-x"
        assert example.extract_subtree("Spine2").world_up == "-x"

    def test_a_user_lr_mapping_filtered_to_the_kept_pairs(self, example):
        example.lr_mapping = {"LeftArm": "RightArm", "LeftUpLeg": "RightUpLeg"}
        subtree = example.extract_subtree("Spine2")
        assert subtree.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    @staticmethod
    def _anchored(joint):
        clip = read_bvh_file(BVH_DATA / "synthetic" / "rotation_only_control.bvh")
        clip.body_anchor = joint
        return clip

    def test_a_set_body_anchor_whose_joint_is_kept(self):
        subtree = self._anchored("Chest").extract_subtree("Spine")
        report = subtree.orientation_report
        assert (subtree.body_anchor.name, report.body_anchor_source) == ("Chest", "set")

    def test_a_set_body_anchor_whose_joint_is_removed_is_dropped(self):
        # Chest is where the arms of the subtree meet.
        subtree = self._anchored("Spine1").extract_subtree("Chest")
        report = subtree.orientation_report
        assert (subtree.body_anchor.name, report.body_anchor_source) == ("Chest", "lr_pairs")


def test_a_clip_without_motion_gives_its_subtree_with_no_frame():
    # As extract_joints does: the result holds no frame of the kept joints.
    rows = [
        {"name": "Hips", "parent": None, "offset": [0, 0, 0], "rot_channels": "ZYX"},
        {"name": "Spine", "parent": 0, "offset": [0, 1, 0], "rot_channels": "ZYX"},
        {"name": "Head", "parent": 1, "offset": [0, 1, 0], "rot_channels": "ZYX"},
        {"name": "HeadEnd", "parent": 2, "offset": [0, 1, 0]},
    ]
    subtree = Bvh(nodes_from_table(rows), world_up="+y").extract_subtree("Spine")
    assert [node.name for node in subtree.nodes] == ["Spine", "Head", "HeadEnd"]
    assert subtree.frame_count == 0
    assert subtree.joint_angles.shape == (0, 2, 3)
    assert subtree.node_positions().shape == (0, 3, 3)
