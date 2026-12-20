"""``Bvh.extract_subtree``: one joint and every node below it, as a clip of its own (#201).

The seam is the public method, on clips read from files. The tests read what
a caller sees: the result's nodes and their order, its motion arrays, its
``node_positions()``, and the file it writes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from six_channel_fixtures import blender_style_text

from pybvh import Bvh, nodes_from_table, read_bvh_file, rotations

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


BUNDLED_CLIPS = sorted(
    str(path.relative_to(BVH_DATA))
    for path in [*BVH_DATA.glob("*.bvh"), *(BVH_DATA / "synthetic").glob("*.bvh")]
)


@pytest.mark.parametrize("file", BUNDLED_CLIPS)
def test_every_cut_of_a_bundled_clip_keeps_every_node_at_its_world_position(file):
    # Every joint of every bundled and synthetic clip, the root and the joints
    # of a static root's trees included, so that the docstring's "within 1e-9
    # on the bundled clips" holds for each of them.
    source = read_bvh_file(BVH_DATA / file)
    positions = source.node_positions()
    local = source.to_rotmat()
    for start, node in enumerate(source.nodes):
        if node.is_end_site():
            continue
        subtree = source.extract_subtree(node)
        kept = [source.nodes.index(n) for n in source.nodes[start:] if _is_below(n, node)]
        np.testing.assert_allclose(
            subtree.node_positions(), positions[:, kept], rtol=0, atol=1e-9, err_msg=node.name
        )
        # Positions leave a turn about a leaf's own axis free: its world
        # rotation is the source's chain of rotations, parent first.
        np.testing.assert_allclose(
            subtree.to_rotmat()[:, 0],
            _world_rotation(source, local, node),
            rtol=0,
            atol=1e-9,
            err_msg=node.name,
        )


def _world_rotation(source, local, joint):
    """The world rotation of ``joint`` per frame, its chain of local
    rotations from the root composed parent first."""
    chain = []
    while joint is not None:
        chain.append(joint)
        joint = joint.parent
    world = np.broadcast_to(np.eye(3), (source.frame_count, 3, 3))
    for node in reversed(chain):
        world = world @ local[:, source.index(node, space="joint")]
    return world


def _is_below(node, joint):
    """Whether ``node`` is ``joint`` or one of its descendants."""
    while node is not None:
        if node is joint:
            return True
        node = node.parent
    return False


def test_the_new_root_s_angles_are_the_canonical_branch_frame_by_frame():
    # The world rotation of Spine in bvh_test1 crosses the branch's edge: its
    # angles jump by more than pi between two frames. Unwrapped angles would
    # leave [-pi, pi]; the other branch would put the middle angle outside
    # [-pi/2, pi/2]. Each frame's angles are the ones rotmat_to_euler gives
    # back for their own rotation.
    source = read_bvh_file(BVH_DATA / "bvh_test1.bvh")
    subtree = source.extract_subtree("Spine")
    angles = subtree.joint_angles[:, 0]
    order = subtree.euler_orders[0]
    assert np.abs(np.diff(angles, axis=0)).max() > np.pi
    assert np.abs(angles).max() <= np.pi + 1e-12
    assert np.abs(angles[:, 1]).max() <= np.pi / 2 + 1e-12
    again = rotations.rotmat_to_euler(rotations.euler_to_rotmat(angles, order), order)
    np.testing.assert_allclose((again - angles + np.pi) % (2 * np.pi) - np.pi, 0, rtol=0, atol=1e-9)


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
            source.extract_subtree("Head_EndSite")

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


# The children of the static root __0 in ik_targets_static_root, each with the
# positions in the source's ``nodes`` of the nodes it keeps, its column of
# ``joint_angles`` and its column of ``joint_translations``: the two foot
# targets with their end sites, then the hips and the figure below them.
UNDER_A_STATIC_ROOT = {
    "LeftFootIK": (range(1, 3), 1, 0),
    "RightFootIK": (range(3, 5), 2, 1),
    "Hips": (range(5, 32), 3, 2),
}


@pytest.fixture(params=UNDER_A_STATIC_ROOT.items(), ids=UNDER_A_STATIC_ROOT)
def static_case(request):
    """The source clip, the joint, the positions of the nodes it keeps, and
    its columns of ``joint_angles`` and ``joint_translations``."""
    joint, (kept, angle_column, translation_column) = request.param
    source = read_bvh_file(BVH_DATA / "synthetic" / "ik_targets_static_root.bvh")
    return source, joint, list(kept), angle_column, translation_column


class TestUnderAStaticRoot:
    """Nothing is converted: the kept joints' numbers are the file's."""

    def test_the_kept_joints_keep_their_angles(self, static_case):
        source, joint, kept, angle_column, _ = static_case
        subtree = source.extract_subtree(joint)
        columns = range(angle_column, angle_column + subtree.joint_count)
        np.testing.assert_array_equal(subtree.joint_angles, source.joint_angles[:, columns])

    def test_the_root_position_is_the_joint_s_translation_plus_the_static_root_s_offset(
        self, static_case
    ):
        source, joint, _, _, translation_column = static_case
        subtree = source.extract_subtree(joint)
        np.testing.assert_array_equal(
            subtree.root_pos, source.joint_translations[:, translation_column] + source.root.offset
        )

    def test_every_kept_node_keeps_its_world_position(self, static_case):
        # Forward kinematics sums each node's position from the root, then
        # adds root_pos: the subtree sums from the new root, so its sums
        # round in another order, within float precision.
        source, joint, kept, _, _ = static_case
        subtree = source.extract_subtree(joint)
        np.testing.assert_allclose(
            subtree.node_positions(), source.node_positions()[:, kept], rtol=0, atol=1e-12
        )

    def test_the_subtree_is_written_and_read_back_as_an_equal_clip(self, static_case, tmp_path):
        # Its numbers are the file's, so the file's 6 decimals hold them.
        source, joint, _, _, _ = static_case
        subtree = source.extract_subtree(joint)
        subtree.write(tmp_path / "subtree.bvh")
        assert read_bvh_file(tmp_path / "subtree.bvh") == subtree


class TestUnderAStaticRootAboveTheOrigin:
    """In ``blender_style_text``, the static root stands at 0 2 0, above the
    hips (nodes 1 and 2) and a prop (nodes 3 and 4) that only rotates."""

    @pytest.fixture
    def source(self, tmp_path):
        path = tmp_path / "blender_style.bvh"
        path.write_text(blender_style_text(3))
        return read_bvh_file(path)

    def test_a_prop_without_position_channels_stands_at_its_offset_above_the_static_root(
        self, source
    ):
        subtree = source.extract_subtree("Prop")
        np.testing.assert_array_equal(subtree.root_pos, [[30, 2, 0]] * 3)
        np.testing.assert_array_equal(subtree.joint_angles, source.joint_angles[:, [2]])

    def test_the_translating_hips_stand_at_their_translation_above_the_static_root(self, source):
        subtree = source.extract_subtree("Hips")
        np.testing.assert_array_equal(subtree.root_pos, [[0, 92, 0], [10, 92, 5], [-3, 87, 2]])
        np.testing.assert_array_equal(subtree.joint_angles, source.joint_angles[:, [1]])

    @pytest.mark.parametrize(("joint", "kept"), [("Hips", [1, 2]), ("Prop", [3, 4])])
    def test_every_kept_node_keeps_its_world_position(self, source, joint, kept):
        subtree = source.extract_subtree(joint)
        np.testing.assert_allclose(
            subtree.node_positions(), source.node_positions()[:, kept], rtol=0, atol=1e-12
        )

    @pytest.mark.parametrize(
        ("joint", "offset", "kept"), [("Hips", [0, 90, 0], [1, 2]), ("Prop", [30, 0, 0], [3, 4])]
    )
    def test_the_new_root_keeps_the_offset_of_the_file_and_its_rest_pose(
        self, source, joint, offset, kept
    ):
        # The rest pose puts the static root at the origin, not at its
        # offset, so the joint's rest-pose position is its own offset.
        subtree = source.extract_subtree(joint)
        np.testing.assert_array_equal(subtree.root.offset, offset)
        np.testing.assert_array_equal(
            subtree.rest_pose_positions() + subtree.root.offset, source.rest_pose_positions()[kept]
        )

    @pytest.mark.parametrize("joint", ["Hips", "Prop"])
    def test_the_subtree_is_written_and_read_back_as_an_equal_clip(self, source, joint, tmp_path):
        subtree = source.extract_subtree(joint)
        subtree.write(tmp_path / "subtree.bvh")
        assert read_bvh_file(tmp_path / "subtree.bvh") == subtree


# Joints cut with keep_ancestors=True, each with the positions in its clip's
# ``nodes`` of the nodes it keeps, and the columns of ``joint_translations``
# they keep. In the bundled walk, the chain above Spine1 (node 15) is Hips,
# LowerBack and Spine (nodes 0, 13 and 14); the legs, nodes 1 to 12, go, and
# no joint translates. In synthetic_stretch, the chain above LeftShoulder
# (node 7) is Hips, Spine, Spine1 and Chest (nodes 0 to 3); the head, the right
# arm and the legs go, and of the translating joints LeftShoulder, LeftArm and
# RightShoulder (columns 0 to 2), the first two stay.
WITH_ANCESTORS = {
    "walk Spine1": ("cmu_12_01_walk.bvh", "Spine1", [0, 13, 14, *range(15, 38)], []),
    "stretch LeftShoulder": (
        "synthetic/synthetic_stretch.bvh",
        "LeftShoulder",
        [0, 1, 2, 3, *range(7, 12)],
        [0, 1],
    ),
}


@pytest.fixture(params=WITH_ANCESTORS.values(), ids=WITH_ANCESTORS)
def ancestors_case(request):
    """The source clip, the joint, the positions of the nodes it keeps with
    its ancestors, and the columns of ``joint_translations`` they keep."""
    file, joint, kept, translation_columns = request.param
    return read_bvh_file(BVH_DATA / file), joint, kept, translation_columns


class TestKeepAncestors:
    """``keep_ancestors=True`` keeps the chain above the joint, each joint of
    it with its motion, and removes every branch beside it: no stored value
    of a kept joint changes."""

    def test_the_root_stays_and_the_nodes_are_the_chain_and_the_subtree_in_order(
        self, ancestors_case
    ):
        source, joint, kept, _ = ancestors_case
        result = source.extract_subtree(joint, keep_ancestors=True)
        assert result.root.name == source.root.name
        assert [node.name for node in result.nodes] == [source.nodes[i].name for i in kept]

    def test_the_kept_joints_keep_their_motion_exactly(self, ancestors_case):
        source, joint, kept, translation_columns = ancestors_case
        result = source.extract_subtree(joint, keep_ancestors=True)
        angle_columns = [
            source.index(source.nodes[i], space="joint")
            for i in kept
            if not source.nodes[i].is_end_site()
        ]
        np.testing.assert_array_equal(result.joint_angles, source.joint_angles[:, angle_columns])
        np.testing.assert_array_equal(
            result.joint_translations, source.joint_translations[:, translation_columns]
        )
        np.testing.assert_array_equal(result.root_pos, source.root_pos)

    def test_every_kept_node_keeps_its_row_of_the_node_table_exactly(self, ancestors_case):
        # The offsets' signs too: the walk's LeftForeArm has a -0.0.
        source, joint, kept, _ = ancestors_case
        result = source.extract_subtree(joint, keep_ancestors=True)
        new_position = {old: new for new, old in enumerate(kept)}
        expected = [source.to_node_table()[i] for i in kept]
        for row in expected:
            row["parent"] = None if row["parent"] is None else new_position[row["parent"]]
        got = result.to_node_table()
        for row, want in zip(got, expected, strict=True):
            assert {k: v for k, v in row.items() if k != "offset"} == {
                k: v for k, v in want.items() if k != "offset"
            }
            np.testing.assert_array_equal(row["offset"], want["offset"])
            np.testing.assert_array_equal(np.signbit(row["offset"]), np.signbit(want["offset"]))

    def test_an_end_site_of_an_ancestor_is_removed_with_the_branches_beside_the_chain(self):
        rows = [
            {"name": "Hips", "parent": None, "offset": [0, 0, 0], "rot_channels": "ZYX"},
            {"name": "Spine", "parent": 0, "offset": [0, 1, 0], "rot_channels": "ZYX"},
            {"name": "SpineEnd", "parent": 1, "offset": [0, 1, 0]},
            {"name": "HipsEnd", "parent": 0, "offset": [1, 0, 0]},
        ]
        source = Bvh(nodes_from_table(rows), world_up="+y")
        result = source.extract_subtree("Spine", keep_ancestors=True)
        assert [node.name for node in result.nodes] == ["Hips", "Spine", "SpineEnd"]

    def test_a_joint_without_children_gets_no_end_site(self):
        rows = [
            {"name": "Hips", "parent": None, "offset": [0, 0, 0], "rot_channels": "ZYX"},
            {"name": "Spine", "parent": 0, "offset": [0, 1, 0], "rot_channels": "ZYX"},
            {"name": "Tip", "parent": 1, "offset": [0, 1, 0], "rot_channels": "ZYX"},
        ]
        source = Bvh(nodes_from_table(rows), world_up="+y")
        for keep_ancestors, names in [(False, ["Tip"]), (True, ["Hips", "Spine", "Tip"])]:
            result = source.extract_subtree("Tip", keep_ancestors=keep_ancestors)
            assert [node.name for node in result.nodes] == names

    def test_every_kept_node_keeps_its_world_position_exactly(self, ancestors_case):
        # Each kept node's chain from the root is the source's, so forward
        # kinematics sums the same terms in the same order.
        source, joint, kept, _ = ancestors_case
        result = source.extract_subtree(joint, keep_ancestors=True)
        np.testing.assert_array_equal(result.node_positions(), source.node_positions()[:, kept])

    def test_the_result_is_written_and_read_back_as_an_equal_clip(self, ancestors_case, tmp_path):
        # No value is converted, so the file's 6 decimals hold them all.
        source, joint, _, _ = ancestors_case
        result = source.extract_subtree(joint, keep_ancestors=True)
        result.write(tmp_path / "result.bvh")
        assert read_bvh_file(tmp_path / "result.bvh") == result

    @pytest.mark.parametrize("joint", UNDER_A_STATIC_ROOT)
    def test_a_static_root_stays_static_at_its_offset(self, joint, tmp_path):
        source = read_bvh_file(BVH_DATA / "synthetic" / "ik_targets_static_root.bvh")
        self._assert_the_static_root_stays(source, joint, tmp_path)

    @pytest.mark.parametrize("joint", ["Hips", "Prop"])
    def test_a_static_root_above_the_origin_stays_static_at_its_offset(self, joint, tmp_path):
        # In blender_style_text the static root stands at 0 2 0.
        path = tmp_path / "blender_style.bvh"
        path.write_text(blender_style_text(3))
        self._assert_the_static_root_stays(read_bvh_file(path), joint, tmp_path)

    @staticmethod
    def _assert_the_static_root_stays(source, joint, tmp_path):
        result = source.extract_subtree(joint, keep_ancestors=True)
        assert result.root.name == "__0"
        assert result.root.is_static()
        np.testing.assert_array_equal(result.root.offset, source.root.offset)
        np.testing.assert_array_equal(result.root_pos, source.root_pos)
        result.write(tmp_path / "result.bvh")
        lines = (tmp_path / "result.bvh").read_text().splitlines()
        assert lines[1] == "ROOT __0"
        assert next(line.strip() for line in lines if "CHANNELS" in line) == "CHANNELS 0"
