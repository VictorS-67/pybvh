"""The rest frame the user states: ``Bvh.rest_forward`` set (#237).

A stated rest forward is one of the user's settings (ADR 0003), given on the
clip or at load; ``orientation_report.rest_forward_source`` says ``"set"``.
On a skeleton with no left and right joints, such as a hand alone, it is
what lets ``reorient_rest_forward`` and ``harmonize(target_rest_forward=)``
turn the rest pose, which they refuse on the house default (#234).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from default_rest_forward_clips import hand

from pybvh import Bvh, nodes_from_table, read_bvh_directory, read_bvh_file, transforms
from pybvh.batch import harmonize

BVH_DIR = Path(__file__).parent.parent / "bvh_data"


def _construct(path, **kwargs):
    """The clip of *path*, built with ``Bvh(...)`` from its arrays."""
    clip = read_bvh_file(path)
    return Bvh(
        nodes=nodes_from_table(clip.to_node_table()),
        root_pos=clip.root_pos,
        joint_angles=clip.joint_angles,
        frame_time=clip.frame_time,
        **kwargs,
    )


class TestSetting:
    def test_a_stated_rest_forward_is_the_rest_forward_with_source_set(self):
        clip = hand()
        clip.rest_forward = "-y"
        assert clip.rest_forward == "-y"
        assert clip.orientation_report.rest_forward == "-y"
        assert clip.orientation_report.rest_forward_source == "set"

    @pytest.mark.parametrize("cleared", [None, "auto"])
    def test_none_or_auto_returns_to_the_default(self, cleared):
        # The hand's rest up is +x, from the largest spread, and its
        # default rest forward +y.
        clip = hand()
        clip.rest_forward = "-y"
        clip.rest_forward = cleared
        report = clip.orientation_report
        assert (report.rest_forward, report.rest_forward_source) == ("+y", "default")

    @pytest.mark.parametrize("cleared", [None, "auto"])
    def test_none_or_auto_returns_to_the_measurement(self, cleared):
        # bvh_test1.bvh faces +y, read from its L/R geometry.
        clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
        clip.rest_forward = "-x"
        assert clip.orientation_report.rest_forward_source == "set"
        clip.rest_forward = cleared
        assert clip.rest_forward == "+y"
        assert clip.orientation_report.rest_forward_source == "lr_geometry"

    def test_an_upper_case_axis_is_normalised(self):
        clip = hand()
        clip.rest_forward = "-Y"
        assert clip.rest_forward == "-y"

    @pytest.mark.parametrize("value", ["+w", "y", "forward", "", 1])
    def test_an_invalid_axis_raises_at_assignment(self, value):
        clip = hand()
        clip.rest_forward = "-y"
        with pytest.raises(ValueError, match="Axis must be one of"):
            clip.rest_forward = value
        assert clip.rest_forward == "-y"


class TestWorldUpStays:
    """Stating the rest forward states a fact of the rest pose, not of the
    world: world up and its source stay as they were."""

    @staticmethod
    def _world_up(clip):
        report = clip.orientation_report
        return report.world_up, report.world_up_source, report.world_up_inherited

    @pytest.mark.parametrize("cleared", [None, "auto"])
    def test_a_guess_of_the_clip_s_own_is_not_guessed_again(self, computations, cleared):
        # The hand guesses world up +x from its rest up, at load.
        clip = hand()
        assert self._world_up(clip) == ("+x", "rest_up", False)
        floor = clip.floor_height
        assert (computations.world_up, computations.floor_height) == (1, 1)
        clip.rest_forward = "-y"
        assert self._world_up(clip) == ("+x", "rest_up", False)
        clip.rest_forward = cleared
        assert self._world_up(clip) == ("+x", "rest_up", False)
        assert clip.floor_height == floor
        assert (computations.world_up, computations.floor_height) == (1, 1)

    def test_an_inherited_guess_stays(self):
        clip = hand()[1:]
        clip.rest_forward = "-y"
        assert self._world_up(clip) == ("+x", "rest_up", True)

    def test_a_set_world_up_stays(self):
        clip = hand()
        clip.world_up = "-z"
        clip.rest_forward = "-y"
        assert self._world_up(clip) == ("-z", "set", False)


class TestAtLoad:
    """``rest_forward=`` wherever ``world_up=`` is accepted."""

    # no_lr_pairs.bvh: rest up +y from its head, and the default +z.
    PATH = BVH_DIR / "synthetic" / "no_lr_pairs.bvh"

    @pytest.mark.parametrize(
        "reader",
        [
            read_bvh_file,
            Bvh.from_file,
            lambda path, **kw: read_bvh_directory(path.parent, pattern=path.name, **kw)[0],
            _construct,
        ],
        ids=["read_bvh_file", "Bvh.from_file", "read_bvh_directory", "Bvh"],
    )
    def test_the_argument_states_the_rest_forward(self, reader):
        loaded = reader(self.PATH, rest_forward="-x")
        assert loaded.rest_forward == "-x"
        assert loaded.orientation_report.rest_forward_source == "set"

    def test_auto_is_the_default(self):
        loaded = read_bvh_file(self.PATH, rest_forward="auto")
        report = loaded.orientation_report
        assert (report.rest_forward, report.rest_forward_source) == ("+z", "default")

    def test_an_invalid_axis_raises(self):
        with pytest.raises(ValueError, match="Axis must be one of"):
            read_bvh_file(self.PATH, rest_forward="+w")


REST_FORWARD_CALLS = {
    "function": lambda clip, target: transforms.reorient_rest_forward(clip, target),
    "function, in place": lambda clip, target: transforms.reorient_rest_forward(
        clip, target, inplace=True
    ),
    "method": lambda clip, target: clip.reorient_rest_forward(target),
    "method, in place": lambda clip, target: clip.reorient_rest_forward(target, inplace=True),
}


def _turned(call, clip, target):
    """The clip *call* returns, or *clip* itself when it turns in place."""
    result = call(clip, target)
    return clip if result is None else result


# The hand's rest pose turned about rest up +x from -y to +z: a quarter
# turn that sends -y to +z and +z to +y, so Index1's offset (4, 0, 1.5)
# becomes (4, 1.5, 0).
TURNED_INDEX1_OFFSET = [4, 1.5, 0]


class TestTurnFromAStatedRestForward:
    """A stated rest forward is what reorient_rest_forward and
    harmonize(target_rest_forward=) turn the hand from, where they refuse
    its default (#234)."""

    @pytest.mark.parametrize("call", REST_FORWARD_CALLS.values(), ids=REST_FORWARD_CALLS)
    def test_reorient_rest_forward_turns_the_rest_pose(self, call):
        clip = hand()
        clip.rest_forward = "-y"
        positions = clip.node_positions()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            turned = _turned(call, clip, "+z")
        report = turned.orientation_report
        assert (report.rest_forward, report.rest_forward_source) == ("+z", "set")
        assert (report.rest_up, report.rest_up_source) == ("+x", "largest_spread")
        np.testing.assert_allclose(turned.nodes[1].offset, TURNED_INDEX1_OFFSET, atol=1e-12)
        np.testing.assert_allclose(turned.node_positions(), positions, atol=1e-9)

    def test_the_source_keeps_its_stated_rest_forward(self):
        clip = hand()
        clip.rest_forward = "-y"
        clip.reorient_rest_forward("+z")
        assert clip.rest_forward == "-y"

    def test_a_target_equal_to_the_stated_axis_leaves_the_clip(self):
        clip = hand()
        clip.rest_forward = "-y"
        turned = clip.reorient_rest_forward("-y")
        assert turned == clip
        assert turned.orientation_report.rest_forward_source == "set"

    def test_harmonize_turns_the_rest_pose(self):
        clip = hand()
        clip.rest_forward = "-y"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out, report = harmonize([clip], target_rest_forward="+z", return_report=True)
        turned = out[0]
        assert report.applied_stages == [{"rest_forward": "-y→+z"}]
        assert turned.rest_forward == "+z"
        assert turned.orientation_report.rest_forward_source == "set"
        np.testing.assert_allclose(turned.nodes[1].offset, TURNED_INDEX1_OFFSET, atol=1e-12)
        np.testing.assert_allclose(turned.node_positions(), clip.node_positions(), atol=1e-9)

    def test_harmonize_to_the_stated_axis_applies_no_stage(self):
        clip = hand()
        clip.rest_forward = "-y"
        out, report = harmonize([clip], target_rest_forward="-y", return_report=True)
        assert report.applied_stages == [{}]
        assert out[0] == clip


class TestTheDefaultPointsToTheSetting:
    """Without a stated forward the hand still gets the default and its
    refusal; both now name ``bvh.rest_forward = ...``, after ``lr_mapping``,
    which a body whose joint names pybvh does not recognise needs first."""

    def test_reading_the_default_warns_and_names_both_ways_out(self):
        clip = hand()
        with pytest.warns(UserWarning, match="No usable left/right geometry") as caught:
            assert clip.rest_forward == "+y"
        message = str(caught[0].message)
        assert message.index("`bvh.lr_mapping = {...}`") < message.index("`bvh.rest_forward = ...`")

    @pytest.mark.parametrize("call", REST_FORWARD_CALLS.values(), ids=REST_FORWARD_CALLS)
    def test_the_refusal_names_both_ways_out(self, call):
        clip = hand()
        with pytest.raises(ValueError, match="finds none") as raised:
            call(clip, "+z")
        message = str(raised.value)
        assert message.index("`bvh.lr_mapping = ") < message.index("`bvh.rest_forward = ...`")
        assert "rest up '+x'" in message


def _turning_hand() -> Bvh:
    """The hand with its wrist, the body anchor, turned about world up +x
    only: no turn at frame 0, a quarter turn at frame 1, a half turn at
    frame 2 and an eighth of a turn at frame 3. The wrist's channels are
    ZXY, so the turn about x is the angle's middle column."""
    clip = hand()
    angles = clip.joint_angles.copy()
    angles[:, 0] = 0
    angles[1:, 0, 1] = [np.pi / 2, np.pi, np.pi / 4]
    clip.joint_angles = angles
    return clip


# The heading of the turning hand with rest forward stated +z, world up +x:
# the wrist's turn about +x applied to +z. A turn by a about +x sends +z to
# (0, -sin a, cos a): +z, -y, -z, then (0, -1, 1) / sqrt(2).
_S = np.sqrt(0.5)
STATED_HEADING = np.array([[0, 0, 1], [0, -1, 0], [0, 0, -1], [0, -_S, _S]])
# left = up × forward, with up +x: x × z = -y, x × -y = -z, x × -z = +y,
# x × (0, -1, 1) / sqrt(2) = (0, -1, -1) / sqrt(2).
STATED_LEFT = np.array([[0, -1, 0], [0, 0, -1], [0, 1, 0], [0, -_S, -_S]])


class TestHeadingAndFacingOnAStatedForward:
    """A stated rest forward counts as measured where ADR 0004 asks for a
    measured one: root_trajectory's heading and the facing chain's
    heading fallback are built on it, on a clip with no L/R pairs too."""

    def test_root_trajectory_builds_its_heading_on_the_stated_forward(self):
        clip = _turning_hand()
        clip.rest_forward = "+z"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            trajectory = clip.root_trajectory()
        # World up +x: the ground axes are y then z, so the heading's cosine
        # is its y part and its sine its z part.
        np.testing.assert_allclose(trajectory[:, 2], STATED_HEADING[:, 2], atol=1e-12)
        np.testing.assert_allclose(trajectory[:, 3], STATED_HEADING[:, 1], atol=1e-12)

    def test_the_facing_follows_the_heading_on_every_frame(self):
        clip = _turning_hand()
        clip.rest_forward = "+z"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            facing = clip.facing_frame()
            forward = [clip.forward_at(f) for f in range(3)]
            left = [clip.left_at(f) for f in range(3)]
        np.testing.assert_allclose(facing.forward, STATED_HEADING, atol=1e-12)
        np.testing.assert_allclose(facing.left, STATED_LEFT, atol=1e-12)
        np.testing.assert_allclose(np.cross(facing.forward, facing.left), facing.up, atol=1e-12)
        np.testing.assert_array_equal(facing.up, np.tile([1.0, 0, 0], (4, 1)))
        assert not facing.valid.any()
        assert forward == ["+z", "-y", "-z"]
        assert left == ["-y", "-z", "+y"]

    def test_a_frame_whose_heading_stands_along_up_warns_by_frame(self):
        # A quarter turn of the wrist about y sends the stated +z to +x,
        # world up, at frame 1: no heading there, so that row alone takes
        # the default for up +x, +y, and the warning names the frame, not
        # the skeleton.
        clip = _turning_hand()
        angles = clip.joint_angles.copy()
        angles[1, 0] = [0, 0, np.pi / 2]
        clip.joint_angles = angles
        clip.rest_forward = "+z"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            facing = clip.facing_frame()
        messages = [str(w.message) for w in caught]
        assert len(messages) == 1
        assert messages[0].startswith("At frame 1, the facing direction cannot be measured")
        np.testing.assert_allclose(facing.forward[1], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(facing.forward[[0, 2, 3]], STATED_HEADING[[0, 2, 3]], atol=1e-12)
        assert not facing.valid.any()

    def test_without_a_stated_forward_the_hand_keeps_the_default_facing(self):
        # Rest forward is the default +y: no heading, so every row is the
        # default for up +x, +y, with left x × y = +z.
        clip = _turning_hand()
        with pytest.warns(UserWarning, match="No usable left/right geometry on this skeleton"):
            facing = clip.facing_frame()
        np.testing.assert_array_equal(facing.forward, np.tile([0, 1.0, 0], (4, 1)))
        np.testing.assert_array_equal(facing.left, np.tile([0, 0, 1.0], (4, 1)))
        assert not facing.valid.any()
        with pytest.warns(UserWarning, match="No usable left/right geometry on this skeleton"):
            assert clip.forward_at(1) == "+y"

    def test_bvh_test1_with_nothing_stated_faces_as_before(self):
        # Its pairs give every frame's facing, so the heading stands in on no
        # row; the labels are those of the clip before #237.
        clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            facing = clip.facing_frame()
            forward = [clip.forward_at(f) for f in (0, 63, 125)]
            left = [clip.left_at(f) for f in (0, 63, 125)]
        assert facing.valid.all()
        assert forward == ["+x", "+y", "+x"]
        assert left == ["+y", "-x", "+y"]
