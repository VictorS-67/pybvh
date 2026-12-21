"""The rest frame the user states: ``Bvh.rest_up`` and ``Bvh.rest_forward``
set (#237).

A stated rest up or rest forward is one of the user's settings (ADR 0003),
given on the clip or at load; ``orientation_report.rest_up_source`` or
``rest_forward_source`` says ``"set"``.
On a skeleton with no left and right joints, such as a hand alone, it is
what lets ``reorient_rest_forward`` and ``harmonize(target_rest_forward=)``
turn the rest pose, which they refuse on the house default (#234).
"""

from __future__ import annotations

import pickle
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

    # The guide's hand, both axes stated (up +z, forward +x), turned to -x:
    # the half turn about +z sends Index1's offset (4, 0, 1.5) to
    # (-4, 0, 1.5), and its stated rest up stays.
    @pytest.mark.parametrize("call", REST_FORWARD_CALLS.values(), ids=REST_FORWARD_CALLS)
    def test_a_stated_rest_up_stays_stated(self, call):
        clip = _stated_hand()
        positions = clip.node_positions()
        turned = _turned(call, clip, "-x")
        report = turned.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+z", "set")
        assert (report.rest_forward, report.rest_forward_source) == ("-x", "set")
        np.testing.assert_allclose(turned.nodes[1].offset, [-4, 0, 1.5], atol=1e-12)
        np.testing.assert_allclose(turned.node_positions(), positions, atol=1e-9)

    def test_harmonize_keeps_a_stated_rest_up(self):
        out, report = harmonize([_stated_hand()], target_rest_forward="-x", return_report=True)
        assert report.applied_stages == [{"rest_forward": "+x→-x"}]
        turned = out[0].orientation_report
        assert (turned.rest_up, turned.rest_up_source) == ("+z", "set")
        assert (turned.rest_forward, turned.rest_forward_source) == ("-x", "set")
        np.testing.assert_allclose(out[0].nodes[1].offset, [-4, 0, 1.5], atol=1e-12)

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


class TestSettingRestUp:
    def test_a_stated_rest_up_is_the_rest_up_with_source_set(self):
        # The hand reads rest up +x from its largest spread.
        clip = hand()
        clip.rest_up = "+z"
        assert clip.rest_up == "+z"
        report = clip.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+z", "set")

    @pytest.mark.parametrize("cleared", [None, "auto"])
    def test_none_or_auto_returns_to_the_reading(self, cleared):
        clip = hand()
        clip.rest_up = "+z"
        clip.rest_up = cleared
        report = clip.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+x", "largest_spread")

    def test_an_upper_case_axis_is_normalised(self):
        clip = hand()
        clip.rest_up = "-Z"
        assert clip.rest_up == "-z"

    @pytest.mark.parametrize("value", ["+w", "y", "up", "", 1])
    def test_an_invalid_axis_raises_at_assignment(self, value):
        clip = hand()
        clip.rest_up = "+z"
        with pytest.raises(ValueError, match="Axis must be one of"):
            clip.rest_up = value
        assert clip.rest_up == "+z"


class TestRestUpAtLoad:
    """``rest_up=`` wherever ``world_up=`` is accepted."""

    # no_lr_pairs.bvh: rest up +y from its head.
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
    def test_the_argument_states_the_rest_up(self, reader):
        # Stated before the guess at load, which compares it with the
        # first frame's +y.
        with pytest.warns(UserWarning, match="Rest pose suggests world up is '-z'"):
            loaded = reader(self.PATH, rest_up="-z")
        report = loaded.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("-z", "set")

    def test_auto_is_the_default(self):
        loaded = read_bvh_file(self.PATH, rest_up="auto")
        report = loaded.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+y", "named_joint")

    def test_an_invalid_axis_raises(self):
        with pytest.raises(ValueError, match="Axis must be one of"):
            read_bvh_file(self.PATH, rest_up="+w")


class TestRestUpGuessesWorldUpAgain:
    """Stating rest up, or returning it to pybvh's reading, makes a world up
    the clip guessed itself guess again, as setting the L/R mapping does
    (ADR 0003): a guess that fell back to rest up reads the stated axis."""

    @staticmethod
    def _world_up(clip):
        report = clip.orientation_report
        return report.world_up, report.world_up_source, report.world_up_inherited

    @pytest.mark.parametrize("cleared", [None, "auto"])
    def test_a_guess_from_rest_up_is_guessed_again(self, computations, cleared):
        # The hand guesses world up +x from its rest up, at load.
        clip = hand()
        assert self._world_up(clip) == ("+x", "rest_up", False)
        _ = clip.floor_height
        assert (computations.world_up, computations.floor_height) == (1, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clip.rest_up = "+z"
            assert self._world_up(clip) == ("+z", "rest_up", False)
            assert clip.world_up == "+z"
            floor = clip.floor_height
        assert (computations.world_up, computations.floor_height) == (2, 2)
        # The scene ground along +z, as a clip told so measures it.
        along_z = hand()
        along_z.world_up = "+z"
        assert floor == along_z.floor_height
        clip.rest_up = cleared
        assert self._world_up(clip) == ("+x", "rest_up", False)

    def test_a_guess_from_the_first_frame_comes_out_the_same(self, computations):
        # bvh_test1.bvh guesses world up +z from its first frame, and
        # warns of nothing at load.
        clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
        assert self._world_up(clip) == ("+z", "first_frame", False)
        floor = clip.floor_height
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clip.rest_up = "+y"
            assert clip.world_up == "+z"
        assert self._world_up(clip) == ("+z", "first_frame", False)
        assert clip.floor_height == floor

    def test_an_inherited_guess_stays(self):
        clip = hand()[1:]
        clip.rest_up = "+z"
        assert self._world_up(clip) == ("+x", "rest_up", True)

    def test_a_set_world_up_stays(self):
        clip = hand()
        clip.world_up = "-z"
        clip.rest_up = "+z"
        assert self._world_up(clip) == ("-z", "set", False)


class TestRestLeftAgainstAStatedRestUp:
    """Rest left is measured against the stated rest up, so a measured rest
    forward (rest left × rest up) follows it."""

    def test_the_hand_has_no_rest_left_whatever_its_rest_up(self):
        clip = hand()
        clip.rest_up = "+z"
        report = clip.orientation_report
        assert (report.rest_up, report.rest_left) == ("+z", None)

    def test_a_rest_up_across_the_pairs_keeps_rest_left(self):
        # bvh_test1.bvh: every L/R pair spreads along x alone, left at -x,
        # and its head gives rest up +z. Measured against +y, the left is
        # still -x, and the rest pose faces -x × +y = -z.
        clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
        clip.rest_up = "+y"
        report = clip.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+y", "set")
        assert report.rest_left == "-x"
        assert (report.rest_forward, report.rest_forward_source) == ("-z", "lr_geometry")
        assert clip.rest_forward == "-z"

    def test_a_rest_up_along_the_pairs_leaves_no_rest_left(self):
        # Against -x, the pairs' spread along x is removed whole: no left,
        # so the rest forward is the default.
        clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
        clip.rest_up = "-x"
        report = clip.orientation_report
        assert report.rest_left is None
        assert report.rest_forward_source == "default"
        assert not clip.has_lr_geometry

    def test_mirror_s_automatic_axis_reads_the_stated_rest_up(self):
        # The automatic lateral axis is rest left, which -x leaves to none.
        clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
        clip.rest_up = "-x"
        with pytest.raises(ValueError, match="Cannot infer lateral axis"):
            clip.mirror()


class TestAStatedRestUpTravels:
    """A stated rest up is one of the user's settings (ADR 0003): every clip
    pybvh derives keeps it, and so does a pickle."""

    DERIVED = {
        "copy": lambda clip: clip.copy(),
        "slice": lambda clip: clip[1:],
        "pickle": lambda clip: pickle.loads(pickle.dumps(clip)),
    }

    @pytest.mark.parametrize("derive", DERIVED.values(), ids=DERIVED)
    def test_the_derived_clip_keeps_it(self, derive):
        clip = hand()
        clip.rest_up = "+z"
        report = derive(clip).orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+z", "set")


class TestTwoStatedAxesAlongOneAnother:
    """Stated rest up and stated rest forward along one axis contradict each
    other: the second assignment raises, whichever it is, and leaves the
    clip as it was. Each setter reads only the other stated axis, so the
    order of two assignments that agree does not matter."""

    @pytest.mark.parametrize(
        ("first", "second"),
        [(("rest_up", "+z"), ("rest_forward", "+z")), (("rest_up", "+z"), ("rest_forward", "-z"))]
        + [(("rest_forward", "+z"), ("rest_up", axis)) for axis in ("+z", "-z")],
        ids=["up, then forward", "up, then -forward", "forward, then up", "forward, then -up"],
    )
    def test_the_second_assignment_raises(self, first, second):
        clip = hand()
        setattr(clip, *first)
        before = clip.orientation_report
        with pytest.raises(ValueError, match="along one axis") as raised:
            setattr(clip, *second)
        message = str(raised.value)
        assert "rest up" in message and "rest forward" in message
        assert clip.orientation_report == before

    def test_both_at_load_raise(self):
        with pytest.raises(ValueError, match="along one axis"):
            read_bvh_file(
                BVH_DIR / "synthetic" / "no_lr_pairs.bvh", rest_up="+z", rest_forward="-z"
            )

    def test_the_order_of_two_assignments_does_not_matter(self):
        # A rest forward along the hand's computed rest up, +x, is accepted
        # at assignment: the setter reads only a stated rest up.
        up_first, forward_first = hand(), hand()
        up_first.rest_up = "+z"
        up_first.rest_forward = "+x"
        forward_first.rest_forward = "+x"
        forward_first.rest_up = "+z"
        for clip in (up_first, forward_first):
            report = clip.orientation_report
            assert (report.rest_up, report.rest_up_source) == ("+z", "set")
            assert (report.rest_forward, report.rest_forward_source) == ("+x", "set")

    def test_returning_one_to_pybvh_s_reading_frees_the_axis(self):
        clip = hand()
        clip.rest_up = "+z"
        clip.rest_up = None
        clip.rest_forward = "+z"
        assert clip.orientation_report.rest_forward_source == "set"


REST_UP_CALLS = {
    "function": lambda clip, target: transforms.reorient_rest_up(clip, target),
    "function, in place": lambda clip, target: transforms.reorient_rest_up(
        clip, target, inplace=True
    ),
    "method": lambda clip, target: clip.reorient_rest_up(target),
    "method, in place": lambda clip, target: clip.reorient_rest_up(target, inplace=True),
}


def _stated_hand():
    """The hand with its rest frame stated: up +z, forward +x (#237's example)."""
    clip = hand()
    clip.rest_up = "+z"
    clip.rest_forward = "+x"
    return clip


# The hand's rest pose turned from rest up +z to +x: the quarter turn about
# +y, which sends +z to +x and +x to -z, so Index1's offset (4, 0, 1.5)
# becomes (1.5, 0, -4), and the stated forward +x becomes -z.
TURNED_UP_INDEX1_OFFSET = [1.5, 0, -4]


class TestReorientRestUpCarriesTheStatedAxes:
    """reorient_rest_up turns the rest pose from a stated rest up; the stated
    up becomes the target and the stated forward turns with the rest pose,
    so both stay true of the turned skeleton, and stay stated."""

    @pytest.mark.parametrize("call", REST_UP_CALLS.values(), ids=REST_UP_CALLS)
    def test_up_becomes_the_target_and_forward_turns(self, call):
        clip = _stated_hand()
        positions = clip.node_positions()
        turned = _turned(call, clip, "+x")
        report = turned.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+x", "set")
        assert (report.rest_forward, report.rest_forward_source) == ("-z", "set")
        np.testing.assert_allclose(turned.nodes[1].offset, TURNED_UP_INDEX1_OFFSET, atol=1e-12)
        np.testing.assert_allclose(turned.node_positions(), positions, atol=1e-9)

    @pytest.mark.parametrize("call", REST_UP_CALLS.values(), ids=REST_UP_CALLS)
    def test_a_stated_up_alone_becomes_the_target(self, call):
        clip = hand()
        clip.rest_up = "+z"
        report = _turned(call, clip, "+x").orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+x", "set")

    def test_the_source_keeps_its_stated_axes(self):
        clip = _stated_hand()
        clip.reorient_rest_up("+x")
        assert (clip.rest_up, clip.rest_forward) == ("+z", "+x")

    def test_in_place_world_up_stays(self):
        # Stating rest up +z made the hand guess world up +z from it; the
        # turn of the rest pose does not move the world (ADR 0003).
        clip = _stated_hand()
        assert clip.world_up == "+z"
        clip.reorient_rest_up("+x", inplace=True)
        report = clip.orientation_report
        assert (report.world_up, report.world_up_source) == ("+z", "rest_up")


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

    def test_a_pose_with_no_clip_frame_warns_that_it_holds_no_heading(self):
        # Drawn from positions alone, the pose holds no rotation of the
        # wrist, so no heading stands in for its missing pairs: it takes the
        # default for up +x, and the warning gives that cause, not a heading
        # along up or a default rest forward, neither of which holds here.
        import matplotlib.pyplot as plt

        from pybvh import bvhplot

        clip = _turning_hand()
        clip.rest_forward = "+z"
        pose = clip.node_positions()[1:2]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ax = bvhplot.frame(clip, coords=pose)
        plt.close(fig)
        messages = [str(w.message) for w in caught]
        assert len(messages) == 1
        assert messages[0].startswith("On the pose given, the facing direction cannot be measured")
        assert "the pose holds no rotation of the body anchor" in messages[0]
        assert "rest_forward is itself a default" not in messages[0]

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


WORLD_UP_CALLS = {
    "function": lambda clip, target: transforms.reorient_world_up(clip, target),
    "function, in place": lambda clip, target: transforms.reorient_world_up(
        clip, target, inplace=True
    ),
    "method": lambda clip, target: clip.reorient_world_up(target),
    "method, in place": lambda clip, target: clip.reorient_world_up(target, inplace=True),
}


class TestReorientWorldUpCarriesTheStatedAxes:
    """reorient_world_up turns the offsets with the world, so both stated
    axes turn with them and stay stated (#237)."""

    # The stated hand's world up is +z, guessed from its stated rest up.
    # Turning it to +x is the quarter turn about +y, which sends +z to +x and
    # +x to -z, so Index1's offset (4, 0, 1.5) becomes (1.5, 0, -4).

    @pytest.mark.parametrize("call", WORLD_UP_CALLS.values(), ids=WORLD_UP_CALLS)
    def test_both_turn_and_stay_stated(self, call):
        clip = _stated_hand()
        assert clip.world_up == "+z"
        turned = _turned(call, clip, "+x")
        np.testing.assert_allclose(turned.nodes[1].offset, [1.5, 0, -4], atol=1e-12)
        report = turned.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+x", "set")
        assert (report.rest_forward, report.rest_forward_source) == ("-z", "set")

    @pytest.mark.parametrize("call", WORLD_UP_CALLS.values(), ids=WORLD_UP_CALLS)
    def test_a_stated_forward_alone_turns(self, call):
        # Turning world up +x to +z is the quarter turn about -y, which sends
        # +x to +z and +z to -x: the hand's rest up, read again from the
        # turned offsets, is +z, and the stated forward +z becomes -x.
        clip = hand()
        clip.rest_forward = "+z"
        assert clip.world_up == "+x"  # guessed from the rest up it reads
        turned = _turned(call, clip, "+z")
        report = turned.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+z", "largest_spread")
        assert (report.rest_forward, report.rest_forward_source) == ("-x", "set")

    def test_the_source_keeps_its_stated_axes(self):
        clip = _stated_hand()
        clip.reorient_world_up("+x")
        assert (clip.rest_up, clip.rest_forward) == ("+z", "+x")

    def test_a_refused_edit_in_place_leaves_them_as_they_were(self):
        # The setters permit root_pos and joint_angles to disagree on frame
        # count between two assignments; an edit in place refuses such a clip.
        clip = _stated_hand()
        clip.joint_angles = clip.joint_angles[:-1]
        with pytest.raises(ValueError, match="disagree on frame count"):
            clip.reorient_world_up("+x", inplace=True)
        clip.root_pos = clip.root_pos[:-1]
        assert (clip.rest_up, clip.rest_forward) == ("+z", "+x")


def _mirrored(call, clip, **kwargs):
    """The clip *call* mirrors, or *clip* itself when it mirrors in place."""
    result = call(clip, **kwargs)
    return clip if result is None else result


MIRROR_CALLS = {
    "function": lambda clip, **kw: transforms.mirror(clip, **kw),
    "function, in place": lambda clip, **kw: transforms.mirror(clip, inplace=True, **kw),
    "method": lambda clip, **kw: clip.mirror(**kw),
    "method, in place": lambda clip, **kw: clip.mirror(inplace=True, **kw),
}


def _stated_body():
    """bvh_test1.bvh with its rest frame stated as its pairs measure it: rest
    up +z from the head, rest left -x, so rest forward -x × +z = +y."""
    clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
    clip.rest_up = "+z"
    clip.rest_forward = "+y"
    return clip


@pytest.mark.parametrize("call", MIRROR_CALLS.values(), ids=MIRROR_CALLS)
class TestMirrorCarriesTheStatedAxes:
    """mirror reflects the offsets along its lateral axis, so a stated axis
    along it is reversed and one across it is kept; both stay stated, and
    stay what the pairs of the mirrored clip measure (#237)."""

    @staticmethod
    def _assert_stated(clip, up, forward):
        report = clip.orientation_report
        assert (report.rest_up, report.rest_up_source) == (up, "set")
        assert (report.rest_forward, report.rest_forward_source) == (forward, "set")
        # Returned to pybvh's reading, the mirrored rest pose gives the same.
        clip.rest_up = None
        clip.rest_forward = None
        assert (clip.rest_up, clip.rest_forward) == (up, forward)

    def test_the_automatic_axis_keeps_both(self, call):
        # The automatic axis is rest left, x, across both stated axes.
        self._assert_stated(_mirrored(call, _stated_body()), "+z", "+y")

    def test_a_lateral_axis_along_the_stated_forward_reverses_it(self, call):
        self._assert_stated(_mirrored(call, _stated_body(), lateral="y"), "+z", "-y")

    def test_a_lateral_axis_along_the_stated_up_reverses_it(self, call):
        self._assert_stated(_mirrored(call, _stated_body(), lateral="-z"), "-z", "+y")


class TestMirrorLeavesTheSourceAndARefusedEdit:
    def test_the_source_keeps_its_stated_axes(self):
        clip = _stated_body()
        clip.mirror(lateral="y")
        assert (clip.rest_up, clip.rest_forward) == ("+z", "+y")

    def test_a_refused_edit_in_place_leaves_them_as_they_were(self):
        # The setters permit root_pos and joint_angles to disagree on frame
        # count between two assignments; an edit in place refuses such a clip.
        clip = _stated_body()
        clip.joint_angles = clip.joint_angles[:-1]
        with pytest.raises(ValueError, match="disagree on frame count"):
            clip.mirror(lateral="y", inplace=True)
        clip.root_pos = clip.root_pos[:-1]
        assert (clip.rest_up, clip.rest_forward) == ("+z", "+y")


def _scaled_in_place(clip):
    clip.scale(2.0, inplace=True)
    return clip


def _renamed_through_copy_nodes(clip):
    table = clip.to_node_table()
    table[clip.node_index["Index1"]]["name"] = "IndexBase"
    return clip.copy(nodes=table)


class TestTheStatedAxesTravel:
    """Both stated axes are the user's settings (ADR 0003): every clip pybvh
    derives keeps them, stated, as it keeps a set world up, and so does a
    resize by a positive factor, which turns no axis (#237). Prior art for
    rest up alone: TestAStatedRestUpTravels."""

    DERIVED = {
        "copy": lambda clip: clip.copy(),
        "slice": lambda clip: clip[1:],
        "concatenation": lambda clip: clip + clip[1:],
        "resample": lambda clip: clip.resample(60),
        "scale": lambda clip: clip.scale(2.0),
        "scale, in place": _scaled_in_place,
        "rotate_vertical": lambda clip: transforms.rotate_vertical(clip, 90, degrees=True),
        "translate_root": lambda clip: transforms.translate_root(clip, [1.0, 2.0, 3.0]),
        "pickle": lambda clip: pickle.loads(pickle.dumps(clip)),
        "extract_joints": lambda clip: clip.extract_joints(["Wrist", "Index1", "Middle1"]),
        "copy(nodes=)": _renamed_through_copy_nodes,
    }

    @pytest.mark.parametrize("derive", DERIVED.values(), ids=DERIVED)
    def test_the_derived_clip_keeps_both(self, derive):
        report = derive(_stated_hand()).orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+z", "set")
        assert (report.rest_forward, report.rest_forward_source) == ("+x", "set")

    def test_a_concatenation_keeps_those_of_its_first_clip(self):
        first, second = _stated_hand(), hand()
        second.rest_up = "-z"
        second.rest_forward = "-x"
        report = (first + second).orientation_report
        assert (report.rest_up, report.rest_forward) == ("+z", "+x")


RETARGET_CALLS = {
    "copy": lambda clip, skeleton: clip.retarget(skeleton),
    "in place": lambda clip, skeleton: clip.retarget(skeleton, inplace=True),
}


@pytest.mark.parametrize("call", RETARGET_CALLS.values(), ids=RETARGET_CALLS)
class TestRetargetTakesTheStatedAxesOfNewSkeleton:
    """retarget gives its result new_skeleton's rest pose, so it gives it
    new_skeleton's stated axes, or none: the source's statements describe a
    rest pose the result no longer has (#237)."""

    @staticmethod
    def _retargeted(call, clip, skeleton):
        result = call(clip, skeleton)
        return clip if result is None else result

    def test_a_new_skeleton_with_none_gives_pybvh_s_reading(self, call):
        result = self._retargeted(call, _stated_hand(), hand())
        report = result.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+x", "largest_spread")
        assert (report.rest_forward, report.rest_forward_source) == ("+y", "default")

    def test_a_new_skeleton_with_stated_axes_gives_them(self, call):
        skeleton = hand()
        skeleton.rest_up = "-z"
        skeleton.rest_forward = "-x"
        for clip in (hand(), _stated_hand()):
            report = self._retargeted(call, clip, skeleton).orientation_report
            assert (report.rest_up, report.rest_up_source) == ("-z", "set")
            assert (report.rest_forward, report.rest_forward_source) == ("-x", "set")

    def test_world_up_stays(self, call):
        # The stated hand guessed world up +z from its stated rest up; the
        # result keeps it, though new_skeleton's rest up, read again, is +x.
        clip = _stated_hand()
        assert clip.world_up == "+z"
        report = self._retargeted(call, clip, hand()).orientation_report
        assert (report.world_up, report.world_up_source) == ("+z", "rest_up")
        assert report.rest_up == "+x"


def _hand_with_its_rest_up_along_z():
    """The hand with its fingers along z, so that its rest up, from the
    largest spread, is +z."""
    table = hand().to_node_table()
    for row in table:
        x, y, z = row["offset"]
        row["offset"] = [z, y, x]
    return hand().copy(nodes=table)


def _hand_mapping_cleared():
    """The hand after `lr_mapping = None`, which starts its own guess again."""
    clip = hand()
    clip.lr_mapping = None
    return clip


# A clip whose world-up guess is not made yet, an in-place edit that changes
# the rest up the guess falls back to, and the world up its copy keeps: the
# stated hand guesses +z from its stated rest up, the hand +x from its own.
PENDING_GUESS_EDITS = {
    "stated, retarget": (_stated_hand, lambda c: c.retarget(hand(), inplace=True), "+z"),
    "stated, reorient_rest_up": (
        _stated_hand,
        lambda c: c.reorient_rest_up("+y", inplace=True),
        "+z",
    ),
    "mapping cleared, retarget": (
        _hand_mapping_cleared,
        lambda c: c.retarget(_hand_with_its_rest_up_along_z(), inplace=True),
        "+x",
    ),
    "mapping cleared, reorient_rest_up": (
        _hand_mapping_cleared,
        lambda c: c.reorient_rest_up("+z", inplace=True),
        "+x",
    ),
}


@pytest.mark.parametrize(
    ("make", "edit", "world_up"), PENDING_GUESS_EDITS.values(), ids=PENDING_GUESS_EDITS
)
def test_an_in_place_edit_keeps_a_guess_not_made_yet(make, edit, world_up):
    # A copy guesses world up on its source before the edit (ADR 0003): an
    # edit in place guesses it before the edit too, not from the edited
    # rest pose.
    clip = make()
    edit(clip)
    assert clip.world_up == world_up


def _test3_guess_pending():
    """bvh_test3 with its world-up override cleared: its guess, not made
    yet, warns that the rest pose and the first frame disagree."""
    clip = read_bvh_file(BVH_DIR / "bvh_test3.bvh", world_up="+z")
    clip.world_up = "auto"
    return clip


# An in-place edit refused by its own check, and the start of its message.
REFUSED_IN_PLACE = {
    "mirror": (
        lambda c: transforms.mirror(c, lr_mapping={"Nope": "Nada"}, inplace=True),
        "lr_mapping references unknown joint names",
    ),
    "rotate_vertical": (
        lambda c: transforms.rotate_vertical(c, 1.0, world_up="up", inplace=True),
        "Axis must be one of",
    ),
    "change_euler_order": (
        lambda c: c.change_euler_order("QQQ", inplace=True),
        "the channels should be",
    ),
}


@pytest.mark.parametrize(("edit", "match"), REFUSED_IN_PLACE.values(), ids=REFUSED_IN_PLACE)
def test_an_in_place_edit_refuses_before_it_guesses(edit, match):
    # The guess an in-place edit makes first comes after its checks: a
    # refused edit raises its own error, not the guess's warning.
    clip = _test3_guess_pending()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=match):
            edit(clip)


def test_writing_a_file_loses_both_stated_axes(tmp_path):
    # The BVH format has no field for them: the clip read back gives
    # pybvh's reading of the hand, rest up +x and the default +y.
    path = tmp_path / "hand.bvh"
    _stated_hand().write(path)
    report = read_bvh_file(path).orientation_report
    assert (report.rest_up, report.rest_up_source) == ("+x", "largest_spread")
    assert (report.rest_forward, report.rest_forward_source) == ("+y", "default")
