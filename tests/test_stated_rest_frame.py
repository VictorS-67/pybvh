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
