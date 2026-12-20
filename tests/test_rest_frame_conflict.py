"""A stated rest forward that pybvh cannot honour is refused at use (#237).

A fact the user set is never overruled by one pybvh reads. Where a stated
rest forward conflicts, neither side can win, so the clip is refused at use,
as a clip with no body is: ``orientation_report.rest_frame_conflict`` holds
the sentence, reading the report never raises, and every operation that
reads rest forward, rest left or the facing raises it. The two conflicts:

1. The L/R pairs contradict the stated forward. ``bvh_test1.bvh`` has rest
   up ``'+z'`` (its head) and rest left ``'-x'`` (its pairs), so it faces
   ``-x × +z = '+y'``; a stated ``'+x'`` differs by axis, ``'-y'`` by sign.
2. The stated forward lies along a computed rest up. The hand's rest up is
   ``'+x'``, from its largest spread, and ``'+x'`` or ``'-x'`` is stated;
   on ``bvh_test1.bvh``, ``'+z'`` or ``'-z'``, along its head, where the
   pairs contradict it as well: the rest up is checked first, as stating it
   is what lets the pairs be read against it.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from default_rest_forward_clips import hand
from synthetic_bvh import make_nameless_lr_bvh

from pybvh import harmonize, read_bvh_file, transforms
from pybvh.analysis import facing_frame, root_trajectory

BVH_DIR = Path(__file__).parent.parent / "bvh_data"


def _body(rest_forward):
    clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh")
    clip.rest_forward = rest_forward
    return clip


def _hand(rest_forward):
    clip = hand()
    clip.rest_forward = rest_forward
    return clip


# Each conflicted clip, with the stated axis, the axis it conflicts with,
# and what the message must name as the fixes.
PAIRS_FIXES = ("bvh.lr_mapping = ", "bvh.rest_forward = None")
# mirror(lr_mapping=)'s own conflict: the fixes of that call.
GIVEN_PAIRS_FIXES = ("`lr_mapping=`", "`lateral=`", "bvh.rest_forward = None")
REST_UP_FIXES = ("bvh.rest_up = ",)
CONFLICTS = {
    "pairs, by axis": (lambda: _body("+x"), "'+x'", "'+y'", PAIRS_FIXES),
    "pairs, by sign": (lambda: _body("-y"), "'-y'", "'+y'", PAIRS_FIXES),
    "along the computed rest up": (lambda: _hand("+x"), "'+x'", "'+x'", REST_UP_FIXES),
    "along the computed rest down": (lambda: _hand("-x"), "'-x'", "'+x'", REST_UP_FIXES),
    "along a named rest up": (lambda: _body("+z"), "'+z'", "'+z'", REST_UP_FIXES),
    "along a named rest down": (lambda: _body("-z"), "'-z'", "'+z'", REST_UP_FIXES),
}
# The conflicts on a clip with L/R pairs, which mirror reads before rest
# left: on the hand, it finds no pair to swap.
CONFLICTS_WITH_PAIRS = {
    name: CONFLICTS[name]
    for name in (
        "pairs, by axis",
        "pairs, by sign",
        "along a named rest up",
        "along a named rest down",
    )
}


def _check_message(message, stated, other, fixes):
    assert f"you stated, {stated}" in message
    assert other in message.replace(f"you stated, {stated}", "")
    for fix in fixes:
        assert fix in message


class TestTheReportRecordsTheConflict:
    @pytest.mark.parametrize(
        ("make", "stated", "other", "fixes"), CONFLICTS.values(), ids=CONFLICTS
    )
    def test_the_report_holds_the_sentence(self, make, stated, other, fixes):
        clip = make()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            conflict = clip.orientation_report.rest_frame_conflict
        assert conflict is not None
        _check_message(conflict, stated, other, fixes)

    NO_CONFLICT = {
        "bvh_test1, nothing stated": lambda: read_bvh_file(BVH_DIR / "bvh_test1.bvh"),
        "bvh_test1, the measured forward stated": lambda: _body("+y"),
        "hand, nothing stated": hand,
        "hand, a forward off rest up": lambda: _hand("+z"),
    }

    @pytest.mark.parametrize("make", NO_CONFLICT.values(), ids=NO_CONFLICT)
    def test_none_without_a_conflict(self, make):
        assert make().orientation_report.rest_frame_conflict is None


def _across(clip):
    """An axis off the clip's rest up, for a turn of its rest forward."""
    return "+x" if clip.rest_up[1] != "x" else "+z"


# Every operation that reads rest forward, rest left or the facing; mirror
# with its automatic lateral axis reads rest left, in REFUSED_WITH_PAIRS.
REFUSED = {
    "rest_forward": lambda b: b.rest_forward,
    "rest_forward_axis": lambda b: b.rest_forward_axis,
    "forward_at": lambda b: b.forward_at(0),
    "left_at": lambda b: b.left_at(0),
    "facing_frame": lambda b: facing_frame(b),
    "Bvh.facing_frame": lambda b: b.facing_frame(),
    "root_trajectory": lambda b: root_trajectory(b),
    "Bvh.root_trajectory": lambda b: b.root_trajectory(),
    "reorient_rest_forward": lambda b: transforms.reorient_rest_forward(b, _across(b)),
    "Bvh.reorient_rest_forward, in place": lambda b: b.reorient_rest_forward(
        _across(b), inplace=True
    ),
    "harmonize(target_rest_forward=)": lambda b: harmonize([b], target_rest_forward=_across(b)),
}
REFUSED_WITH_PAIRS = {
    "mirror": lambda b: transforms.mirror(b),
    "Bvh.mirror, in place": lambda b: b.mirror(inplace=True),
}


class TestTheOperationsRefuseTheClip:
    @pytest.mark.parametrize(
        ("make", "stated", "other", "fixes"), CONFLICTS.values(), ids=CONFLICTS
    )
    @pytest.mark.parametrize("call", REFUSED.values(), ids=REFUSED)
    def test_it_raises_the_conflict(self, call, make, stated, other, fixes):
        clip = make()
        with pytest.raises(ValueError, match="you stated") as raised:
            call(clip)
        assert str(raised.value) == clip.orientation_report.rest_frame_conflict
        _check_message(str(raised.value), stated, other, fixes)

    @pytest.mark.parametrize(
        ("make", "stated", "other", "fixes"),
        CONFLICTS_WITH_PAIRS.values(),
        ids=CONFLICTS_WITH_PAIRS,
    )
    @pytest.mark.parametrize("call", REFUSED_WITH_PAIRS.values(), ids=REFUSED_WITH_PAIRS)
    def test_mirror_raises_the_conflict(self, call, make, stated, other, fixes):
        clip = make()
        with pytest.raises(ValueError, match="you stated") as raised:
            call(clip)
        _check_message(str(raised.value), stated, other, fixes)


# What reads rest up alone, the world, or the report, and mirror along an
# axis the caller gives, which reads no rest left.
NOT_REFUSED = {
    "orientation_report": lambda b: b.orientation_report,
    "rest_up": lambda b: b.rest_up,
    "rest_up_axis": lambda b: b.rest_up_axis,
    "world_up": lambda b: b.world_up,
    "world_up_axis": lambda b: b.world_up_axis,
    "has_lr_geometry": lambda b: b.has_lr_geometry,
}
NOT_REFUSED_WITH_PAIRS = {
    "mirror(lateral='x')": lambda b: transforms.mirror(b, lateral="x"),
    "Bvh.mirror(lateral='+y'), in place": lambda b: b.mirror(lateral="+y", inplace=True),
}


class TestWhatIsNotRefused:
    @pytest.mark.parametrize("make", [entry[0] for entry in CONFLICTS.values()], ids=CONFLICTS)
    @pytest.mark.parametrize("call", NOT_REFUSED.values(), ids=NOT_REFUSED)
    def test_it_answers(self, call, make):
        call(make())

    @pytest.mark.parametrize(
        "make", [entry[0] for entry in CONFLICTS_WITH_PAIRS.values()], ids=CONFLICTS_WITH_PAIRS
    )
    @pytest.mark.parametrize("call", NOT_REFUSED_WITH_PAIRS.values(), ids=NOT_REFUSED_WITH_PAIRS)
    def test_mirror_along_a_given_axis_answers(self, call, make):
        call(make())

    @pytest.mark.parametrize("make", [entry[0] for entry in CONFLICTS.values()], ids=CONFLICTS)
    def test_rest_up_is_pybvh_s_reading(self, make):
        # The head of bvh_test1 gives +z, the hand's largest spread +x.
        clip = make()
        expected = "+x" if clip.orientation_report.rest_up_source == "largest_spread" else "+z"
        assert clip.rest_up == expected

    @pytest.mark.parametrize(
        "make", [entry[0] for entry in CONFLICTS_WITH_PAIRS.values()], ids=CONFLICTS_WITH_PAIRS
    )
    def test_the_pairs_still_give_a_left(self, make):
        # rest_left is what the pairs measure, whatever was stated:
        # bvh_test1's left -x, and has_lr_geometry says the pairs give one.
        clip = make()
        assert clip.orientation_report.rest_left == "-x"
        assert clip.has_lr_geometry is True


class TestAStatedForwardThatAgrees:
    """A stated rest forward the pairs agree with costs nothing: bvh_test1
    faces +y, measured, and +y is stated."""

    @pytest.mark.parametrize("call", REFUSED.values(), ids=REFUSED)
    def test_nothing_raises(self, call):
        call(_body("+y"))

    @pytest.mark.parametrize("call", REFUSED_WITH_PAIRS.values(), ids=REFUSED_WITH_PAIRS)
    def test_mirror_answers(self, call):
        call(_body("+y"))

    def test_has_lr_geometry_stays_true_with_source_set(self):
        clip = _body("+y")
        report = clip.orientation_report
        assert (report.rest_forward, report.rest_forward_source) == ("+y", "set")
        assert report.rest_left == "-x"
        assert clip.has_lr_geometry is True


class TestTheSettersStayOrderFree:
    """Assigning rest forward along the computed rest up is accepted; the
    clip is refused until rest up is stated as well."""

    def test_stating_rest_up_next_resolves_the_conflict(self):
        clip = hand()
        clip.rest_forward = "+x"
        with pytest.raises(ValueError, match="`bvh.rest_up = ...`"):
            clip.forward_at(0)
        clip.rest_up = "+z"
        assert clip.orientation_report.rest_frame_conflict is None
        assert clip.rest_forward == "+x"
        turned = clip.reorient_rest_forward("-y")
        assert (turned.rest_up, turned.rest_forward) == ("+z", "-y")

    def test_rest_up_first_raises_nothing(self):
        clip = hand()
        clip.rest_up = "+z"
        clip.rest_forward = "+x"
        assert clip.orientation_report.rest_frame_conflict is None
        assert clip.rest_forward == "+x"


def test_drawing_raises_the_conflict():
    # The camera of a drawing reads the facing.
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from pybvh import bvhplot

    with pytest.raises(ValueError, match="you stated") as raised:
        bvhplot.frame(_body("+x"), 0, show=False)
    _check_message(str(raised.value), "'+x'", "'+y'", PAIRS_FIXES)


class TestCorrectingThePairsResolvesTheConflict:
    """The conflict read in the report is resolved by the fix it names,
    correcting lr_mapping: bvh_test1 with '-y' stated, its pairs taken the
    other way round, gives rest left '+x', so against rest up '+z' it faces
    '-y', as stated."""

    @staticmethod
    def _corrected():
        clip = _body("-y")
        assert clip.orientation_report.rest_frame_conflict is not None
        clip.lr_mapping = {
            right: left for left, right in clip.lr_mapping.items() if left.startswith("Left")
        }
        return clip

    def test_the_report_holds_no_conflict(self):
        report = self._corrected().orientation_report
        assert report.rest_frame_conflict is None
        assert (report.rest_left, report.rest_forward) == ("+x", "-y")

    @pytest.mark.parametrize(
        "call",
        {**REFUSED, **REFUSED_WITH_PAIRS}.values(),
        ids={**REFUSED, **REFUSED_WITH_PAIRS},
    )
    def test_the_operations_answer(self, call):
        call(self._corrected())


class TestMirrorWithGivenPairs:
    """mirror(lr_mapping=) with its automatic axis reflects across the plane
    of the pairs it is given, so it refuses a stated forward they contradict,
    on a clip whose own pairs contradict nothing. The nameless rig has no
    pairs of its own; J2 / J3 give rest left '-x', so against rest up '+y'
    it faces '-z', and a stated '+x' differs by axis."""

    @staticmethod
    def _nameless(rest_forward):
        clip = make_nameless_lr_bvh()
        clip.rest_up = "+y"
        clip.rest_forward = rest_forward
        return clip

    @staticmethod
    def _check_given_pairs_message(message, stated, other):
        # The clip's own pairs and lr_mapping are not at fault, and the clip
        # is refused by this call only: the fixes are those of the call.
        _check_message(message, stated, other, GIVEN_PAIRS_FIXES)
        assert "bvh.lr_mapping" not in message
        assert "every operation" not in message

    def test_it_raises_the_conflict(self):
        clip = self._nameless("+x")
        assert clip.orientation_report.rest_frame_conflict is None
        with pytest.raises(ValueError, match="you stated") as raised:
            clip.mirror(lr_mapping={"J2": "J3"})
        self._check_given_pairs_message(str(raised.value), "'+x'", "rest left '-x'")

    def test_a_forward_along_the_rest_up_of_the_pairs_raises(self):
        # The nameless rig with no named up joint and wide hips: its rest
        # up is '+x', from its largest spread, so a stated '+y' conflicts
        # with nothing; J2 / J3 are a leg pair, which gives rest up '+y'.
        table = make_nameless_lr_bvh().to_node_table()
        for row in table:
            row["name"] = {"Hips": "J0", "Spine": "J1"}.get(row["name"], row["name"])
            if row["name"] in ("J2", "J3"):
                row["offset"] = [-30.0 if row["name"] == "J2" else 30.0, -5.0, 0.0]
        clip = make_nameless_lr_bvh().copy(nodes=table)
        clip.rest_forward = "+y"
        assert clip.orientation_report.rest_frame_conflict is None
        with pytest.raises(ValueError, match="you stated") as raised:
            clip.mirror(lr_mapping={"J2": "J3"})
        self._check_given_pairs_message(str(raised.value), "'+y'", "'+y' (source 'leg_pair')")

    def test_pairs_that_agree_answer(self):
        mirrored = self._nameless("-z").mirror(lr_mapping={"J2": "J3"})
        assert (mirrored.rest_up, mirrored.rest_forward) == ("+y", "-z")

    def test_a_given_axis_answers(self):
        self._nameless("+x").mirror(lr_mapping={"J2": "J3"}, lateral="x")


# Every clip of the repo's corpus with a body, nothing stated.
CORPUS = sorted(BVH_DIR.glob("*.bvh")) + sorted(
    path for path in (BVH_DIR / "synthetic").glob("*.bvh") if "two_figures" not in path.name
)


class TestNothingStated:
    """With nothing stated, no clip conflicts, and has_lr_geometry, now
    rest_left is not None, says what it said before #237: that rest forward
    is measured."""

    @pytest.mark.parametrize("path", CORPUS, ids=[path.name for path in CORPUS])
    def test_as_before(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            clip = read_bvh_file(path)
        report = clip.orientation_report
        assert report.rest_frame_conflict is None
        assert clip.has_lr_geometry == (report.rest_forward_source == "lr_geometry")
