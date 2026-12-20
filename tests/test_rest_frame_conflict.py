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
   ``'+x'``, from its largest spread, and ``'+x'`` or ``'-x'`` is stated.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from default_rest_forward_clips import hand

from pybvh import read_bvh_file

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
REST_UP_FIXES = ("bvh.rest_up = ",)
CONFLICTS = {
    "pairs, by axis": (lambda: _body("+x"), "'+x'", "'+y'", PAIRS_FIXES),
    "pairs, by sign": (lambda: _body("-y"), "'-y'", "'+y'", PAIRS_FIXES),
    "along the computed rest up": (lambda: _hand("+x"), "'+x'", "'+x'", REST_UP_FIXES),
    "along the computed rest down": (lambda: _hand("-x"), "'-x'", "'+x'", REST_UP_FIXES),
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
