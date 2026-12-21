"""The two promises of every edit of a ``Bvh`` that takes ``inplace=`` (#242).

1. A refused in-place call changes nothing: it raises its own error, no
   warning comes first, and the clip is as it was.
2. A call with ``inplace=False``, refused or accepted, leaves its source as
   it was, the world-up guess the source has not made yet included. A
   refused call is checked on every clip. An accepted call is checked on a
   source whose guess is made, on one with no frames and on one with every
   setting stated: a copy of a clip with frames makes the guess on its
   source first (ADR 0003).

The edits are found by their signature, so a new edit must register here.
Each case runs on a clip and on its twin, a clip made the same way that no
edit touches; "as it was" is judged by comparing the two through the public
surface after the call, and through the private world-up guesses, which no
public member reads without making them.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from pybvh import Bvh, nodes_from_table, read_bvh_file

BVH_DIR = Path(__file__).parent.parent / "bvh_data"


# ----------------------------------------------------------------------
# The clips
# ----------------------------------------------------------------------


def _guess_pending() -> Bvh:
    """bvh_test3 with its world-up override cleared: its guess, not made
    yet, warns that the rest pose and the first frame disagree."""
    clip = read_bvh_file(BVH_DIR / "bvh_test3.bvh", world_up="+z")
    clip.world_up = "auto"
    return clip


def _guess_made() -> Bvh:
    """bvh_test1 as read: its world up is guessed at load, which warns of
    nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_bvh_file(BVH_DIR / "bvh_test1.bvh")


def _no_frames() -> Bvh:
    """bvh_test1's skeleton with no frame: it guesses world up on first
    read, and a clip derived before that guesses its own."""
    clip = read_bvh_file(BVH_DIR / "bvh_test1.bvh", world_up="+z")
    return Bvh(nodes=nodes_from_table(clip.to_node_table()))


def _settings_stated() -> Bvh:
    """blender_mixed, whose joints translate, with every setting stated as
    the value pybvh reads on it, so that none conflicts."""
    path = BVH_DIR / "synthetic" / "blender_mixed.bvh"
    return read_bvh_file(
        path,
        world_up="+y",
        lr_mapping=read_bvh_file(path, world_up="+y").lr_mapping,
        body_anchor="Hips",
        rest_up="+y",
        rest_forward="+z",
    )


CLIPS: dict[str, Callable[[], Bvh]] = {
    "guess pending": _guess_pending,
    "guess made": _guess_made,
    "no frames": _no_frames,
    "settings stated": _settings_stated,
}


# ----------------------------------------------------------------------
# What "as it was" reads
# ----------------------------------------------------------------------


def _messages(caught: list[warnings.WarningMessage]) -> list[str]:
    return [f"{w.category.__name__}: {w.message}" for w in caught]


def _world_up_guess(clip: Bvh) -> dict[str, Any]:
    """What shows whether the clip has made its world-up guess yet, and
    whether it has warned about it.

    No public member reads the guess without making it: ``world_up`` and
    ``orientation_report`` both make it. A copy shows it instead. A copy
    of a clip with frames makes the guess on the clip first, warning
    there unless it warned before; a copy of a clip with no frames
    inherits the guess the clip made, and none it has not made yet
    (``world_up_inherited``). Read first, as it makes the guess.
    """
    # Private, and read before the copy and the read make the guess: on a
    # clip with frames, a guess made without its warning shows through
    # no public member as other than a pending one.
    guesses = (clip._derived.inferred_world_up, clip._derived.inherited_world_up)
    with warnings.catch_warnings(record=True) as on_copy:
        warnings.simplefilter("always")
        derived = clip.copy()
    with warnings.catch_warnings(record=True) as on_read:
        warnings.simplefilter("always")
        _ = clip.world_up
    report = derived.orientation_report
    return {
        "guesses made (inferred, inherited)": guesses,
        "warnings when copied": _messages(on_copy),
        "copy inherits world up": report.world_up_inherited,
        "copy's world up": report.world_up,
        "warnings when read after": _messages(on_read),
    }


def _public_state(clip: Bvh) -> dict[str, Any]:
    """Every value the contract compares, but the arrays."""
    report = clip.orientation_report
    return {
        "skeleton": [
            (
                node.name,
                None if node.parent is None else node.parent.name,
                tuple(node.offset.tolist()),
                None
                if node.is_end_site()
                else (tuple(node.pos_channels), tuple(node.rot_channels)),
            )
            for node in clip.nodes
        ],
        "frame_time": clip.frame_time,
        "lr_mapping": clip.lr_mapping,
        "body_anchor": None if report.body_anchor is None else report.body_anchor.name,
        "body_anchor_source": report.body_anchor_source,
        "rest_up": (report.rest_up, report.rest_up_source),
        "rest_left": report.rest_left,
        "rest_forward": (report.rest_forward, report.rest_forward_source),
        "rest_frame_conflict": report.rest_frame_conflict,
        "world_up": (report.world_up, report.world_up_source, report.world_up_inherited),
        "lr_mapping_source": report.lr_mapping_source,
    }


def _assert_as_it_was(clip: Bvh, twin: Bvh) -> None:
    assert _world_up_guess(clip) == _world_up_guess(twin)
    for name in ("root_pos", "joint_angles", "joint_translations"):
        np.testing.assert_array_equal(getattr(clip, name), getattr(twin, name), err_msg=name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _public_state(clip) == _public_state(twin)


# ----------------------------------------------------------------------
# The table of refused arguments
# ----------------------------------------------------------------------


class Refusal(NamedTuple):
    """A call an edit refuses, with ``inplace`` its second argument, and
    the error it documents for it."""

    call: Callable[[Bvh, bool], Any]
    error: type[Exception]
    match: str


def _rotations(clip: Bvh, size: int, extra_frames: int = 1) -> np.ndarray:
    """Identity rotations, *size* numbers each, for each joint of the clip
    and *extra_frames* frames more than it has: by default an array every
    ``from_*`` refuses, with 0 one each takes."""
    identity = {
        3: [0.0, 0.0, 0.0],
        4: [1.0, 0.0, 0.0, 0.0],
        6: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        9: np.eye(3),
    }[size]
    rows = np.asarray(identity, dtype=np.float64)
    return np.tile(rows, (clip.frame_count + extra_frames, clip.joint_count) + (1,) * rows.ndim)


def _rest_up(clip: Bvh) -> str:
    """The rest up of a clip that holds only the clip's skeleton, which is
    the clip's own on every clip here: it reads nothing on the clip but its
    node table, which makes no world-up guess."""
    return Bvh(nodes=nodes_from_table(clip.to_node_table())).rest_up


# Each edit, and the calls it refuses: one per point where a refusal runs,
# where that point is cheap to name (before or after the copy, after a write).
REFUSED: dict[str, dict[str, Refusal]] = {
    "add_position_noise": {
        "negative sigma": Refusal(
            lambda c, i: c.add_position_noise(-1.0, inplace=i), ValueError, "sigma must be >= 0"
        ),
    },
    "add_rotation_noise": {
        "negative sigma": Refusal(
            lambda c, i: c.add_rotation_noise(-1.0, inplace=i), ValueError, "sigma must be >= 0"
        ),
    },
    "change_euler_order": {
        "unknown axes": Refusal(
            lambda c, i: c.change_euler_order("QQQ", inplace=i),
            ValueError,
            "the channels should be",
        ),
    },
    "drop_frames": {
        "rate of 1": Refusal(
            lambda c, i: c.drop_frames(1.0, inplace=i), ValueError, "drop_rate must be in"
        ),
    },
    "from_6d": {
        "a frame too many": Refusal(
            lambda c, i: c.from_6d(_rotations(c, 6), inplace=i), ValueError, "frames, but the clip"
        ),
    },
    "from_axisangle": {
        "a frame too many": Refusal(
            lambda c, i: c.from_axisangle(_rotations(c, 3), inplace=i),
            ValueError,
            "frames, but the clip",
        ),
    },
    "from_quat": {
        "a frame too many": Refusal(
            lambda c, i: c.from_quat(_rotations(c, 4), inplace=i),
            ValueError,
            "frames, but the clip",
        ),
    },
    "from_rotmat": {
        "a frame too many": Refusal(
            lambda c, i: c.from_rotmat(_rotations(c, 9), inplace=i),
            ValueError,
            "frames, but the clip",
        ),
    },
    "mirror": {
        "mapping of unknown joints": Refusal(
            lambda c, i: c.mirror(lr_mapping={"Nope": "Nada"}, inplace=i),
            ValueError,
            "lr_mapping references unknown joint names",
        ),
    },
    "reorient_rest_forward": {
        "unknown axis": Refusal(
            lambda c, i: c.reorient_rest_forward("up", inplace=i), ValueError, "Axis must be one of"
        ),
        # Checked after the axis is read, against the clip's rest up.
        "along rest up": Refusal(
            lambda c, i: c.reorient_rest_forward(_rest_up(c), inplace=i),
            ValueError,
            "cannot be parallel to rest_up",
        ),
    },
    "reorient_rest_up": {
        "unknown axis": Refusal(
            lambda c, i: c.reorient_rest_up("up", inplace=i), ValueError, "Axis must be one of"
        ),
    },
    "reorient_world_up": {
        "unknown axis": Refusal(
            lambda c, i: c.reorient_world_up("up", inplace=i), ValueError, "Axis must be one of"
        ),
    },
    "retarget": {
        "not a clip": Refusal(
            lambda c, i: c.retarget("Hips", inplace=i),  # type: ignore[arg-type]
            ValueError,
            "new_skeleton must be a Bvh object",
        ),
        # A reference of 3 of the clip's joints, built from its node table
        # (as _rest_up is): strict, the rest of the joints have no match.
        "strict, joints with no match": Refusal(
            lambda c, i: c.retarget(
                Bvh(nodes=nodes_from_table(c.to_node_table())).extract_joints(c.joint_names[:3]),
                strict=True,
                inplace=i,
            ),
            ValueError,
            "not found in new_skeleton and strict=True",
        ),
    },
    "rotate_vertical": {
        "unknown world up": Refusal(
            lambda c, i: c.rotate_vertical(1.0, world_up="up", inplace=i),
            ValueError,
            "Axis must be one of",
        ),
        # The kernel checks an explicit pivot's shape, after the copy.
        "pivot of bad shape": Refusal(
            lambda c, i: c.rotate_vertical(1.0, world_up="+y", pivot=(1.0, 2.0), inplace=i),
            ValueError,
            "an explicit pivot must have shape",
        ),
        # The same, with world up read from the clip before the check.
        "pivot of bad shape, world up read": Refusal(
            lambda c, i: c.rotate_vertical(1.0, pivot=(1.0, 2.0), inplace=i),
            ValueError,
            "an explicit pivot must have shape",
        ),
    },
    "scale": {
        "not a scalar": Refusal(
            lambda c, i: c.scale("2", inplace=i),  # type: ignore[arg-type]
            TypeError,
            "scale must be a scalar",
        ),
        "zero": Refusal(lambda c, i: c.scale(0.0, inplace=i), ValueError, "scale must be positive"),
        # Refused when the offsets are replaced, after the write of root_pos.
        "nan": Refusal(lambda c, i: c.scale(float("nan"), inplace=i), ValueError, "finite"),
        "inf": Refusal(lambda c, i: c.scale(float("inf"), inplace=i), ValueError, "finite"),
    },
    "translate_root": {
        "offset of bad shape": Refusal(
            lambda c, i: c.translate_root((1.0, 2.0), inplace=i),
            ValueError,
            "offset must have shape",
        ),
    },
}


# Each edit, and a call of it that it takes, with inplace=False.
ACCEPTED: dict[str, Callable[[Bvh], Any]] = {
    "add_position_noise": lambda c: c.add_position_noise(1.0, rng=np.random.default_rng(0)),
    "add_rotation_noise": lambda c: c.add_rotation_noise(0.1, rng=np.random.default_rng(0)),
    "change_euler_order": lambda c: c.change_euler_order("XYZ"),
    "drop_frames": lambda c: c.drop_frames(0.5, rng=np.random.default_rng(0)),
    "from_6d": lambda c: c.from_6d(_rotations(c, 6, extra_frames=0)),
    "from_axisangle": lambda c: c.from_axisangle(_rotations(c, 3, extra_frames=0)),
    "from_quat": lambda c: c.from_quat(_rotations(c, 4, extra_frames=0)),
    "from_rotmat": lambda c: c.from_rotmat(_rotations(c, 9, extra_frames=0)),
    # The lateral axis read from the clip's rest left.
    "mirror": lambda c: c.mirror(),
    "reorient_rest_forward": lambda c: c.reorient_rest_forward("+x"),
    "reorient_rest_up": lambda c: c.reorient_rest_up("+y"),
    "reorient_world_up": lambda c: c.reorient_world_up("+y"),
    "retarget": lambda c: c.retarget(_guess_made().scale(2.0)),
    # World up read from the clip.
    "rotate_vertical": lambda c: c.rotate_vertical(1.0),
    "scale": lambda c: c.scale(2.0),
    "translate_root": lambda c: c.translate_root((1.0, 2.0, 3.0)),
}


def _edits_taking_inplace() -> set[str]:
    """The public methods of ``Bvh`` with an ``inplace`` parameter."""
    return {
        name
        for name, method in inspect.getmembers(Bvh, inspect.isfunction)
        if not name.startswith("_") and "inplace" in inspect.signature(method).parameters
    }


@pytest.mark.parametrize("table", [REFUSED, ACCEPTED], ids=["refused", "accepted"])
def test_every_edit_that_takes_inplace_has_a_row(table):
    missing = sorted(_edits_taking_inplace() - table.keys())
    assert not missing, f"no row for: {', '.join(missing)}"


REFUSALS = {
    f"{edit}, {row}": refusal for edit, rows in REFUSED.items() for row, refusal in rows.items()
}


def _cases(rows: dict[str, Any], clip_names: list[str], faults: dict[str, str]) -> list[Any]:
    """Each of *rows* on each clip of *clip_names*; a case named in
    *faults*, a fault known on ``main``, is a strict xfail with its reason."""
    faults = dict(faults)
    cases = []
    for row, value in rows.items():
        for clip_name in clip_names:
            case = f"{row}, {clip_name}"
            marks = []
            if case in faults:
                marks = [pytest.mark.xfail(strict=True, reason=faults.pop(case))]
            cases.append(pytest.param(value, CLIPS[clip_name], id=case, marks=marks))
    assert not faults, f"known faults that name no case: {sorted(faults)}"
    return cases


# ----------------------------------------------------------------------
# Promise 1: a refused in-place call changes nothing
# ----------------------------------------------------------------------

# The cases that fail on main, and why.
IN_PLACE_FAULTS = {
    "scale, nan, guess made": "#240: scale(nan) writes root_pos before the offsets refuse it",
    "scale, nan, settings stated": "#240: scale(nan) writes root_pos before the offsets refuse it",
    "scale, inf, guess made": (
        "#240: scale(inf) multiplies the root's zero offset by inf, whose "
        "RuntimeWarning comes before the offsets refuse it"
    ),
    "scale, inf, settings stated": (
        "#240: scale(inf) multiplies the root's zero offset by inf, whose "
        "RuntimeWarning comes before the offsets refuse it"
    ),
    "scale, inf, guess pending": (
        "#240: scale(inf) takes its edit target, whose world-up guess warns, "
        "before the offsets refuse it"
    ),
    "scale, inf, no frames": (
        "#240: scale(inf) multiplies the root's zero offset by inf, whose "
        "RuntimeWarning comes before the offsets refuse it"
    ),
    "scale, nan, guess pending": (
        "#240: scale(nan) takes its edit target, whose world-up guess warns, "
        "before the offsets refuse it"
    ),
    "rotate_vertical, pivot of bad shape, guess pending": (
        "#240: the edit target's world-up guess warns before the kernel refuses the pivot's shape"
    ),
    "rotate_vertical, pivot of bad shape, world up read, guess pending": (
        "#240: rotate_vertical reads world up, whose guess warns, before the "
        "kernel refuses the pivot's shape"
    ),
    "rotate_vertical, pivot of bad shape, world up read, no frames": (
        "#240: rotate_vertical reads world up before the kernel refuses the "
        "pivot's shape, so the clip makes its guess"
    ),
    "reorient_world_up, unknown axis, guess pending": (
        "#240: reorient_world_up reads world up, whose guess warns, before it checks new_up"
    ),
    "reorient_world_up, unknown axis, no frames": (
        "#240: reorient_world_up reads world up before it checks new_up, so "
        "the clip makes its guess"
    ),
    "reorient_rest_up, unknown axis, no frames": (
        "#240: reorient_rest_up reads rest up, which makes the world-up "
        "guess, before it checks new_up"
    ),
    "reorient_rest_up, unknown axis, guess pending": (
        "#240: reorient_rest_up reads rest up, which makes the world-up "
        "guess without its warning, before it checks new_up"
    ),
    "reorient_rest_forward, along rest up, no frames": (
        "#240: reorient_rest_forward reads rest up, which makes the world-up "
        "guess, before it refuses new_forward"
    ),
    "reorient_rest_forward, along rest up, guess pending": (
        "#240: reorient_rest_forward reads rest up, which makes the world-up "
        "guess without its warning, before it refuses new_forward"
    ),
}


@pytest.mark.parametrize(("refusal", "make"), _cases(REFUSALS, list(CLIPS), IN_PLACE_FAULTS))
def test_a_refused_in_place_edit_changes_nothing(refusal, make):
    clip, twin = make(), make()
    # Warnings as errors: a warning given before the refusal raises
    # instead of the error the edit documents.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(refusal.error, match=refusal.match):
            refusal.call(clip, True)
    _assert_as_it_was(clip, twin)


# ----------------------------------------------------------------------
# Promise 2: a call with inplace=False leaves its source as it was
# ----------------------------------------------------------------------

# The sources of an accepted call. Not a clip with frames whose guess is
# pending: a copy makes the guess on its source first, so that the copy
# inherits it (ADR 0003). A call refused before its copy makes none, so a
# refused call runs on every clip.
SOURCES = ["guess made", "no frames", "settings stated"]

# The cases that fail on main, and why. On a clip with no frames, an edit
# that reads world up, rest up or rest left on its source, not on its copy,
# makes the source's world-up guess, which the copy and every later copy
# of the source inherit. On a clip whose guess is pending, a call refused
# after it reads world up or rest up on its source, or after its copy,
# has made the source's guess.
COPY_FAULTS = {
    "reorient_rest_up, unknown axis, no frames": (
        "#240: reorient_rest_up reads rest up on the source, which makes its "
        "world-up guess, before it checks new_up"
    ),
    "reorient_rest_up, unknown axis, guess pending": (
        "#240: reorient_rest_up reads rest up on the source, which makes its "
        "world-up guess, before it checks new_up"
    ),
    "reorient_rest_forward, along rest up, no frames": (
        "#240: reorient_rest_forward reads rest up on the source, which makes "
        "its world-up guess, before it refuses new_forward"
    ),
    "reorient_rest_forward, along rest up, guess pending": (
        "#240: reorient_rest_forward reads rest up on the source, which makes "
        "its world-up guess, before it refuses new_forward"
    ),
    "reorient_world_up, unknown axis, no frames": (
        "#240: reorient_world_up reads world up on the source before it checks new_up"
    ),
    "reorient_world_up, unknown axis, guess pending": (
        "#240: reorient_world_up reads world up on the source before it checks new_up"
    ),
    "rotate_vertical, pivot of bad shape, guess pending": (
        "#240: the copy makes the source's world-up guess before the kernel "
        "refuses the pivot's shape"
    ),
    "rotate_vertical, pivot of bad shape, world up read, no frames": (
        "#240: rotate_vertical reads world up on the source before the "
        "kernel refuses the pivot's shape"
    ),
    "rotate_vertical, pivot of bad shape, world up read, guess pending": (
        "#240: rotate_vertical reads world up on the source before the "
        "kernel refuses the pivot's shape"
    ),
    "scale, nan, guess pending": (
        "#240: the copy makes the source's world-up guess before the offsets refuse scale(nan)"
    ),
    "scale, inf, guess pending": (
        "#240: the copy makes the source's world-up guess before the offsets refuse scale(inf)"
    ),
}
# Theoretical, by Victor's triage (#241, round 3, and #242): each needs a
# clip with no frames.
ACCEPTED_FAULTS = {
    "mirror, no frames": (
        "theoretical (#241, round 3): the automatic-axis mirror reads rest "
        "left on the source before the copy"
    ),
    "rotate_vertical, no frames": (
        "theoretical (#241, round 3): rotate_vertical reads world up on the source before the copy"
    ),
    "reorient_rest_forward, no frames": (
        "theoretical (#242): reorient_rest_forward reads rest up and rest "
        "forward on the source, which makes its world-up guess"
    ),
    "reorient_rest_up, no frames": (
        "theoretical (#242): reorient_rest_up reads rest up on the source, "
        "which makes its world-up guess"
    ),
    "reorient_world_up, no frames": (
        "theoretical (#242): reorient_world_up reads world up on the source"
    ),
}


@pytest.mark.parametrize(("refusal", "make"), _cases(REFUSALS, list(CLIPS), COPY_FAULTS))
def test_a_refused_copy_leaves_the_source_as_it_was(refusal, make):
    clip, twin = make(), make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(refusal.error, match=refusal.match):
            refusal.call(clip, False)
    _assert_as_it_was(clip, twin)


@pytest.mark.parametrize(("call", "make"), _cases(ACCEPTED, SOURCES, ACCEPTED_FAULTS))
def test_an_accepted_copy_leaves_the_source_as_it_was(call, make):
    clip, twin = make(), make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call(clip)
    _assert_as_it_was(clip, twin)
