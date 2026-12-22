"""pybvh's part of the skill review-page: it opens a clip, tells two results apart, and makes the
data of a page's pictures from the runs of a review."""

from __future__ import annotations

import runpy
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from pybvh import Bvh, bvhplot, io, nodes_from_table, read_bvh_file

REPO = Path(__file__).resolve().parent.parent
PART = REPO / "scripts" / "review_page"


@pytest.fixture(scope="module")
def measure():
    return runpy.run_path(str(PART / "measure.py"))


@pytest.fixture(scope="module")
def figures():
    return runpy.run_path(str(PART / "figures.py"))["figures"]


def test_an_example_opens_with_the_body_anchor_that_its_row_names(measure):
    row = {"id": "plain", "file": "bvh_test1", "anchor": "Spine"}

    clip = measure["open_example"](row, REPO / "bvh_data")

    assert clip.body_anchor.name == "Spine"


def test_an_example_of_two_figures_opens_with_its_up_direction_and_a_numbered_anchor(measure):
    row = {"file": "two_figures_static_root", "world_up": "+z", "anchor": 1}

    clip = measure["open_example"](row, REPO / "bvh_data" / "synthetic")

    assert clip.world_up == "+z"
    assert clip.body_anchor is clip.nodes[1]


def words(measure, x):
    """What the part makes of ``x``, with arrays as lists."""
    if isinstance(x, (list, tuple)):
        return [words(measure, v) for v in x]
    if isinstance(x, dict):
        return {k: words(measure, v) for k, v in x.items()}
    own = measure["plain"](x, lambda y: words(measure, y))
    return getattr(x, "tolist", lambda: x)() if own is NotImplemented else own


@pytest.fixture
def six_channels():
    return read_bvh_file(REPO / "bvh_data" / "synthetic" / "hips_hands_6ch.bvh")


def test_a_clip_of_two_figures_with_none_named_has_words(measure):
    clip = read_bvh_file(REPO / "bvh_data" / "synthetic" / "two_figures_moving_root.bvh")

    assert words(measure, clip) == words(measure, measure["fresh"](clip))


@pytest.mark.parametrize(
    "change",
    [
        lambda clip: setattr(clip, "root_pos", clip.root_pos + 1),
        lambda clip: setattr(clip, "joint_angles", clip.joint_angles + 1),
        lambda clip: setattr(clip, "joint_translations", clip.joint_translations + 1),
        lambda clip: setattr(clip, "frame_time", clip.frame_time * 2),
        lambda clip: setattr(clip, "body_anchor", "Spine"),
        lambda clip: setattr(clip, "world_up", "-z"),
    ],
    ids=["root", "angles", "translations", "timing", "anchor", "up"],
)
def test_a_clip_that_differs_in_one_thing_has_other_words(measure, six_channels, change):
    changed = six_channels.copy()
    change(changed)

    assert words(measure, changed) != words(measure, six_channels)


def test_two_nodes_of_one_name_and_offset_have_other_words(measure):
    hand = {"name": "Hand", "parent": 0, "offset": [1, 0, 0], "rot_channels": ["Z", "X", "Y"]}
    world = {
        "name": "World",
        "parent": None,
        "offset": [0, 0, 0],
        "pos_channels": [],
        "rot_channels": [],
    }

    _, first, second = nodes_from_table([world, hand, hand])

    assert words(measure, first) != words(measure, second)


def test_each_function_that_the_probe_skips_exists(measure):
    owners = {"pybvh.Bvh": Bvh, "pybvh.bvhplot": bvhplot, "pybvh.io": io}
    names = [f"{owner}.{name}" for owner, thing in owners.items() for name in dir(thing)]

    for pattern in measure["SKIP"]:
        assert any(fnmatchcase(name, pattern) for name in names), pattern


def test_every_backend_of_render_is_a_run(measure):
    runs = measure["probes"](lambda once, f: once)

    backends = ("matplotlib", "opencv", "vedo")
    assert {f"pybvh.bvhplot.render, {b}" for b in backends} <= runs.keys()


def test_a_version_without_render_still_gives_the_other_runs(measure, monkeypatch):
    monkeypatch.delattr(bvhplot, "render")

    runs = measure["probes"](lambda once, f: once)

    with pytest.raises(AttributeError):
        runs["pybvh.bvhplot.render, matplotlib"](None)


def movement(pos, **more):
    return {"names": ["Hips", "Head"], "parent": [-1, 0], "end": [False, True], "pos": pos, **more}


def pose_runs(**after):
    before = movement([[[0, 0, 0], [0, 0, 9]]] * 20)
    run = {"before": before, "right": before, "pairs": []}
    return {name: {"side": 0, "bad": {**run, "after": clip}} for name, clip in after.items()}


def test_the_decision_shows_the_pose_that_each_option_gives(figures):
    today = movement([[[0, 0, 0], [0, 0, 9]]] * 20)
    frames = [[[0, 0, 0], [0, 0, 9]]] * 20
    frames[3] = [[4, 0, 0], [-4, 0, 7]]
    # The same skeleton with a joint renamed is still drawn.
    runs = pose_runs(today=today, plan=movement(frames, names=["Hips", "Skull"]))

    drawn = figures({"still": 3, "examples": [{"id": "bad"}]}, runs)["bad"]

    assert drawn["still"] == 3
    assert drawn["poses"] == {"today": [[0, 0], [0, 9]], "plan": [[4, 0], [-4, 7]]}


FRAMES = [[[0, 0, 0], [0, 0, 9]]] * 20


@pytest.mark.parametrize("after", [None, movement(FRAMES[:5])], ids=["no result", "too few frames"])
def test_an_option_that_gives_no_such_frame_has_no_pose(figures, after):
    runs = pose_runs(today=movement(FRAMES), plan=after)

    assert figures({"examples": [{"id": "bad"}]}, runs)["bad"]["poses"]["plan"] is None


def test_a_result_with_another_tree_brings_its_own_skeleton(figures):
    longer = {"names": ["World", "Hips", "Head"], "parent": [-1, 0, 1], "end": [False, False, True]}
    other = {**longer, "pos": [[[50, 0, 0], [2, 0, 0], [4, 0, 9]]] * 20}
    runs = pose_runs(today=movement(FRAMES), plan=other)
    runs["today"]["bad"]["right"] = other

    drawn = figures({"examples": [{"id": "bad"}]}, runs)["bad"]

    assert drawn["skeletons"] == {"right": longer, "plan": longer}
    assert drawn["poses"]["plan"] == drawn["right"][0] == [[47, 0], [-1, 0], [1, 9]]


def test_a_short_clip_is_still_at_its_last_frame(figures):
    runs = pose_runs(today=movement(FRAMES[:5]))
    runs["today"]["bad"]["before"] = movement(FRAMES[:5])

    drawn = figures({"examples": [{"id": "bad"}]}, runs)["bad"]

    assert drawn["still"] == 4
    assert drawn["poses"]["today"] == [[0, 0], [0, 9]]


def test_a_path_on_the_floor_is_seen_along_the_two_axes_of_the_view(figures):
    run = {
        "before": movement([[[0, 0, 0], [0, 0, 9]]]),
        "floor": [[[0, 0, 0], [5, 0, 0]]],
        "map": None,
        "right_map": None,
        "right_trail": [[[1, 2, 3]]],
    }
    view = [[1, 0, 0], [0, 0, 1]]
    runs = {
        "today": {"side": 0, "view": view, "bad": {**run, "trail": [[7, 8, 9]]}},
        "plan": {"side": 0, "view": view, "bad": {**run, "trail": None}},
    }

    trails = figures({"examples": [{"id": "bad"}]}, runs)["bad"]["trails"]

    assert trails == {"right": [[[1, 3]]], "today": [[[7, 9]]], "plan": None}
