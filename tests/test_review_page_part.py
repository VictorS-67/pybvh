"""pybvh's part of the skill review-page: it opens a clip, tells two results apart, and makes the
data of a page's pictures from the runs of a review."""

from __future__ import annotations

import runpy
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from pybvh import Bvh, bvhplot, io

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


def test_two_clips_give_the_same_words_only_when_they_are_the_same(measure):
    def plain(x):
        return measure["plain"](x, lambda y: getattr(y, "tolist", lambda: y)())

    clip = measure["open_example"]({"file": "bvh_test1"}, REPO / "bvh_data")
    moved = clip.copy()
    moved.root_pos = clip.root_pos + 1

    assert plain(measure["fresh"](clip)) == plain(clip)
    assert plain(moved) != plain(clip)
    assert plain(clip.nodes[1]) != plain(clip.nodes[2])
    assert plain("a word") is NotImplemented


def test_each_function_that_the_probe_skips_exists(measure):
    owners = {"pybvh.Bvh": Bvh, "pybvh.bvhplot": bvhplot, "pybvh.io": io}
    names = [f"{owner}.{name}" for owner, thing in owners.items() for name in dir(thing)]

    for pattern in measure["SKIP"]:
        assert any(fnmatchcase(name, pattern) for name in names), pattern


def test_every_backend_of_render_is_a_run(measure):
    runs = measure["probes"](lambda once, f: once)

    assert {"pybvh.bvhplot.render, matplotlib", "pybvh.bvhplot.render, opencv"} <= runs.keys()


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


@pytest.mark.parametrize(
    "after",
    [
        None,
        movement([[[0, 0, 0], [0, 0, 9]]] * 20, parent=[-1, -1]),
        movement([[[0, 0, 0], [0, 0, 9]]] * 20, end=[False, False]),
        movement([[[0, 0, 0], [0, 0, 9]]] * 5),
    ],
    ids=["no result", "other tree", "other end sites", "too few frames"],
)
def test_an_option_that_the_skeleton_cannot_draw_has_no_pose(figures, after):
    runs = pose_runs(today=movement([[[0, 0, 0], [0, 0, 9]]] * 20), plan=after)

    assert figures({"examples": [{"id": "bad"}]}, runs)["bad"]["poses"]["plan"] is None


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
