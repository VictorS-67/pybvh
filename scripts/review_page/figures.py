"""The figures of a review page of pybvh, from what each version of the code gave.

``figure.html`` draws what ``figures()`` returns. ``runs`` holds, for each option, ``side`` (the axis
that goes across the page) and each example's results: ``before``, ``after`` and ``right`` as clips
(``names``, ``parent``, ``end``, ``pos``), and ``pairs``. Where the result is a path on the floor,
``view`` holds the two axes of the picture, and an example has ``trail``, ``right_trail``, ``map``,
``right_map`` and ``floor`` in place of ``after`` and ``right``.
"""

from __future__ import annotations

import sys

STILL = 14  # the frame of a picture that does not move, where the words of the page name none


def same_tree(shape: dict, before: dict) -> bool:
    return all(shape[key] == before[key] for key in ("parent", "end"))


def seen_from_the_front(shape: dict | None, side: int, before: dict) -> list | None:
    """Each frame's points as [across, up], the picture centred on its own movement.

    ``side`` is the axis that goes across the page. A top node named World, above the bodies, does
    not count for the centre. A shape with the tree of ``before`` is drawn with its names.
    """
    if shape is None:
        return None
    first = 1 if (before if same_tree(shape, before) else shape)["names"][0] == "World" else 0
    across = [p[side] for frame in shape["pos"] for p in frame[first:]]
    middle = (min(across) + max(across)) / 2
    return [[[round(p[side] - middle, 1), round(p[2], 1)] for p in frame] for frame in shape["pos"]]


def skeleton(shape: dict) -> dict:
    return {key: shape[key] for key in ("names", "parent", "end")}


def pose_figure(ex: str, runs: dict, side: int, still: int) -> dict:
    """The figure of an example whose result is another pose or movement.

    ``poses`` holds what each option gives at the frame ``still``, for the decision, or None where it
    gives no such frame. ``skeletons`` holds the skeleton of ``right`` and of each option whose tree
    is not that of ``before``.
    """
    run = runs["today"][ex]
    before = run["before"]
    results = {"right": run["right"], **{name: r[ex]["after"] for name, r in runs.items()}}

    def pose(after: dict | None) -> list | None:
        if after is None or still >= len(after["pos"]):
            return None
        return seen_from_the_front(after, side, before)[still]

    return {
        **skeleton(before),
        "skeletons": {
            name: skeleton(shape)
            for name, shape in results.items()
            if shape and not same_tree(shape, before)
        },
        "before": seen_from_the_front(before, side, before),
        "right": seen_from_the_front(run["right"], side, before),
        "today": seen_from_the_front(run["after"], side, before),
        "poses": {name: pose(shape) for name, shape in results.items() if name != "right"},
        "pairs": run["pairs"],
    }


def path_figure(ex: str, runs: dict, view: list) -> dict:
    """The figure of an example whose result is a path on the floor, one path for each option.

    ``view`` holds the two axes of the picture: what goes across the page, and what goes up.
    """

    def seen(points: list) -> list:
        return [
            [round(sum(a * b for a, b in zip(p, axis, strict=True)), 1) for axis in view]
            for p in points
        ]

    run = runs["today"][ex]
    before = run["before"]
    paths = {name: r[ex]["trail"] for name, r in runs.items()}
    return {
        **skeleton(before),
        "before": [seen(frame) for frame in before["pos"]],
        "floor": [seen(line) for line in run["floor"]],
        "map": {"right": run["right_map"], "today": run["map"]},
        "trails": {
            "right": [seen(line) for line in run["right_trail"]],
            **{name: None if path is None else [seen(path)] for name, path in paths.items()},
        },
    }


def figures(words: dict, runs: dict) -> dict:
    """What ``figure.html`` draws of each example. ``words`` is ``review.json``."""
    if "right" in runs:
        sys.exit(
            'An option has the id "right", the name of the correct result: give it another id.'
        )
    side, view = runs["today"]["side"], runs["today"].get("view")
    still = words.get("still", STILL)
    drawn = {}
    for ex in (e["id"] for e in words["examples"]):
        # A short clip shows its last frame.
        frame = min(still, len(runs["today"][ex]["before"]["pos"]) - 1)
        figure = path_figure(ex, runs, view) if view else pose_figure(ex, runs, side, frame)
        drawn[ex] = {**figure, "still": frame}
    return drawn
