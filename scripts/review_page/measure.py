"""What the probe of the skill review-page needs to know about pybvh.

The probe finds and runs every public function that takes a clip. This file says how to open a clip,
what to give to an argument that has no default, and how two clips are compared.
"""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

from pybvh import Bvh, bvhplot, read_bvh_file
from pybvh.bvhnode import BvhNode

LIBRARIES = ["pybvh", "pybvh_ml", "pybvh_qualities"]  # the last two run where they are installed
TAKES = "a clip"
CLASSES = [Bvh]
FIRST = ["bvh", "clip", "skeleton", "other", "new_skeleton", "reference"]
FIRST_LIST = ["bvh_list", "clips"]
GIVEN = {
    "node": "Head", "joint": "Head", "node_a": "Hips", "node_b": "Head", "vertex": "Head",
    "a": "Hips", "b": "LeftFoot", "c": "LeftFoot",
    "nodes": ["LeftFoot", "RightFoot"], "joints": ["Hips", "Head"], "pairs": [("Head", "Hips")],
    "order": "XYZ", "new_up": "+y", "new_forward": "+y", "space": "joint", "representation": "6d",
    "angle": 0.5, "factor": 1.25, "scale": 2.0, "target_fps": 15, "sigma": 0.01, "drop_rate": 0.2,
    "offset": [1.0, 2.0, 3.0], "epsilon": 0.1,
}  # fmt: skip
SETTINGS = {"centered": ("world", "first_ground", "anchor", "anchor_ground")}
SKIP = {
    "pybvh.Bvh.play": "it draws a window",
    "pybvh.Bvh.render": "it writes a file; pybvh.bvhplot.render runs",
    "pybvh.Bvh.write": "it writes a file",
    "pybvh.Bvh.from_*": "it reads no clip",
    "pybvh.bvhplot.play": "it draws a window",
    "pybvh.io.write_bvh_file": "it writes a file",
    "pybvh.bvhplot.render": "it runs once for each backend",
}


def joint_roles() -> object:
    """The joint roles that pybvh-qualities asks for, where it is installed."""
    try:
        from pybvh_qualities.common import MIXAMO_ROLES
    except ImportError:
        return None
    return MIXAMO_ROLES


ALWAYS = {"rng": lambda: np.random.default_rng(0), "seed": lambda: 0, "roles": joint_roles}


def open_example(example: dict, folder: Path) -> Bvh:
    """The clip of a row of ``examples.json``.

    ``file`` is its name without ``.bvh``. ``world_up`` is given to the reader, and ``anchor`` is the
    body anchor: a joint name, or a node's number.
    """
    up = {"world_up": example["world_up"]} if "world_up" in example else {}
    clip = read_bvh_file(folder / f"{example['file']}.bvh", **up)
    if "anchor" in example:
        anchor = example["anchor"]
        clip.body_anchor = clip.nodes[anchor] if isinstance(anchor, int) else anchor
    return clip


def fresh(clip: Bvh) -> Bvh:
    return clip.copy()


def called(node: BvhNode) -> list:
    """A node's name. The reader makes the name of an end site, so its joint tells it."""
    end = node.is_end_site()
    return [end, node.parent.name if end else node.name]


def alike(node: BvhNode) -> int:
    """How many nodes before this one in its tree have its offset: it tells two of one name apart.

    A node above it counts only with its name too, so that a clip with one more top node agrees, and
    no other name counts, so that a clip that names its joints apart does.
    """
    above, top = [], node
    while top.parent is not None:
        top = top.parent
        above.append(top)
    count, left = 0, [top]
    while (other := left.pop()) is not node:
        if np.array_equal(other.offset, node.offset):
            count += other.name == node.name or not any(other is n for n in above)
        left.extend(reversed(getattr(other, "children", ())))  # an end site has none
    return count


def plain(x: object, again) -> object:
    """A clip or a node as names and numbers; the probe knows the other kinds of result."""
    if isinstance(x, Bvh):
        try:
            up = x.world_up
        except ValueError:  # several figures, none of them named
            up = None
        # The anchor that somebody named. The one that pybvh finds is a result of its own: with it
        # here, a change to how it is found would show in every function that gives a clip.
        named = x.body_anchor if x.orientation_report.body_anchor_source == "set" else None
        number = {id(n): i for i, n in enumerate(x.nodes)}
        tree = [
            [
                called(n),
                number.get(id(n.parent)),
                np.asarray(n.offset),
                [list(getattr(n, kind, ())) for kind in ("pos_channels", "rot_channels")],
            ]
            for n in x.nodes
        ]
        motion = (x.root_pos, x.joint_angles, x.joint_translations, x.frame_time)
        return ["clip", *map(again, (tree, *motion, up, named))]
    if isinstance(x, BvhNode):
        return ["node", again(called(x)), again(np.asarray(x.offset)), alike(x)]
    return NotImplemented


def render_with(backend: str, every_setting):
    """The file that ``render()`` writes of a few frames of the whole clip."""

    def once(clip: Bvh, more: dict) -> str:
        with tempfile.TemporaryDirectory() as folder:
            to = Path(folder) / "a.gif"
            bvhplot.render(clip, to, backend=backend, resolution=(160, 120), fps=10, **more)
            return hashlib.sha256(to.read_bytes()).hexdigest()[:16]

    # render is looked up in the run: a version without it fails here alone.
    return lambda clip: every_setting(once, bvhplot.render)(clip[:: max(1, clip.frame_count // 6)])


def training(clip: Bvh) -> object:
    """The path of the training data: the pairs from the clip, then pybvh-ml's own mirror on the arrays."""
    import pybvh_ml
    import pybvh_ml.arrays

    info = pybvh_ml.get_skeleton_info(clip)
    arrays = pybvh_ml.arrays.MotionArrays(root_pos=clip.root_pos, node_pos=clip.node_positions())
    pairs = {"lr_joint_pairs": info["lr_pairs"], "lr_node_pairs": info["node_lr_pairs"]}
    return np.asarray(pybvh_ml.mirror(arrays, lateral_axis="+x", **pairs).node_pos)


def probes(every_setting) -> dict:
    """The runs that the probe cannot build itself."""
    backends = ("matplotlib", "opencv", "vedo")
    found = {f"pybvh.bvhplot.render, {b}": render_with(b, every_setting) for b in backends}
    if importlib.util.find_spec("pybvh_ml"):
        found["pybvh_ml: the clip's pairs, then its own mirror"] = training
    return found
