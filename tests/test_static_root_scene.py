"""The operations that move the root act on the trees below a static root (#206).

A static root (``CHANNELS 0``) acts as a root that does not move: each
operation gives each child of the static root what it gives a root that
moves, and the static root stays at its offset with no rotation. The seam is
the public operations, as ``Bvh`` methods and ``transforms`` functions, on
clips read from files. The tests read what a caller sees:
``node_positions()``, the motion arrays, and the file written. The oracle of
a moving operation is ``extract_subtree`` of each tree's top joint, a clip
whose root moves, on which the same call gives what the tree must get.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from six_channel_fixtures import blender_style_text

from pybvh import Bvh, harmonize, nodes_from_table, read_bvh_file, transforms

CORPUS = Path(__file__).resolve().parent.parent / "bvh_data" / "synthetic"

# The children of the static root __0 in ik_targets_static_root, each with the
# positions in the clip's ``nodes`` of the nodes of its tree: the two foot
# targets with their end sites, then the hips and the figure below them.
TOP_JOINTS = {
    "LeftFootIK": range(1, 3),
    "RightFootIK": range(3, 5),
    "Hips": range(5, 32),
}


def _in_place(operation, *args, seeded=False):
    """A call of the ``transforms`` function *operation* with
    ``inplace=True``, which gives back the clip it changed; with *seeded*, a
    fresh generator of seed 7 on each call."""

    def move(clip):
        kwargs = {"rng": np.random.default_rng(7)} if seeded else {}
        assert operation(clip, *args, inplace=True, **kwargs) is None
        return clip

    return move


# Each operation that moves the scene, as one call on a clip. The random
# operation and the noise take a fresh generator of the same seed on each
# call, so the full clip and the cut tree draw the same values.
MOVES = {
    "translate_root": lambda b: b.translate_root([12.5, -3.0, 40.0]),
    "random_translate_root": lambda b: b.random_translate_root(rng=np.random.default_rng(7)),
    "add_position_noise": lambda b: b.add_position_noise(2.0, rng=np.random.default_rng(7)),
    "transforms.translate_root, in place": _in_place(transforms.translate_root, [12.5, -3.0, 40.0]),
    "transforms.random_translate_root": lambda b: transforms.random_translate_root(
        b, rng=np.random.default_rng(7)
    ),
    "transforms.add_position_noise, in place": _in_place(
        transforms.add_position_noise, 2.0, seeded=True
    ),
    "rotate_vertical": lambda b: b.rotate_vertical(0.7),
    "rotate_vertical about a point": lambda b: b.rotate_vertical(0.7, pivot=[30.0, 50.0, -20.0]),
    "random_rotate_vertical": lambda b: b.random_rotate_vertical(rng=np.random.default_rng(7)),
    "transforms.rotate_vertical, in place": _in_place(transforms.rotate_vertical, 0.7),
    "transforms.random_rotate_vertical about a point": lambda b: transforms.random_rotate_vertical(
        b, pivot=[30.0, 50.0, -20.0], rng=np.random.default_rng(7)
    ),
}


def _ik_targets():
    return read_bvh_file(CORPUS / "ik_targets_static_root.bvh")


def _away_from_the_origin():
    """``ik_targets_static_root`` with its static root at 5 2 -3, which
    moves the whole scene with it."""
    clip = _ik_targets()
    table = clip.to_node_table()
    table[0]["offset"] = [5.0, 2.0, -3.0]
    return clip.copy(nodes=table)


# Each clip with a static root, and its static root's offset as the file
# writes it.
CLIPS = {
    "ik_targets_static_root": (_ik_targets, "0.000000 0.000000 0.000000"),
    "static root at 5 2 -3": (_away_from_the_origin, "5.000000 2.000000 -3.000000"),
}


@pytest.fixture(params=CLIPS.values(), ids=list(CLIPS))
def static_clip(request):
    """A clip with a static root, and its offset as the file writes it."""
    read, offset_line = request.param
    return read(), offset_line


@pytest.mark.parametrize("move", list(MOVES.values()), ids=list(MOVES))
@pytest.mark.parametrize(("joint", "kept"), TOP_JOINTS.items(), ids=list(TOP_JOINTS))
def test_each_tree_moves_as_the_same_call_moves_it_cut_from_the_clip(
    static_clip, move, joint, kept
):
    # The cut sums forward kinematics from its own root, so its sums round
    # in another order, within float precision.
    source, _ = static_clip
    np.testing.assert_allclose(
        move(source.copy()).node_positions()[:, list(kept)],
        move(source.extract_subtree(joint)).node_positions(),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("move", list(MOVES.values()), ids=list(MOVES))
def test_the_static_root_stays_at_its_offset_with_no_rotation(static_clip, move):
    source, _ = static_clip
    moved = move(source.copy())
    assert moved.root.is_static()
    np.testing.assert_array_equal(moved.root.offset, source.root.offset)
    np.testing.assert_array_equal(moved.root_pos, source.root_pos)
    np.testing.assert_array_equal(moved.joint_angles[:, 0], np.zeros((source.frame_count, 3)))


@pytest.mark.parametrize("move", list(MOVES.values()), ids=list(MOVES))
def test_the_static_root_is_written_back_at_its_offset_with_no_channel(static_clip, move, tmp_path):
    source, offset_line = static_clip
    move(source.copy()).write(tmp_path / "moved.bvh")
    lines = [line.strip() for line in (tmp_path / "moved.bvh").read_text().splitlines()]
    assert lines[1:5] == ["ROOT __0", "{", f"OFFSET {offset_line}", "CHANNELS 0"]


def _turned_in_place(clip, pivot):
    assert transforms.rotate_vertical(clip, 0.7, pivot=pivot, inplace=True) is None
    return clip


# Each turn about a pivot, as one call on a clip given the pivot.
TURNS_ABOUT = {
    "rotate_vertical": lambda b, pivot: b.rotate_vertical(0.7, pivot=pivot),
    "random_rotate_vertical": lambda b, pivot: b.random_rotate_vertical(
        pivot=pivot, rng=np.random.default_rng(7)
    ),
    "transforms.rotate_vertical, in place": _turned_in_place,
}


@pytest.mark.parametrize("turn", list(TURNS_ABOUT.values()), ids=list(TURNS_ABOUT))
@pytest.mark.parametrize(("joint", "kept"), TOP_JOINTS.items(), ids=list(TOP_JOINTS))
def test_the_anchor_pivot_turns_each_tree_about_the_clip_s_body_anchor(
    static_clip, turn, joint, kept
):
    # A cut foot target is its own body anchor, so the cut turns about the
    # full clip's anchor given as a point: the hips at the first frame, on
    # the ground. From frame 2 the hips stand 12 from the origin of the
    # static root, so the origin is not that point.
    source = static_clip[0][2:]
    assert source.body_anchor.name == "Hips"
    assert source.world_up == "+y"
    hips = source.node_positions(frame=0)[source.node_index["Hips"]]
    assert np.hypot(hips[0], hips[2]) > 10
    np.testing.assert_allclose(
        turn(source.copy(), "anchor").node_positions()[:, list(kept)],
        turn(source.extract_subtree(joint), [hips[0], 0.0, hips[2]]).node_positions(),
        rtol=0,
        atol=1e-12,
    )


def test_no_noise_draws_nothing_and_moves_nothing():
    source = _ik_targets()
    rng = np.random.default_rng(7)
    assert source.add_position_noise(0.0, rng=rng) == source
    assert rng.random() == np.random.default_rng(7).random()


class TestAChildThatCannotMove:
    """In ``blender_style_text``, the prop below the static root declares
    rotation channels only: it cannot move with the hips."""

    @pytest.fixture
    def clip(self, tmp_path):
        path = tmp_path / "blender_style.bvh"
        path.write_text(blender_style_text(3))
        return read_bvh_file(path)

    @pytest.mark.parametrize("move", list(MOVES.values()), ids=list(MOVES))
    def test_each_operation_names_it_and_leaves_the_clip_unchanged(self, clip, move):
        before = clip.copy()
        with pytest.raises(ValueError, match="'Prop' declares no position channels"):
            move(clip)
        assert clip == before

    @pytest.mark.parametrize(
        "operation",
        [
            *MOVES.values(),
            lambda b: b.reorient_rest_up("+z"),
            lambda b: b.reorient_rest_forward("+x"),
        ],
        ids=[*MOVES, "reorient_rest_up", "reorient_rest_forward"],
    )
    def test_an_end_site_below_the_static_root_is_named_too(self, operation):
        # An end site has no position channels either: ik_targets_static_root
        # with one more child of __0, the end site Marker.
        source = _ik_targets()
        table = source.to_node_table()
        table.append({"name": "Marker", "parent": 0, "offset": [1.0, 0.0, 0.0]})
        clip = source.copy(nodes=table)
        before = clip.copy()
        with pytest.raises(ValueError, match="'Marker' declares no position channels"):
            operation(clip)
        assert clip == before

    def test_reorient_rest_forward_names_it_before_refusing_a_default_rest_forward(self, clip):
        # This clip's rest forward is the default, which reorient_rest_forward
        # also refuses (#234): the older error comes first.
        assert clip.orientation_report.rest_forward_source == "default"
        before = clip.copy()
        with pytest.raises(ValueError, match="'Prop' declares no position channels"):
            clip.reorient_rest_forward("+x")
        assert clip == before

    def test_the_message(self, clip):
        with pytest.raises(ValueError) as raised:
            clip.translate_root([1.0, 0.0, 0.0])
        assert str(raised.value) == (
            "translate_root acts on each child of the static root '__0' (CHANNELS 0) as on "
            "a root that moves, but 'Prop' declares no position channels, so it cannot move "
            "with the others."
        )


# Each rest reorientation, as one call on a clip, with the rest axes it
# gives. The rest pose of ik_targets_static_root has rest up +y and rest
# forward +z.
REORIENTATIONS = {
    "reorient_rest_up('+z')": (lambda b: b.reorient_rest_up("+z"), {"rest_up": "+z"}),
    "reorient_rest_up('-x')": (lambda b: b.reorient_rest_up("-x"), {"rest_up": "-x"}),
    "reorient_rest_forward('+x')": (
        lambda b: b.reorient_rest_forward("+x"),
        {"rest_up": "+y", "rest_forward": "+x"},
    ),
    "reorient_rest_forward('-z')": (
        lambda b: b.reorient_rest_forward("-z"),
        {"rest_up": "+y", "rest_forward": "-z"},
    ),
    "transforms.reorient_rest_up, in place": (
        _in_place(transforms.reorient_rest_up, "+z"),
        {"rest_up": "+z"},
    ),
    "transforms.reorient_rest_forward, in place": (
        _in_place(transforms.reorient_rest_forward, "+x"),
        {"rest_forward": "+x"},
    ),
    "harmonize(target_rest_up=..., target_rest_forward=...)": (
        lambda b: harmonize([b], target_rest_up="+z", target_rest_forward="+x", verbose=False)[0],
        {"rest_up": "+z", "rest_forward": "+x"},
    ),
}


def _offsets(clip):
    """The offset of every node of *clip* but its static root, shape ``(N - 1, 3)``."""
    return np.array([row["offset"] for row in clip.to_node_table()[1:]], dtype=float)


def _rest_turn(source, turned):
    """The rotation that takes *source*'s offsets, the static root's left
    out, to *turned*'s, fitted over all of them; with a residual, some
    offset did not take the turn of the others."""
    old, new = _offsets(source), _offsets(turned)
    transposed, *_ = np.linalg.lstsq(old, new, rcond=None)
    np.testing.assert_allclose(old @ transposed, new, rtol=0, atol=1e-9)
    return transposed.T


def _child_translations(clip):
    """The translations of the children of *clip*'s static root, shape
    ``(F, K, 3)``."""
    columns = [clip.fk_topology.translation_idx[clip.nodes.index(c)] for c in clip.root.children]
    return clip.joint_translations[:, columns]


class TestTheRestReorientations:
    """``reorient_rest_up`` and ``reorient_rest_forward``, and ``harmonize``
    through them, turn the rest pose of a static-root clip and keep its
    motion where it is. ``extract_subtree`` is no oracle here: the rest pose
    of a cut IK target gives no up of its own."""

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_every_world_position_stays(self, static_clip, reorient, axes):
        source, _ = static_clip
        np.testing.assert_allclose(
            reorient(source.copy()).node_positions(), source.node_positions(), rtol=0, atol=1e-9
        )

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_the_rest_pose_takes_the_target_axes(self, static_clip, reorient, axes):
        source, _ = static_clip
        turned = reorient(source.copy())
        assert {name: getattr(turned, name) for name in axes} == axes

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_the_childrens_offsets_turn_with_the_rest_pose(self, static_clip, reorient, axes):
        # Their translations stand in for the offsets in every frame, so no
        # world position shows whether the offsets turned: the offsets show it.
        source, _ = static_clip
        turn = _rest_turn(source, reorient(source.copy()))
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), rtol=0, atol=1e-9)
        assert not np.allclose(turn, np.eye(3))

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_the_childrens_translations_stay(self, static_clip, reorient, axes):
        source, _ = static_clip
        np.testing.assert_array_equal(
            _child_translations(reorient(source.copy())), _child_translations(source)
        )

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_the_static_root_stays_at_its_offset_with_no_rotation(
        self, static_clip, reorient, axes
    ):
        source, _ = static_clip
        turned = reorient(source.copy())
        assert turned.root.is_static()
        np.testing.assert_array_equal(turned.root.offset, source.root.offset)
        np.testing.assert_array_equal(turned.root_pos, source.root_pos)
        np.testing.assert_array_equal(turned.joint_angles[:, 0], np.zeros((source.frame_count, 3)))

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_the_static_root_is_written_back_at_its_offset_with_no_channel(
        self, static_clip, reorient, axes, tmp_path
    ):
        source, offset_line = static_clip
        reorient(source.copy()).write(tmp_path / "turned.bvh")
        lines = [line.strip() for line in (tmp_path / "turned.bvh").read_text().splitlines()]
        assert lines[1:5] == ["ROOT __0", "{", f"OFFSET {offset_line}", "CHANNELS 0"]

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_the_file_written_reads_back_to_the_same_world_positions(
        self, static_clip, reorient, axes, tmp_path
    ):
        # The file holds 6 decimals. World up is given: the turned rest pose
        # disagrees with the motion, which the guess would warn of.
        source, _ = static_clip
        reorient(source.copy()).write(tmp_path / "turned.bvh")
        np.testing.assert_allclose(
            read_bvh_file(tmp_path / "turned.bvh", world_up=source.world_up).node_positions(),
            source.node_positions(),
            rtol=0,
            atol=1e-4,
        )

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_a_child_that_cannot_move_is_named_and_the_clip_left_unchanged(
        self, reorient, axes, tmp_path
    ):
        # In blender_style_text, the prop below the static root declares
        # rotation channels only.
        path = tmp_path / "blender_style.bvh"
        path.write_text(blender_style_text(3))
        clip = read_bvh_file(path)
        before = clip.copy()
        with pytest.raises(ValueError, match="'Prop' declares no position channels"):
            reorient(clip)
        assert clip == before


def _translating_below_the_children():
    """``ik_targets_static_root`` whose ``LeftUpLeg``, below the hips,
    translates too, as Blender writes a bone not connected to its parent:
    its translation is its offset, moved a little in each frame."""
    source = _ik_targets()
    table = source.to_node_table()
    leg = source.node_index["LeftUpLeg"]
    table[leg]["pos_channels"] = ["X", "Y", "Z"]
    frames = np.arange(source.frame_count)[:, None]
    leg_translation = source.nodes[leg].offset + 0.5 * np.sin(0.3 * frames + [0.0, 1.0, 2.0])
    return Bvh(
        nodes=nodes_from_table(table),
        root_pos=source.root_pos,
        joint_angles=source.joint_angles,
        joint_translations=np.concatenate(
            [source.joint_translations, leg_translation[:, None, :]], axis=1
        ),
        frame_time=source.frame_time,
        world_up="+y",
    )


class TestATranslatingJointBelowTheChildren:
    """A joint below a child of the static root that translates keeps its
    translation when the scene moves, and turns it with the rest pose."""

    def _leg_translation(self, clip):
        return clip.joint_translations[
            :, clip.fk_topology.translation_idx[clip.node_index["LeftUpLeg"]]
        ]

    @pytest.mark.parametrize("move", list(MOVES.values()), ids=list(MOVES))
    def test_each_tree_moves_as_the_same_call_moves_it_cut_from_the_clip(self, move):
        source = _translating_below_the_children()
        kept = list(TOP_JOINTS["Hips"])
        moved = move(source.copy())
        np.testing.assert_allclose(
            moved.node_positions()[:, kept],
            move(source.extract_subtree("Hips")).node_positions(),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_array_equal(self._leg_translation(moved), self._leg_translation(source))

    @pytest.mark.parametrize(
        ("reorient", "axes"), list(REORIENTATIONS.values()), ids=list(REORIENTATIONS)
    )
    def test_a_rest_reorientation_turns_its_translation_with_the_offsets(self, reorient, axes):
        source = _translating_below_the_children()
        turned = reorient(source.copy())
        np.testing.assert_allclose(
            turned.node_positions(), source.node_positions(), rtol=0, atol=1e-9
        )
        turn = _rest_turn(source, turned)
        np.testing.assert_allclose(
            self._leg_translation(turned),
            self._leg_translation(source) @ turn.T,
            rtol=0,
            atol=1e-9,
        )
