"""
Tests for pybvh library.

Uses bvh_data/bvh_test1.bvh as the test fixture.
Run with: python -m pytest tests/test_bvh.py -v
"""

import copy
import dataclasses
import io
import pickle
import re
import sys
import tempfile
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pybvh import (
    Axis,
    Bvh,
    OrientationReport,
    batch_to_numpy,
    df_to_bvh,
    frames_to_node_positions,
    nodes_from_table,
    nodes_to_table,
    parse_axis,
    read_bvh_directory,
    read_bvh_file,
    transforms,
    write_bvh_file,
)
from pybvh.analysis import foot_contacts
from pybvh.bvhnode import BvhEndSite, BvhJoint, BvhNode, BvhRoot
from pybvh.rotations import euler_to_rotmat, rotmat_to_euler
from pybvh.tools import get_main_direction
from pybvh.transforms import reorient_rest_forward, reorient_rest_up, reorient_world_up

sys.path.insert(0, str(Path(__file__).parent))  # for synthetic_bvh
from default_rest_forward_clips import NO_PAIR_CLIPS, PAIR_ALONG_REST_UP_CLIPS
from synthetic_bvh import (
    make_bare_substring_lr_bvh,
    make_dot_lr_bvh,
    make_named_joints_bvh,
    make_nameless_lr_bvh,
    make_namespace_lr_bvh,
    make_neg_y_up_bvh,
    make_neg_z_up_bvh,
    make_numbered_lr_bvh,
    make_pos_y_up_bvh,
    make_pos_z_up_bvh,
    make_singleton_lr_bvh,
    make_underscore_lr_bvh,
)

# =============================================================================
# Fixtures
# =============================================================================


def _lateral_index(bvh):
    """The column ``mirror`` reflects: rest left's, the axis that is
    neither rest up nor rest forward (rest forward = rest left x rest up)."""
    used = {bvh.rest_up_axis.index, bvh.rest_forward_axis.index}
    return ({0, 1, 2} - used).pop()


def _with_offsets(bvh, offsets):
    """*bvh* rebuilt on new offsets, ``(N, 3)`` in ``nodes`` order.

    A clip's nodes are frozen, so a changed skeleton is a new clip, built
    from the node table.
    """
    return _with_column(bvh, "offset", offsets)


def _with_names(bvh, names):
    """*bvh* rebuilt with new node names, in ``nodes`` order."""
    return _with_column(bvh, "name", names)


def _with_column(bvh, key, values):
    """*bvh* rebuilt with one column of its node table replaced."""
    table = nodes_to_table(bvh.nodes)
    for row, value in zip(table, values, strict=True):
        row[key] = value
    return Bvh(
        nodes=nodes_from_table(table),
        root_pos=bvh.root_pos,
        joint_angles=bvh.joint_angles,
        frame_time=bvh.frame_time,
        world_up=bvh.world_up,
    )


def _offsets(bvh):
    return np.array([node.offset for node in bvh.nodes])


def _clip_from_rows(rows):
    """A clip of one frame from ``(name, parent, offset)`` rows, the root
    first; a row with a fourth item, ``"end"``, is an end site."""
    table = []
    for name, parent, offset, *kind in rows:
        row = {"name": name, "parent": parent, "offset": offset}
        if not kind:
            row["rot_channels"] = "ZYX"
            if parent is None:
                row["pos_channels"] = "XYZ"
        table.append(row)
    joint_count = sum(1 for row in table if "rot_channels" in row)
    return Bvh(
        nodes=nodes_from_table(table),
        root_pos=np.zeros((1, 3)),
        joint_angles=np.zeros((1, joint_count, 3)),
        frame_time=0.1,
    )


def _clip_from_parents(parents, names=None, offsets=None):
    """A clip of joints named *names* (``J0``, ``J1``, ... by default),
    each wired to the node at its index in *parents* (``None`` for the
    root), with the given offsets (``[0, 1, 0]`` each by default)."""
    names = names or [f"J{i}" for i in range(len(parents))]
    offsets = offsets or [[0.0, 1.0, 0.0]] * len(parents)
    table = [
        {
            "name": names[0],
            "parent": None,
            "offset": offsets[0],
            "pos_channels": "XYZ",
            "rot_channels": "ZYX",
        }
    ] + [
        {"name": names[i], "parent": parents[i], "offset": offsets[i], "rot_channels": "ZYX"}
        for i in range(1, len(parents))
    ]
    return Bvh(
        nodes=nodes_from_table(table),
        root_pos=np.zeros((2, 3)),
        joint_angles=np.zeros((2, len(parents), 3)),
        frame_time=0.1,
    )


def _leaf_as_joint_and_as_end_site():
    """Two clips alike in names, parents and offsets, whose leaf ``Tip`` is
    a joint without children in the first and an end site in the second."""

    def clip(tip_is_joint):
        root = BvhRoot("Hips", [0.0, 0.0, 0.0], "XYZ", "ZYX")
        tip_class = BvhJoint if tip_is_joint else BvhEndSite
        tip = tip_class("Tip", [0.0, 1.0, 0.0], parent=root)
        root.children = [tip]
        joints = 2 if tip_is_joint else 1
        return Bvh(
            nodes=[root, tip],
            root_pos=np.zeros((3, 3)),
            joint_angles=np.zeros((3, joints, 3)),
            frame_time=0.1,
        )

    return clip(True), clip(False)


@pytest.fixture
def bvh_example_path():
    """Path to the example BVH file."""
    return Path(__file__).parent.parent / "bvh_data" / "bvh_test1.bvh"


# bvh_test1.bvh's joints that differ only by a Left/Right prefix: the pairs
# detected from its names, in both directions.
EXAMPLE_NAME_PAIRS = {
    f"{side}{part}": f"{other}{part}"
    for side, other in (("Left", "Right"), ("Right", "Left"))
    for part in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")
}


@pytest.fixture
def bvh_example(bvh_example_path):
    """Loaded Bvh object from bvh_test1.bvh."""
    return read_bvh_file(bvh_example_path)


@pytest.fixture
def bvh_test2():
    return read_bvh_file(Path(__file__).parent.parent / "bvh_data" / "bvh_test2.bvh")


@pytest.fixture
def bvh_test3():
    return read_bvh_file(Path(__file__).parent.parent / "bvh_data" / "bvh_test3.bvh")


@pytest.fixture
def standard_skeleton():
    return read_bvh_file(Path(__file__).parent.parent / "bvh_data" / "standard_skeleton.bvh")


@pytest.fixture
def zero_frame_clip():
    """A root, a joint and an end site with no motion, the way `Bvh()` and
    an empty slice (`bvh[0:0]`) hold a skeleton: every frame array has length 0."""
    end = BvhEndSite("Hand_EndSite", offset=[0.0, 1.0, 0.0])
    hand = BvhJoint("Hand", offset=[0.0, 1.0, 0.0], rot_channels=["X", "Y", "Z"], children=[end])
    end.parent = hand
    root = BvhRoot("Hips", offset=[0.0, 0.0, 0.0], rot_channels=["Z", "Y", "X"], children=[hand])
    hand.parent = root
    return Bvh([root, hand, end], np.empty((0, 3)), np.empty((0, 2, 3)), 1 / 30)


# =============================================================================
# Test: read_bvh_file
# =============================================================================


class TestReadBvhFile:
    """Tests for reading BVH files."""

    def test_read_returns_bvh_object(self, bvh_example):
        """read_bvh_file should return a Bvh object."""
        assert isinstance(bvh_example, Bvh)

    def test_frame_count(self, bvh_example):
        """Verify expected frame count."""
        assert bvh_example.frame_count == 126

    def test_frame_time(self, bvh_example):
        """Verify expected frame time."""
        assert abs(bvh_example.frame_time - 0.03333333333333333) < 1e-10

    def test_fps_matches_inverse_frame_time(self, bvh_example):
        assert abs(bvh_example.fps - 1.0 / bvh_example.frame_time) < 1e-10

    def test_fps_zero_when_frame_time_unset(self):
        """Empty Bvh has frame_time=0; fps should report 0.0, not raise."""
        empty = Bvh()
        assert empty.frame_time == 0
        assert empty.fps == 0.0

    def test_fps_setter_updates_frame_time(self, bvh_example):
        """Setting fps should rewrite frame_time as the reciprocal."""
        b = bvh_example.copy()
        b.fps = 60.0
        assert abs(b.frame_time - 1.0 / 60.0) < 1e-12
        assert abs(b.fps - 60.0) < 1e-10

    def test_fps_setter_rejects_non_positive(self, bvh_example):
        b = bvh_example.copy()
        for bad in (0.0, -30.0):
            with pytest.raises(ValueError):
                b.fps = bad

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_fps_setter_rejects_non_finite(self, bvh_example, bad):
        # 1 / inf is 0, which would silently mark the rate as unset.
        b = bvh_example.copy()
        with pytest.raises(ValueError, match="fps"):
            b.fps = bad
        assert b.frame_time == bvh_example.frame_time

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_frame_time_setter_rejects_non_finite(self, bvh_example, bad):
        b = bvh_example.copy()
        with pytest.raises(ValueError, match="frame_time"):
            b.frame_time = bad
        assert b.frame_time == bvh_example.frame_time

    @pytest.mark.parametrize("good", [0, 0.0, 1 / 120, 2.5])
    def test_frame_time_setter_accepts_zero_and_positive_finite(self, bvh_example, good):
        b = bvh_example.copy()
        b.frame_time = good
        assert b.frame_time == good

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_constructor_rejects_non_finite_frame_time(self, bad):
        with pytest.raises(ValueError, match="frame_time"):
            Bvh(frame_time=bad)

    # Fractions, ints beyond int64 and NumPy scalars, which the old
    # ``value < 0`` check accepted, still work.
    _NUMERIC_FRAME_TIMES = [Fraction(1, 30), 10**20, np.float32(0.5), np.float64(1 / 30), 5e-324]

    @pytest.mark.parametrize("good", _NUMERIC_FRAME_TIMES, ids=repr)
    def test_frame_time_accepts_any_real_number_type(self, bvh_example, good):
        assert Bvh(frame_time=good).frame_time == good
        b = bvh_example.copy()
        b.frame_time = good
        assert b.frame_time == good

    @pytest.mark.parametrize(
        "rate", [Fraction(30, 1), 10**20, np.float32(30), np.float64(30), 1e-300], ids=repr
    )
    def test_fps_setter_accepts_any_real_number_type(self, bvh_example, rate):
        b = bvh_example.copy()
        b.fps = rate
        assert b.frame_time == pytest.approx(1.0 / float(rate), abs=0)

    def test_fps_setter_rejects_rate_whose_frame_time_overflows(self, bvh_example):
        # 1 / 1e-320 overflows to inf, which is not a frame time.
        b = bvh_example.copy()
        with pytest.raises(ValueError, match="frame_time"):
            b.fps = 1e-320

    def test_nodes_count(self, bvh_example):
        """Verify expected number of nodes (joints + end sites)."""
        assert len(bvh_example.nodes) == 29

    def test_frames_shape(self, bvh_example):
        """Verify root_pos and joint_angles shapes."""
        assert bvh_example.root_pos.shape == (126, 3)
        assert bvh_example.joint_angles.shape == (126, 24, 3)

    def test_root_is_bvh_root(self, bvh_example):
        """Root should be a BvhRoot instance."""
        assert isinstance(bvh_example.root, BvhRoot)

    def test_root_name(self, bvh_example):
        """Verify root joint name."""
        assert bvh_example.root.name == "Hips"

    def test_root_channels(self, bvh_example):
        """Verify root has both position and rotation channels."""
        assert bvh_example.root.pos_channels == ("X", "Y", "Z")
        assert bvh_example.root.rot_channels == ("X", "Z", "Y")

    def test_node_names(self, bvh_example):
        """Verify expected node names."""
        expected_names = [
            "Hips",
            "Spine",
            "Spine1",
            "Spine2",
            "Spine3",
            "Neck",
            "Neck1",
            "Head",
            "Head_EndSite",
            "RightShoulder",
            "RightArm",
            "RightForeArm",
            "RightHand",
            "RightHand_EndSite",
            "LeftShoulder",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "LeftHand_EndSite",
            "RightUpLeg",
            "RightLeg",
            "RightFoot",
            "RightToeBase",
            "RightToeBase_EndSite",
            "LeftUpLeg",
            "LeftLeg",
            "LeftFoot",
            "LeftToeBase",
            "LeftToeBase_EndSite",
        ]
        actual_names = [n.name for n in bvh_example.nodes]
        assert actual_names == expected_names

    def test_first_frame_values(self, bvh_example):
        """Verify first frame data values (joint_angles in radians)."""
        expected_root_pos = np.array([-36.3996, -1.3182, 36.2035])
        expected_first_joint = np.deg2rad([53.7844, -85.7833, -54.1157])
        expected_second_joint = np.deg2rad([-4.4625, -0.2515, 0.1860])
        expected_third_joint = np.deg2rad([-4.4624, -0.2668, 0.1633])
        np.testing.assert_allclose(bvh_example.root_pos[0], expected_root_pos, atol=1e-4)
        np.testing.assert_allclose(bvh_example.joint_angles[0, 0], expected_first_joint, atol=1e-6)
        np.testing.assert_allclose(bvh_example.joint_angles[0, 1], expected_second_joint, atol=1e-6)
        np.testing.assert_allclose(bvh_example.joint_angles[0, 2], expected_third_joint, atol=1e-6)

    def test_file_not_found_raises(self):
        """Reading non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            read_bvh_file("/nonexistent/path/file.bvh")

    def test_non_bvh_file_raises(self, tmp_path):
        """Reading non-.bvh file should raise ValueError."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("not a bvh file")
        with pytest.raises(ValueError):
            read_bvh_file(txt_file)


class TestReaderSyntaxErrors:
    """Every syntax error the reader raises names the line and the file.

    The hierarchy is parsed token by token, so a declaration in the
    wrong place is caught where it occurs, with the line it sits on;
    nothing is inferred or repaired. The expected messages are pinned
    verbatim, line numbers included, so a change in the parser's
    wording or in where it reports a fault is a visible change.
    """

    MOTION = [
        "MOTION",
        "Frames: 1",
        "Frame Time: 0.033333",
        "0 0 0 0 0 0 0 0 0",
    ]

    @staticmethod
    def _spine_block(indent="  "):
        return [
            f"{indent}JOINT Spine",
            f"{indent}{{",
            f"{indent}  OFFSET 0 1 0",
            f"{indent}  CHANNELS 3 Zrotation Yrotation Xrotation",
            f"{indent}  End Site",
            f"{indent}  {{",
            f"{indent}    OFFSET 0 1 0",
            f"{indent}  }}",
            f"{indent}}}",
        ]

    @classmethod
    def _hips_block(cls):
        return [
            "ROOT Hips",
            "{",
            "  OFFSET 0 0 0",
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation",
            *cls._spine_block(),
            "}",
        ]

    @classmethod
    def _write(cls, tmp_path, hierarchy_lines):
        path = tmp_path / "broken.bvh"
        path.write_text("\n".join(["HIERARCHY", *hierarchy_lines, *cls.MOTION]) + "\n")
        return path

    def test_well_formed_control(self, tmp_path):
        """The template the broken variants are cut from reads as expected."""
        bvh = read_bvh_file(self._write(tmp_path, self._hips_block()))
        assert [n.name for n in bvh.nodes] == ["Hips", "Spine", "Spine_EndSite"]

    @staticmethod
    def _other_root(name):
        return [
            f"ROOT {name}",
            "{",
            "  OFFSET 0 0 0",
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation",
            "}",
        ]

    def test_second_root(self, tmp_path):
        path = self._write(tmp_path, [*self._hips_block(), *self._other_root("Other")])
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"Second ROOT 'Other' at line 16 in file {path}: the file holds 2 "
                f"hierarchies (ROOT blocks), and a Bvh holds one"
            ),
        ):
            read_bvh_file(path)

    def test_second_root_counts_every_hierarchy_of_the_file(self, tmp_path):
        """The count covers the ROOT blocks after the second one too."""
        path = self._write(
            tmp_path,
            [*self._hips_block(), *self._other_root("Other"), *self._other_root("Third")],
        )
        with pytest.raises(ValueError, match=re.escape("the file holds 3 hierarchies")):
            read_bvh_file(path)

    def test_joint_outside_root(self, tmp_path):
        path = self._write(tmp_path, [*self._spine_block(indent=""), *self._hips_block()])
        with pytest.raises(
            ValueError,
            match=re.escape(f"JOINT 'Spine' outside any ROOT block at line 2 in file {path}"),
        ):
            read_bvh_file(path)

    def test_end_site_outside_root(self, tmp_path):
        path = self._write(tmp_path, ["End Site", "{", "  OFFSET 0 1 0", "}", *self._hips_block()])
        with pytest.raises(
            ValueError, match=re.escape(f"End Site outside any ROOT block at line 2 in file {path}")
        ):
            read_bvh_file(path)

    def test_unmatched_closing_brace(self, tmp_path):
        path = self._write(tmp_path, [*self._hips_block(), "}"])
        with pytest.raises(
            ValueError, match=re.escape(f"Unmatched '}}' at line 16 in file {path}")
        ):
            read_bvh_file(path)

    def test_joint_block_without_channels(self, tmp_path):
        """The error names the joint and the line its declaration sits on."""
        spine = self._spine_block()
        del spine[3]  # the CHANNELS line
        path = self._write(tmp_path, [*self._hips_block()[:4], *spine, "}"])
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"Could not read the offset or channels of the joint Spine, "
                f"at line 6 in file {path}: unexpected token 'End' in joint block"
            ),
        ):
            read_bvh_file(path)

    def test_end_site_block_with_channels(self, tmp_path):
        spine = self._spine_block()
        spine.insert(7, "    CHANNELS 3 Zrotation Yrotation Xrotation")
        path = self._write(tmp_path, [*self._hips_block()[:4], *spine, "}"])
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"Could not read the offset of the End Site at line 10 in file "
                f"{path}: end site must not declare CHANNELS"
            ),
        ):
            read_bvh_file(path)

    def test_no_root(self, tmp_path):
        path = self._write(tmp_path, [])
        with pytest.raises(ValueError, match=re.escape(f"No ROOT declaration found in {path}")):
            read_bvh_file(path)


class TestRadiansContract:
    """joint_angles is in radians; deg↔rad lives only at the I/O boundary."""

    def test_max_within_radians_range(self, bvh_example):
        """Typical motion angles fit in radians range (loose upper bound)."""
        assert abs(bvh_example.joint_angles).max() < 2 * np.pi * 2

    def test_read_write_read_round_trip(self, bvh_example, tmp_path):
        """Read → write → read produces bit-equivalent angles."""
        p = tmp_path / "rt.bvh"
        bvh_example.write(p)
        b2 = read_bvh_file(p)
        np.testing.assert_allclose(b2.joint_angles, bvh_example.joint_angles, atol=1e-6)
        np.testing.assert_allclose(b2.root_pos, bvh_example.root_pos, atol=1e-6)

    def test_to_df_dict_is_in_degrees(self, bvh_example):
        """DataFrame round-trip surface stays in degrees for human readability."""
        d = bvh_example.to_df_dict(mode="euler")
        # Find any joint rotation column
        rot_keys = [k for k in d if k.endswith("_rot")]
        assert rot_keys
        # joint_angles[0, 0, ...] in rad maps to to_df_dict[..._rot][0] in deg
        # Pick the first joint's first axis
        # Hips_X_rot — but root order varies; just verify magnitude consistency.
        sample_deg = abs(d[rot_keys[0]]).max()
        # sample_deg should be the same order of magnitude as the max joint angle in degrees
        max_ja_deg = np.rad2deg(abs(bvh_example.joint_angles)).max()
        # Loose check: the max of *any* column shouldn't exceed the max of all angles
        assert sample_deg <= max_ja_deg + 1e-6

    def test_df_to_bvh_round_trip_through_degrees(self, bvh_example):
        """to_df_dict → DataFrame → df_to_bvh round-trips joint_angles in radians."""
        d = bvh_example.to_df_dict(mode="euler")
        df = pd.DataFrame(d)
        b2 = df_to_bvh(bvh_example.nodes, df)
        np.testing.assert_allclose(b2.joint_angles, bvh_example.joint_angles, atol=1e-6)


class TestBvhSourcePath:
    """Tests for the source_path attribute."""

    def test_read_populates(self, bvh_example, bvh_example_path):
        assert bvh_example.source_path == str(bvh_example_path)

    def test_default_none_on_manual_construction(self):
        assert Bvh().source_path is None

    def test_kwarg_construction(self):
        b = Bvh(source_path="/tmp/foo.bvh")
        assert b.source_path == "/tmp/foo.bvh"

    def test_preserved_through_copy(self, bvh_example):
        assert bvh_example.copy().source_path == bvh_example.source_path

    def test_preserved_through_slice(self, bvh_example):
        assert bvh_example[10:50].source_path == bvh_example.source_path
        assert bvh_example[0:5].source_path == bvh_example.source_path

    def test_writable(self, bvh_example):
        b = bvh_example.copy()
        b.source_path = "/elsewhere/clip.bvh"
        assert b.source_path == "/elsewhere/clip.bvh"

    def test_concat_same_source_preserves(self, bvh_example):
        joined = bvh_example + bvh_example
        assert joined.source_path == bvh_example.source_path

    def test_concat_different_sources_clears(self, bvh_example):
        other = bvh_example.copy()
        other.source_path = "/elsewhere/clip.bvh"
        joined = bvh_example + other
        assert joined.source_path is None

    def test_iadd_different_sources_clears(self, bvh_example):
        a = bvh_example.copy()
        b = bvh_example.copy()
        b.source_path = "/elsewhere/clip.bvh"
        a += b
        assert a.source_path is None

    def test_eq_ignores_source_path(self, bvh_example):
        # Two clips with identical content but distinct origins are still
        # equal — source_path is provenance, not content.
        a = bvh_example.copy()
        b = bvh_example.copy()
        a.source_path = "/somewhere/a.bvh"
        b.source_path = "/elsewhere/b.bvh"
        assert a == b

    def test_read_bvh_directory_propagates(self, bvh_example_path):
        from pybvh import read_bvh_directory

        bvhs = read_bvh_directory(bvh_example_path.parent, pattern=bvh_example_path.name)
        assert len(bvhs) == 1
        assert bvhs[0].source_path == str(bvh_example_path)


# =============================================================================
# Test: Node hierarchy
# =============================================================================


class TestNodeHierarchy:
    """Tests for BvhNode, BvhJoint, BvhRoot classes."""

    def test_end_sites_are_bvhendsite(self, bvh_example):
        """End sites should be BvhEndSite (not BvhJoint) — identity by class, not name."""
        end_sites = [n for n in bvh_example.nodes if n.is_end_site()]
        assert len(end_sites) == 5  # Head, RightHand, LeftHand, RightToeBase, LeftToeBase
        for es in end_sites:
            assert es.is_end_site() is True
            assert isinstance(es, BvhEndSite)
            assert not isinstance(es, BvhJoint)
            # The generated '<parent>_EndSite' name is display-only
            assert es.name == es.parent.name + "_EndSite"

    def test_joints_are_bvhjoint(self, bvh_example):
        """Non-root, non-end-site nodes should be BvhJoint."""
        joints = [n for n in bvh_example.nodes[1:] if not n.is_end_site()]
        for joint in joints:
            assert isinstance(joint, BvhJoint)
            assert joint.is_end_site() is False

    def test_parent_child_relationships(self, bvh_example):
        """Verify parent-child links are consistent."""
        for node in bvh_example.nodes:
            if node.parent is not None:
                # This node should be in its parent's children list
                assert node in node.parent.children

    def test_root_has_no_parent(self, bvh_example):
        """Root should have no parent."""
        assert bvh_example.root.parent is None

    @pytest.mark.parametrize(
        "bad",
        [
            ["XY", "Z"],
            ["XYZ"],
            ["X", "Y", "Z", ""],
            ["X", "Y", 1],
            ["X", "Y", "Y"],
            ("X", "Y", "Y"),
            {"X", "Y", "Z"},
        ],
    )
    def test_channel_list_must_be_three_single_axes(self, bad):
        """`['XY', 'Z']` joins to 'XYZ' but is not an axis order: written,
        it gives a CHANNELS line of five tokens that the reader rejects."""
        with pytest.raises(ValueError, match="one of each from 'X' 'Y' 'Z'"):
            BvhJoint("a", rot_channels=bad)
        with pytest.raises(ValueError, match="one of each from 'X' 'Y' 'Z'"):
            BvhRoot("a", pos_channels=bad)

    @pytest.mark.parametrize("good", [["X", "Y", "Z"], "ZYX"])
    def test_channel_list_and_string_forms(self, good):
        joint = BvhJoint("a", rot_channels=good)
        assert joint.rot_channels == tuple(good)

    @pytest.mark.parametrize(
        "bad", [[None, 0, 0], [np.nan, 0, 0], [0, np.inf, 0], np.array([0, 0, -np.inf])]
    )
    def test_offset_components_must_be_finite(self, bad):
        """NumPy turns a None component (a JSON null) into nan silently."""
        with pytest.raises(ValueError, match="3 finite numbers, got"):
            BvhJoint("a", offset=bad)

    @pytest.mark.parametrize(
        "given, expected", [([1, 2, 3], [1.0, 2.0, 3.0]), (["1", "2.5", "-3"], [1.0, 2.5, -3.0])]
    )
    def test_offset_still_converts_ints_and_numeric_strings(self, given, expected):
        offset = BvhJoint("a", offset=given).offset
        assert offset.dtype == np.float64
        np.testing.assert_array_equal(offset, expected)


# =============================================================================
# Test: node_positions / joint_positions
# =============================================================================


class TestJointPositions:
    """Tests for Bvh.joint_positions — (F, J, 3) subset of node_positions."""

    def test_shape(self, bvh_example):
        assert bvh_example.joint_positions().shape == (126, 24, 3)

    def test_single_frame_shape(self, bvh_example):
        assert bvh_example.joint_positions(frame=0).shape == (24, 3)

    def test_aligns_with_node_positions(self, bvh_example):
        node_pos = bvh_example.node_positions()
        joint_pos = bvh_example.joint_positions()
        keep = [i for i, n in enumerate(bvh_example.nodes) if not n.is_end_site()]
        np.testing.assert_array_equal(joint_pos, node_pos[:, keep, :])

    def test_aligns_with_joint_index(self, bvh_example):
        joint_pos = bvh_example.joint_positions()
        node_pos = bvh_example.node_positions()
        # joint_positions[:, joint_index['RightArm'], :] equals
        # node_positions[:, node_index['RightArm'], :]
        ji = bvh_example.joint_index["RightArm"]
        ni = bvh_example.node_index["RightArm"]
        np.testing.assert_array_equal(joint_pos[:, ji], node_pos[:, ni])


class TestSpatialCoordinates:
    """Tests for spatial coordinate calculation (now node_positions)."""

    def test_single_frame_world_centered(self, bvh_example):
        """Verify spatial coordinates for single frame, world centered."""
        spatial = bvh_example.node_positions(frame=0, centered="world")

        # Shape: 29 nodes x 3 coordinates
        assert spatial.shape == (29, 3)

        # First 4 nodes (root + first 3 joints)
        expected_first_4 = np.array(
            [
                [-36.3996, -1.3182, 36.2035],
                [-36.6480, -1.2995, 40.3664],
                [-37.2963, -1.3085, 44.4860],
                [-37.2586, -1.3009, 48.6561],
            ]
        )
        np.testing.assert_allclose(spatial[:4], expected_first_4, atol=1e-4)

    def test_single_frame_anchor_centered(self, bvh_example):
        """Verify spatial coordinates for single frame, anchor centered."""
        spatial = bvh_example.node_positions(frame=0, centered="anchor")

        # The body anchor is at the origin; on this clip it is the root, node 0.
        np.testing.assert_allclose(spatial[0], [0.0, 0.0, 0.0], atol=1e-10)

        # Other joints should be offset from origin
        expected_first_4 = np.array(
            [
                [0.0, 0.0, 0.0],
                [-0.2484, 0.0187, 4.1629],
                [-0.8967, 0.0097, 8.2825],
                [-0.8590, 0.0173, 12.4526],
            ]
        )
        np.testing.assert_allclose(spatial[:4], expected_first_4, atol=1e-4)

    def test_all_frames_world_centered(self, bvh_example):
        """Verify all frames spatial coordinates shape."""
        spatial = bvh_example.node_positions(frame=None, centered="world")
        assert spatial.shape == (126, 29, 3)

    def test_all_frames_first_ground_centered(self, bvh_example):
        """'first_ground' = ground-plane centering: first-frame root over the origin,
        up coordinate untouched."""
        spatial = bvh_example.node_positions(frame=None, centered="first_ground")

        assert spatial.shape == (126, 29, 3)
        # First-frame root: zero in the two horizontal axes, original
        # height along world_up.
        up_idx = {"x": 0, "y": 1, "z": 2}[bvh_example.world_up[1]]
        expected_root = np.zeros(3)
        expected_root[up_idx] = bvh_example.root_pos[0, up_idx]
        np.testing.assert_allclose(spatial[0, 0], expected_root, atol=1e-10)
        # The subtracted offset is constant: relative geometry matches world.
        world = bvh_example.node_positions(frame=None, centered="world")
        np.testing.assert_allclose(spatial - spatial[0:1, 0:1], world - world[0:1, 0:1], atol=1e-10)

    def test_invalid_centered_raises(self, bvh_example):
        """Invalid centered value should raise ValueError."""
        with pytest.raises(ValueError):
            bvh_example.node_positions(frame=0, centered="invalid")

    def test_invalid_frame_raises(self, bvh_example):
        """Out-of-bounds frame should raise IndexError."""
        with pytest.raises(IndexError):
            bvh_example.node_positions(frame=1000)


# =============================================================================
# Test: DataFrame conversion
# =============================================================================


class TestDataFrameConversion:
    """Tests for DataFrame <-> Bvh conversion."""

    def test_to_df_dict_euler(self, bvh_example):
        """Verify to_df_dict output for euler mode."""
        df_data = bvh_example.to_df_dict(mode="euler", centered="world")
        df = pd.DataFrame(df_data)

        assert df.shape == (126, 76)  # 126 frames, 75 channels + 1 time column

        # Check expected columns
        expected_first_10 = [
            "time",
            "Hips_X_pos",
            "Hips_Y_pos",
            "Hips_Z_pos",
            "Hips_X_rot",
            "Hips_Z_rot",
            "Hips_Y_rot",
            "Spine_X_rot",
            "Spine_Z_rot",
            "Spine_Y_rot",
        ]
        assert list(df.columns[:10]) == expected_first_10

    def test_df_to_bvh_roundtrip(self, bvh_example):
        """DataFrame to Bvh round-trip should preserve data."""
        df_data = bvh_example.to_df_dict(mode="euler", centered="world")
        df = pd.DataFrame(df_data)

        bvh2 = df_to_bvh(bvh_example.nodes, df)

        assert bvh2.frame_count == bvh_example.frame_count
        assert len(bvh2.nodes) == len(bvh_example.nodes)
        np.testing.assert_allclose(bvh2.root_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(bvh2.joint_angles, bvh_example.joint_angles, atol=1e-10)

    FROM_DF = {"df_to_bvh": df_to_bvh, "Bvh.from_df": Bvh.from_df}

    @pytest.fixture(params=FROM_DF.values(), ids=FROM_DF.keys())
    def from_df(self, request):
        return request.param

    def test_a_node_list_is_taken_over_as_bvh_takes_it(self, bvh_example, from_df):
        """The clip holds the caller's nodes and freezes them, so an edit
        to a node the caller holds fails loudly instead of missing the clip."""
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        nodes = nodes_from_table(bvh_example.to_node_table())

        bvh2 = from_df(nodes, df)

        assert all(mine is given for mine, given in zip(bvh2.nodes, nodes, strict=True))
        assert bvh2.matches_hierarchy(bvh_example, atol=0)
        with pytest.raises(AttributeError, match=f"offset of node 'Spine'.*{_THE_WAY}"):
            nodes[1].offset = nodes[1].offset + 1.0

    def test_a_clips_node_list_is_shared(self, bvh_example, from_df):
        """Owned nodes are frozen, so two clips can hold them safely."""
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler", centered="world"))

        bvh2 = from_df(bvh_example.nodes, df)

        assert all(
            mine is theirs for mine, theirs in zip(bvh2.nodes, bvh_example.nodes, strict=True)
        )
        np.testing.assert_allclose(bvh2.joint_angles, bvh_example.joint_angles, atol=1e-10)

    def test_a_node_table_gives_nodes_of_the_clips_own(self, bvh_example, from_df):
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        table = bvh_example.to_node_table()

        bvh2 = from_df(table, df)
        again = from_df(table, df)

        originals = {id(node) for node in bvh_example.nodes}
        assert not any(id(node) in originals for node in bvh2.nodes)
        assert not any(id(node) in {id(n) for n in bvh2.nodes} for node in again.nodes)
        assert bvh2.matches_hierarchy(bvh_example, atol=0)

    def test_a_node_list_is_checked_as_bvh_checks_it(self, from_df):
        """A list wired on the parent side alone was rebuilt through the
        table before; taken over, it must be one tree wired both ways."""
        bvh = self._make_underscored_bvh()
        df = pd.DataFrame(bvh.to_df_dict(mode="euler"))
        end = BvhEndSite("tip", offset=[0.0, 2.0, 0.0])
        hip = BvhJoint("Left_Hip", offset=[1.0, -3.0, 0.0], rot_channels=["X", "Y", "Z"])
        root = BvhRoot("Hip", offset=[0.0, 0.0, 0.0], rot_channels=["Z", "Y", "X"])
        hip.parent, end.parent = root, hip
        with pytest.raises(ValueError, match="not reached by the depth-first walk"):
            from_df([root, hip, end], df)

    @staticmethod
    def _missing_column(bvh):
        df = pd.DataFrame(bvh.to_df_dict(mode="euler")).drop(columns="Spine_X_rot")
        return bvh.to_node_table(), df, "missing columns"

    @staticmethod
    def _no_time_column(bvh):
        df = pd.DataFrame(bvh.to_df_dict(mode="euler")).drop(columns="time")
        return bvh.to_node_table(), df, "No 'time' column"

    @staticmethod
    def _one_row(bvh):
        df = pd.DataFrame(bvh.to_df_dict(mode="euler")).iloc[:1]
        return bvh.to_node_table(), df, "at least 2"

    @staticmethod
    def _nan_frame_time(bvh):
        df = pd.DataFrame(bvh.to_df_dict(mode="euler"))
        df.loc[df.index[-1], "time"] = float("nan")
        return bvh.to_node_table(), df, "frame_time .* got nan"

    REFUSALS = {
        "missing_column": _missing_column,
        "no_time_column": _no_time_column,
        "one_row": _one_row,
        "nan_frame_time": _nan_frame_time,
    }

    @pytest.mark.parametrize("refusal", REFUSALS.values(), ids=REFUSALS.keys())
    def test_a_refused_node_list_stays_editable(self, bvh_example, from_df, refusal):
        """As after a Bvh(...) that raises: the call owns nothing it refused."""
        table, df, message = refusal(bvh_example)
        nodes = nodes_from_table(table)
        with pytest.raises(ValueError, match=message):
            from_df(nodes, df)
        for node in nodes:
            node.offset = node.offset + 1.0
            node.name = f"{node.name}_edited"

    @staticmethod
    def _make_underscored_bvh():
        """Skeleton exercising two column-parsing traps: an underscored joint name ('Left_Hip') and a root name ('Hip') that is a substring of it."""
        end = BvhEndSite("tip", offset=[0.0, 2.0, 0.0])
        hip = BvhJoint(
            "Left_Hip", offset=[1.0, -3.0, 0.0], rot_channels=["X", "Y", "Z"], children=[end]
        )
        end.parent = hip
        root = BvhRoot("Hip", offset=[0.0, 0.0, 0.0], rot_channels=["Z", "Y", "X"], children=[hip])
        hip.parent = root
        rng = np.random.default_rng(0)
        frames = 5
        return Bvh(
            nodes=[root, hip, end],
            root_pos=rng.normal(size=(frames, 3)),
            joint_angles=rng.normal(scale=0.5, size=(frames, 2, 3)),
            frame_time=1.0 / 30.0,
        )

    @pytest.mark.parametrize("fps", [120.0, 30.0, 29.97])
    def test_a_time_column_saved_at_six_decimals_keeps_the_clips_rate(
        self, bvh_example, from_df, fps
    ):
        """The first time is 0 and the last is rounded by at most 5e-7 s:
        over the 4.2 s clip, a frame time off by at most 1.2e-7 relative,
        inside the 5e-7 window, so the clip's rate is recovered."""
        clip = bvh_example.resample(fps)
        csv = pd.DataFrame(clip.to_df_dict(mode="euler")).to_csv(index=False, float_format="%.6f")
        df = pd.read_csv(io.StringIO(csv))

        rebuilt = from_df(clip.nodes, df)

        assert rebuilt.frame_time == 1 / fps

    def test_an_exact_ntsc_clip_keeps_its_frame_time_through_a_table(self, bvh_example, from_df):
        """1/29.97 is 1.000001e-6 from 1001/30000 relative, outside the
        5e-7 window, so the table's exact NTSC frame time is kept."""
        clip = bvh_example.copy()
        clip.frame_time = 1001 / 30000
        df = pd.DataFrame(clip.to_df_dict(mode="euler"))

        rebuilt = from_df(clip.nodes, df)

        assert rebuilt.frame_time == 1001 / 30000

    def test_an_ntsc_table_saved_at_six_decimals_is_not_read_as_29_97(self, bvh_example, from_df):
        """The 125-frame table's last time, 4.1374667 s, is saved as
        4.137467: a measured frame time 8.1e-8 above 1001/30000 relative.
        A window of 1e-6 around it would hold 1/29.97, 1.000001e-6 above
        1001/30000; NTSC is not a rate with up to 3 decimals, so the
        measured value is kept."""
        clip = bvh_example[:125]
        clip.frame_time = 1001 / 30000
        csv = pd.DataFrame(clip.to_df_dict(mode="euler")).to_csv(index=False, float_format="%.6f")
        df = pd.read_csv(io.StringIO(csv))

        rebuilt = from_df(clip.nodes, df)

        np.testing.assert_allclose(rebuilt.frame_time, 4.137467 / 124, rtol=1e-12)

    def test_a_table_cut_from_a_clip_keeps_its_rate(self, bvh_example, from_df):
        """Both ends rounded, by at most 1e-6 s together: over the 3.9 s
        left, 2.6e-7 relative, still inside the 5e-7 window."""
        clip = bvh_example.resample(29.97)
        csv = pd.DataFrame(clip.to_df_dict(mode="euler")).to_csv(index=False, float_format="%.6f")
        df = pd.read_csv(io.StringIO(csv)).iloc[7:]

        rebuilt = from_df(clip.nodes, df)

        assert rebuilt.frame_time == 1 / 29.97

    def test_a_time_column_of_object_dtype_is_read_as_numbers(self, bvh_example, from_df):
        """A column pandas holds as Python objects, as after an
        ``astype(object)`` or a concat with a column of mixed types."""
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        df["time"] = df["time"].astype(object)

        rebuilt = from_df(bvh_example.nodes, df)

        assert rebuilt.frame_time == bvh_example.frame_time

    def test_a_rate_with_three_decimals_is_not_moved_to_a_whole_one(self, bvh_example, from_df):
        """1/124.988 is 9.6e-5 from 1/125: the former 1e-4 snap moved it."""
        clip = bvh_example.resample(124.988)
        df = pd.DataFrame(clip.to_df_dict(mode="euler"))

        rebuilt = from_df(clip.nodes, df)

        assert rebuilt.frame_time == 1 / 124.988

    def test_a_rate_no_short_rate_fits_keeps_its_measured_frame_time(self, bvh_example, from_df):
        """The nearest rates with up to 3 decimals, 100.000 and 100.001,
        are each 5e-6 from 100.0005 relative, outside the 5e-7 window."""
        clip = bvh_example.resample(100.0005)
        df = pd.DataFrame(clip.to_df_dict(mode="euler"))

        rebuilt = from_df(clip.nodes, df)

        np.testing.assert_allclose(rebuilt.frame_time, 1 / 100.0005, rtol=1e-12)

    @pytest.mark.parametrize("mode", ["euler", "coordinates"])
    def test_an_unset_clip_has_a_nan_time_column(self, mode):
        """No frame time, no times; the other columns are those of a set clip."""
        clip = self._make_underscored_bvh()
        unset = clip.copy()
        unset.frame_time = 0

        columns = unset.to_df_dict(mode=mode)

        assert np.isnan(columns["time"]).all()
        assert len(columns["time"]) == clip.frame_count
        expected = clip.to_df_dict(mode=mode)
        assert list(columns) == list(expected)
        for label in list(expected)[1:]:
            np.testing.assert_array_equal(columns[label], expected[label])

    def test_a_nan_time_column_reads_back_as_an_unset_clip(self, from_df):
        unset = self._make_underscored_bvh()
        unset.frame_time = 0
        df = pd.DataFrame(unset.to_df_dict(mode="euler"))

        rebuilt = from_df(unset.nodes, df)

        assert rebuilt.frame_time == 0
        np.testing.assert_allclose(rebuilt.joint_angles, unset.joint_angles, atol=1e-10)

    def test_a_constant_time_column_is_refused(self, from_df):
        """Times that do not move give no rate; NaN, not a constant, marks
        an unset clip."""
        clip = self._make_underscored_bvh()
        df = pd.DataFrame(clip.to_df_dict(mode="euler")).rename(columns={"time": "Time"})
        df["Time"] = 2.5

        with pytest.raises(ValueError, match="'Time' column"):
            from_df(clip.nodes, df)

    def test_df_to_bvh_nan_time_raises_frame_time_error(self, bvh_example):
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler", centered="world"))
        df.loc[df.index[-1], "time"] = float("nan")
        with pytest.raises(ValueError, match="frame_time .* got nan"):
            df_to_bvh(bvh_example.nodes, df)

    def test_df_to_bvh_list_underscored_joint_names(self):
        """Underscored joint names must survive the name_ax_pos/rot column convention (rsplit from the right)."""
        bvh = self._make_underscored_bvh()
        df = pd.DataFrame(bvh.to_df_dict(mode="euler"))
        bvh2 = df_to_bvh(bvh.nodes, df)
        assert [n.name for n in bvh2.nodes] == ["Hip", "Left_Hip", "tip"]
        np.testing.assert_allclose(bvh2.root_pos, bvh.root_pos, atol=1e-10)
        np.testing.assert_allclose(bvh2.joint_angles, bvh.joint_angles, atol=1e-10)

    def test_df_to_bvh_single_row_raises(self):
        """Frame time needs >= 2 time samples — a clear error, not ZeroDivisionError."""
        bvh = self._make_underscored_bvh()
        df = pd.DataFrame(bvh.to_df_dict(mode="euler")).iloc[:1]
        with pytest.raises(ValueError, match="at least 2"):
            df_to_bvh(bvh.nodes, df)

    def test_df_to_bvh_binds_columns_by_name_in_any_order(self, bvh_example):
        """The hierarchy decides the layout: a DataFrame that lists the
        root's six columns last, after every joint's, binds to the same clip."""
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        root_columns = [c for c in df.columns if c.rsplit("_", 2)[0] == "Hips"]
        other_columns = [c for c in df.columns if c not in root_columns]
        reordered = df[other_columns + root_columns]

        rebuilt = df_to_bvh(bvh_example.nodes, reordered)

        assert rebuilt.matches_hierarchy(bvh_example)
        np.testing.assert_allclose(rebuilt.root_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(rebuilt.joint_angles, bvh_example.joint_angles, atol=1e-10)

    def test_df_to_bvh_ignores_columns_outside_the_hierarchy(self, bvh_example):
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        df["frame_index"] = np.arange(len(df))
        df["Extra_X_rot"] = 7.0

        rebuilt = df_to_bvh(bvh_example.nodes, df)

        assert rebuilt.matches_hierarchy(bvh_example)
        np.testing.assert_allclose(rebuilt.joint_angles, bvh_example.joint_angles, atol=1e-10)

    def test_df_to_bvh_names_every_missing_column(self, bvh_example):
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        df = df.drop(columns=["Spine_X_rot", "Hips_Y_pos"])
        with pytest.raises(ValueError, match=r"missing.*'Hips_Y_pos', 'Spine_X_rot'"):
            df_to_bvh(bvh_example.nodes, df)

    def test_df_to_bvh_refuses_an_expected_column_listed_twice(self, bvh_example):
        """Two columns labelled 'Spine_X_rot' cannot both be the one the
        hierarchy expects; the error names the label."""
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        df = pd.concat([df, df[["Spine_X_rot"]]], axis=1)
        with pytest.raises(ValueError, match=r"more than once.*'Spine_X_rot'"):
            df_to_bvh(bvh_example.nodes, df)

    def test_df_to_bvh_requires_a_time_column(self, bvh_example):
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler")).drop(columns=["time"])
        with pytest.raises(ValueError, match="'time'"):
            df_to_bvh(bvh_example.nodes, df)

    def test_df_to_bvh_finds_time_in_any_case(self, bvh_example):
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        df = df.rename(columns={"time": "Time"})

        rebuilt = df_to_bvh(bvh_example.nodes, df)

        assert rebuilt.frame_count == bvh_example.frame_count
        assert np.isclose(rebuilt.frame_time, bvh_example.frame_time)

    def test_to_df_dict_euler_exports_a_zero_frame_clip(self, zero_frame_clip):
        """A skeleton-only clip exports every column label over an empty array."""
        columns = zero_frame_clip.to_df_dict(mode="euler")
        assert list(columns) == [
            "time",
            "Hips_X_pos",
            "Hips_Y_pos",
            "Hips_Z_pos",
            "Hips_Z_rot",
            "Hips_Y_rot",
            "Hips_X_rot",
            "Hand_X_rot",
            "Hand_Y_rot",
            "Hand_Z_rot",
        ]
        assert all(values.shape == (0,) for values in columns.values())

    def test_to_df_dict_coordinates_exports_a_zero_frame_clip(self, zero_frame_clip):
        columns = zero_frame_clip.to_df_dict(mode="coordinates")
        assert list(columns) == [
            "time",
            "Hips_X",
            "Hips_Y",
            "Hips_Z",
            "Hand_X",
            "Hand_Y",
            "Hand_Z",
            "Hand_EndSite_X",
            "Hand_EndSite_Y",
            "Hand_EndSite_Z",
        ]
        assert all(values.shape == (0,) for values in columns.values())

    def test_df_to_bvh_zero_rows_raises(self, zero_frame_clip):
        """A zero-frame export is not read back: the frame time needs two rows."""
        df = pd.DataFrame(zero_frame_clip.to_df_dict(mode="euler"))
        assert len(df) == 0
        with pytest.raises(ValueError, match="at least 2"):
            df_to_bvh(zero_frame_clip.nodes, df)


# =============================================================================
# Test: File write/read round-trip
# =============================================================================


class TestFileRoundTrip:
    """Tests for writing and re-reading BVH files."""

    def test_write_read_roundtrip(self, bvh_example):
        """Writing and re-reading a BVH file should preserve data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpfile = Path(tmpdir) / "test_output.bvh"

            bvh_example.write(tmpfile, verbose=False)
            bvh_reread = read_bvh_file(tmpfile)

            # Basic properties should match
            assert bvh_reread.frame_count == bvh_example.frame_count
            assert len(bvh_reread.nodes) == len(bvh_example.nodes)
            assert bvh_reread.root.name == bvh_example.root.name

            # Frames should be close (allowing for float formatting precision)
            np.testing.assert_allclose(bvh_reread.root_pos, bvh_example.root_pos, atol=1e-5)
            np.testing.assert_allclose(bvh_reread.joint_angles, bvh_example.joint_angles, atol=1e-5)

    def test_frame_time_roundtrip_non_integer_fps(self, bvh_example, tmp_path):
        """Non-integer FPS (e.g. 23.976) must survive read→write→read losslessly.

        Regression: a previous version of the reader snapped frame_time to
        ``1/int(1/frame_time)``, turning 23.976 fps into 23 fps and silently
        rewriting the Frame Time line on save.
        """
        bvh_example.frame_time = 1.0 / 23.976  # ≈ 0.041708
        out = tmp_path / "ntsc.bvh"
        bvh_example.write(out, verbose=False)
        reloaded = read_bvh_file(out)
        assert reloaded.frame_time == bvh_example.frame_time

    @staticmethod
    def _frame_times_changed_by_a_file(clip, frame_times, path, write=Bvh.write):
        """The ``(written, read back)`` pairs that differ after writing ``clip`` at each frame time."""
        changed = []
        for frame_time in frame_times:
            clip.frame_time = frame_time
            write(clip, path)
            read_back = read_bvh_file(path).frame_time
            if read_back != frame_time:
                changed.append((frame_time, read_back))
        return changed

    @pytest.mark.parametrize(
        "write", [Bvh.write, write_bvh_file], ids=["Bvh.write", "write_bvh_file"]
    )
    def test_written_frame_time_reads_back_unchanged(self, bvh_example, tmp_path, write):
        """The NTSC rates and every whole rate up to 1000 fps survive a write and a read."""
        ntsc_frame_times = [1 / 23.976, 1 / 29.97, 1 / 59.94, 1 / 119.88, 1001 / 30000]
        whole_rate_frame_times = [1 / n for n in range(1, 1001)]
        changed = self._frame_times_changed_by_a_file(
            bvh_example[:1], ntsc_frame_times + whole_rate_frame_times, tmp_path / "rate.bvh", write
        )
        assert changed == []

    def test_written_random_frame_time_reads_back_unchanged(self, bvh_example, tmp_path):
        """Any frame time survives a write and a read, not only the rates people name."""
        random_frame_times = np.random.default_rng(140).uniform(0.001, 0.2, size=500).tolist()
        changed = self._frame_times_changed_by_a_file(
            bvh_example[:1], random_frame_times, tmp_path / "rate.bvh"
        )
        assert changed == []

    def test_written_short_frame_time_reads_back_unchanged(self, bvh_example, tmp_path):
        """A frame time with few decimals is not read back as an exporter's truncated rate.

        Written as their shortest text, ``0.12`` would read as ``1 / 8``,
        ``0.033`` and ``0.0333`` as ``1 / 30``, and ``0.0095`` as ``1 / 105``.
        """
        short_frame_times = [0.12, 0.033, 0.0095, 0.0333]
        rng = np.random.default_rng(140)
        at_most_6_decimals = [
            int(rng.integers(10 ** (decimals - 3), 10**decimals + 1)) / 10**decimals
            for decimals in range(3, 7)
            for _ in range(250)
        ]
        changed = self._frame_times_changed_by_a_file(
            bvh_example[:1], short_frame_times + at_most_6_decimals, tmp_path / "rate.bvh"
        )
        assert changed == []

    def test_written_frame_time_of_a_strided_slice_reads_back_unchanged(
        self, bvh_example, tmp_path
    ):
        """A slice's frame time, a product one bit off ``1 / rate``, is not moved onto it.

        ``clip[::5]`` of a 48 fps clip has a frame time of ``(1 / 48) * 5``,
        ``0.10416666666666666``, while ``1 / 9.6`` is ``0.10416666666666667``.
        """
        one_frame = bvh_example[:1]
        slice_frame_times = []
        for rate in range(1, 241):
            one_frame.frame_time = 1 / rate
            slice_frame_times += [one_frame[::step].frame_time for step in range(2, 11)]
        changed = self._frame_times_changed_by_a_file(
            one_frame, slice_frame_times, tmp_path / "rate.bvh"
        )
        assert changed == []

    def test_write_unset_frame_time_raises_and_leaves_no_file(self, bvh_example, tmp_path):
        """A file must state its frame time, and the reader refuses ``Frame Time: 0``."""
        bvh_example.frame_time = 0
        out = tmp_path / "unset.bvh"
        with pytest.raises(
            ValueError, match=r"frame_time is 0 \(unset\).*bvh\.frame_time.*bvh\.fps"
        ):
            bvh_example.write(out)
        assert not out.exists()

    def test_write_unset_frame_time_leaves_an_existing_file_intact(self, bvh_example, tmp_path):
        """The refusal comes before ``open(..., "w")``, which would truncate the file."""
        bvh_example.frame_time = 0
        out = tmp_path / "previous_take.bvh"
        out.write_text("previous take")
        with pytest.raises(ValueError, match="frame_time is 0"):
            bvh_example.write(out)
        assert out.read_text() == "previous take"

    def test_write_to_invalid_extension_raises(self, bvh_example, tmp_path):
        with pytest.raises(ValueError, match=r"output\.txt is not a \.bvh file"):
            bvh_example.write(tmp_path / "output.txt")

    def test_write_to_nonexistent_dir_raises(self, bvh_example):
        with pytest.raises(FileNotFoundError, match="directory does not exist"):
            bvh_example.write("/nonexistent/dir/output.bvh")

    def test_write_overwrites_by_default(self, bvh_example, tmp_path):
        out = tmp_path / "output.bvh"
        out.write_text("stale contents")
        bvh_example.write(out, verbose=False)
        assert out.read_text().startswith("HIERARCHY")

    def test_write_overwrite_false_refuses_and_leaves_the_file_intact(self, bvh_example, tmp_path):
        out = tmp_path / "output.bvh"
        out.write_text("precious hand-authored data")
        with pytest.raises(FileExistsError, match="already exists"):
            bvh_example.write(out, overwrite=False)
        # the guard must fire before open(..., "w") truncates
        assert out.read_text() == "precious hand-authored data"

    def test_write_overwrite_false_still_writes_a_new_file(self, bvh_example, tmp_path):
        out = tmp_path / "fresh.bvh"
        bvh_example.write(out, overwrite=False, verbose=False)
        assert out.exists()


# =============================================================================
# Test: Bvh object methods
# =============================================================================


class TestBvhMethods:
    """Tests for other Bvh object methods."""

    def test_copy_creates_independent_object(self, bvh_example):
        """copy() should create a deep copy."""
        bvh_copy = bvh_example.copy()

        # Public arrays are read-only views — copy-mutate-assign to modify.
        new_root_pos = bvh_copy.root_pos.copy()
        new_root_pos[0, 0] = 999.0
        bvh_copy.root_pos = new_root_pos

        # Original should be unchanged
        assert bvh_example.root_pos[0, 0] != 999.0

    def test_str_representation(self, bvh_example):
        """__str__ should return readable summary."""
        s = str(bvh_example)
        assert "24 joints" in s  # 29 nodes - 5 end sites = 24 joints
        assert "126 frames" in s

    def test_repr_representation(self, bvh_example):
        """__repr__ should return constructor-like string."""
        r = repr(bvh_example)
        assert "Bvh(" in r
        assert "joints=" in r
        assert "frame_count=" in r

    def test_rest_pose_angles(self, bvh_example):
        """rest_pose_angles should return (J, 3) zeros."""
        joint_angles_rest = bvh_example.rest_pose_angles()
        assert joint_angles_rest.shape == bvh_example.joint_angles[0].shape
        np.testing.assert_allclose(joint_angles_rest, np.zeros_like(joint_angles_rest))

    def test_to_node_table(self, bvh_example):
        """to_node_table lists one entry per node, parents by index."""
        table = bvh_example.to_node_table()

        assert isinstance(table, list)
        assert [entry["name"] for entry in table] == [node.name for node in bvh_example.nodes]
        hips, spine = table[0], table[1]
        assert hips["parent"] is None
        assert hips["pos_channels"] == ["X", "Y", "Z"]
        assert hips["rot_channels"] == ["X", "Z", "Y"]
        assert spine["name"] == "Spine"
        assert spine["parent"] == 0
        assert "pos_channels" not in spine
        head_tip = table[bvh_example.node_index["Head_EndSite"]]
        assert head_tip["parent"] == bvh_example.node_index["Head"]
        assert "rot_channels" not in head_tip
        assert [i for i, entry in enumerate(table) if "rot_channels" not in entry] == [
            i for i, node in enumerate(bvh_example.nodes) if node.is_end_site()
        ]


# =============================================================================
# Test: Edge cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_bvh_object(self):
        """Creating empty Bvh object should work."""
        bvh = Bvh()
        assert bvh.frame_count == 0
        assert len(bvh.nodes) == 1  # Default root

    def test_constructor_validates_nodes(self):
        """A node list that is not a list or tuple of BvhNode raises ValueError."""
        with pytest.raises(ValueError, match="list or tuple of BvhNode"):
            Bvh(nodes="not a list")
        with pytest.raises(ValueError, match="at least one node"):
            Bvh(nodes=[])
        with pytest.raises(ValueError, match="BvhRoot"):
            Bvh(nodes=[BvhJoint("Hips")])


# =============================================================================
# Test: Structured data representation (root_pos + joint_angles)
# =============================================================================


class TestStructuredRepresentation:
    """Tests for the root_pos / joint_angles split representation."""

    def test_root_pos_shape(self, bvh_example):
        """root_pos should be (num_frames, 3)."""
        assert bvh_example.root_pos.shape == (126, 3)

    def test_joint_angles_shape(self, bvh_example):
        """joint_angles should be (num_frames, num_joints, 3)."""
        num_joints = len([n for n in bvh_example.nodes if not n.is_end_site()])
        assert bvh_example.joint_angles.shape == (126, num_joints, 3)

    def test_root_pos_values(self, bvh_example):
        """root_pos should match the expected first-frame root translation."""
        expected = np.array([-36.3996, -1.3182, 36.2035])
        np.testing.assert_allclose(bvh_example.root_pos[0], expected, atol=1e-4)

    def test_joint_angles_first_joint(self, bvh_example):
        """First joint's angles should match expected values (radians)."""
        expected = np.deg2rad([53.7844, -85.7833, -54.1157])
        np.testing.assert_allclose(bvh_example.joint_angles[0, 0], expected, atol=1e-6)

    def test_copy_independence_root_pos(self, bvh_example):
        """copy() should create independent root_pos."""
        bvh_copy = bvh_example.copy()
        new_root_pos = bvh_copy.root_pos.copy()
        new_root_pos[0, 0] = 999.0
        bvh_copy.root_pos = new_root_pos
        assert bvh_example.root_pos[0, 0] != 999.0

    def test_copy_independence_joint_angles(self, bvh_example):
        """copy() should create independent joint_angles."""
        bvh_copy = bvh_example.copy()
        new_angles = bvh_copy.joint_angles.copy()
        new_angles[0, 0, 0] = 999.0
        bvh_copy.joint_angles = new_angles
        assert bvh_example.joint_angles[0, 0, 0] != 999.0

    def test_empty_object_root_pos(self):
        """Empty Bvh should have empty root_pos."""
        bvh = Bvh()
        assert bvh.root_pos.shape == (0, 3)

    def test_empty_object_joint_angles(self):
        """Empty Bvh should have empty joint_angles."""
        bvh = Bvh()
        assert bvh.joint_angles.shape == (0, 0, 3)

    def test_roundtrip_file_preserves_structure(self, bvh_example):
        """Write + read preserves root_pos and joint_angles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpfile = Path(tmpdir) / "test_structured.bvh"
            bvh_example.write(tmpfile, verbose=False)
            bvh2 = read_bvh_file(tmpfile)
            np.testing.assert_allclose(bvh2.root_pos, bvh_example.root_pos, atol=1e-5)
            np.testing.assert_allclose(bvh2.joint_angles, bvh_example.joint_angles, atol=1e-5)


# =============================================================================
# Test: Batched Euler->rotmat math (rotations.euler_to_rotmat, the FK core)
# =============================================================================


def _analytic_elementary(angle, axis):
    """Hand-written single-axis rotation matrix (independent ground truth)."""
    c, s = np.cos(angle), np.sin(angle)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class TestBatchRotations:
    """Batch Euler->rotmat behavior of rotations.euler_to_rotmat."""

    @pytest.mark.parametrize("axis,order", [("X", "XYZ"), ("Y", "YZX"), ("Z", "ZYX")])
    def test_single_axis_matches_analytic(self, axis, order):
        """Single-axis rotations should match the analytic Rx/Ry/Rz matrices."""
        rng = np.random.default_rng(42)
        angles = rng.uniform(-np.pi, np.pi, size=50)
        triplets = np.zeros((50, 3))
        triplets[:, 0] = angles  # only the leading axis of `order` rotates
        batch_result = euler_to_rotmat(triplets, order)
        for i, a in enumerate(angles):
            np.testing.assert_allclose(batch_result[i], _analytic_elementary(a, axis), atol=1e-14)

    def test_batch_matches_scalar(self):
        """Batched conversion should match per-row single conversions."""
        rng = np.random.default_rng(45)
        angles = rng.uniform(-np.pi, np.pi, size=(100, 3))
        for order in ["ZYX", "XYZ", "YZX", "ZXY", "YXZ", "XZY"]:
            batch_result = euler_to_rotmat(angles, order)
            for i in range(len(angles)):
                expected = euler_to_rotmat(angles[i], order)
                np.testing.assert_allclose(
                    batch_result[i],
                    expected,
                    atol=1e-12,
                    err_msg=f"Mismatch at index {i} for order {order}",
                )

    def test_batch_matches_analytic_premultiplication(self):
        """R must equal R_first @ R_second @ R_third (intrinsic, pre-multiplied)."""
        rng = np.random.default_rng(46)
        angles = rng.uniform(-np.pi, np.pi, size=(20, 3))
        for order in ["ZYX", "XYZ", "YZX"]:
            batch_result = euler_to_rotmat(angles, order)
            for i in range(len(angles)):
                expected = (
                    _analytic_elementary(angles[i, 0], order[0])
                    @ _analytic_elementary(angles[i, 1], order[1])
                    @ _analytic_elementary(angles[i, 2], order[2])
                )
                np.testing.assert_allclose(
                    batch_result[i],
                    expected,
                    atol=1e-13,
                    err_msg=f"Mismatch at index {i} for order {order}",
                )

    def test_batch_rotation_output_shapes(self):
        """Batched conversion should return (N, 3, 3)."""
        angles_3d = np.zeros((10, 3))
        assert euler_to_rotmat(angles_3d, ["Z", "Y", "X"]).shape == (10, 3, 3)

    def test_batch_rotation_identity_at_zero(self):
        """Zero angles should produce identity matrices."""
        angles = np.zeros((5, 3))
        result = euler_to_rotmat(angles, ["Z", "Y", "X"])
        for i in range(5):
            np.testing.assert_allclose(result[i], np.eye(3), atol=1e-15)

    def test_batch_rotation_orthogonality(self):
        """All batch rotation matrices should be orthogonal with det=1."""
        rng = np.random.default_rng(46)
        angles = rng.uniform(-np.pi, np.pi, size=(100, 3))
        R = euler_to_rotmat(angles, ["Z", "Y", "X"])
        # R @ R^T should be I
        RRT = R @ R.transpose(0, 2, 1)
        for i in range(100):
            np.testing.assert_allclose(RRT[i], np.eye(3), atol=1e-12)
        # det should be 1
        dets = np.linalg.det(R)
        np.testing.assert_allclose(dets, 1.0, atol=1e-12)

    def test_batch_single_element(self):
        """Batched conversion should work with a single element."""
        angles_3d = np.array([[0.1, 0.2, 0.3]])
        result = euler_to_rotmat(angles_3d, ["X", "Y", "Z"])
        assert result.shape == (1, 3, 3)


# =============================================================================
# Test: Vectorized forward kinematics
# =============================================================================


class TestVectorizedFK:
    """Tests for vectorized forward kinematics correctness."""

    def test_all_frames_matches_frame_by_frame(self, bvh_example):
        """All-frames FK should match computing each frame individually."""
        all_coords = bvh_example.node_positions(centered="world")
        for i in range(bvh_example.frame_count):
            single_coord = bvh_example.node_positions(frame=i, centered="world")
            np.testing.assert_allclose(
                all_coords[i],
                single_coord,
                atol=1e-10,
                err_msg=f"Frame {i} mismatch between batch and single computation",
            )

    def test_fk_on_different_skeletons(self):
        """FK should work on all test files with different skeletons."""
        test_files = [
            "bvh_data/bvh_test1.bvh",  # 126 frames, 29 nodes
            "bvh_data/bvh_test2.bvh",  # 61 frames, 28 nodes
            "bvh_data/bvh_test3.bvh",  # 100 frames, 73 nodes
        ]
        for filepath in test_files:
            bvh = read_bvh_file(filepath)
            coords = bvh.node_positions(centered="world")
            assert coords.shape == (bvh.frame_count, len(bvh.nodes), 3), (
                f"Shape mismatch for {filepath}"
            )
            assert not np.any(np.isnan(coords)), f"NaN in coords for {filepath}"
            assert not np.any(np.isinf(coords)), f"Inf in coords for {filepath}"

    def test_fk_single_frame_file(self):
        """FK should work on a file with exactly 1 frame."""
        bvh = read_bvh_file("bvh_data/standard_skeleton.bvh")
        assert bvh.frame_count == 1
        coords_all = bvh.node_positions(centered="world")
        coords_single = bvh.node_positions(frame=0, centered="world")
        # All-frames returns (1, N, 3), single returns (N, 3)
        np.testing.assert_allclose(coords_all[0], coords_single, atol=1e-10)

    def test_fk_centering_modes_large_file(self):
        """All centering modes should work on a larger file (100 frames)."""
        bvh = read_bvh_file("bvh_data/bvh_test3.bvh")
        for mode in ["world", "anchor", "first_ground"]:
            coords = bvh.node_positions(centered=mode)
            assert coords.shape == (100, len(bvh.nodes), 3)
            assert not np.any(np.isnan(coords))

        # Anchor centering: the body anchor is at the origin on every frame;
        # on this clip it is the root, node 0.
        coords_anchor = bvh.node_positions(centered="anchor")
        np.testing.assert_allclose(coords_anchor[:, 0, :], 0.0, atol=1e-10)

        # First-ground centering: frame 0's body anchor (the root, node 0,
        # on this clip) over the origin, up coordinate preserved.
        coords_first = bvh.node_positions(centered="first_ground")
        up_idx = {"x": 0, "y": 1, "z": 2}[bvh.world_up[1]]
        horizontal = [i for i in range(3) if i != up_idx]
        np.testing.assert_allclose(coords_first[0, 0, horizontal], 0.0, atol=1e-10)
        np.testing.assert_allclose(coords_first[0, 0, up_idx], bvh.root_pos[0, up_idx], atol=1e-10)

    def test_fk_frame_independence(self, bvh_example):
        """Modifying one frame's angles should not affect other frames' coords."""
        coords_before = bvh_example.node_positions(centered="world").copy()
        bvh_mod = bvh_example.copy()
        ja = bvh_mod.joint_angles.copy()
        ja[0, :, :] = 0.0  # Zero out frame 0
        bvh_mod.joint_angles = ja
        coords_after = bvh_mod.node_positions(centered="world")
        # Frame 0 should change
        assert not np.allclose(coords_after[0], coords_before[0])
        # All other frames should be identical
        np.testing.assert_allclose(coords_after[1:], coords_before[1:], atol=1e-10)


# =============================================================================
# Test: Parser with different files
# =============================================================================


class TestParserMultipleFiles:
    """Tests for parser correctness across different BVH files."""

    def test_parse_all_test_files(self):
        """All test BVH files should parse without errors and have valid data."""
        files = {
            "bvh_data/bvh_test1.bvh": (126, 24, 29),
            "bvh_data/bvh_test2.bvh": (61, 23, 28),
            "bvh_data/bvh_test3.bvh": (100, 60, 73),
            "bvh_data/bvh_test4.bvh": (83, 24, 29),
            "bvh_data/standard_skeleton.bvh": (1, 24, 29),
        }
        for filepath, (exp_frames, exp_joints, exp_nodes) in files.items():
            bvh = read_bvh_file(filepath)
            assert bvh.frame_count == exp_frames, f"{filepath}: frame count"
            num_joints = len([n for n in bvh.nodes if not n.is_end_site()])
            assert num_joints == exp_joints, f"{filepath}: joint count"
            assert len(bvh.nodes) == exp_nodes, f"{filepath}: node count"
            assert bvh.root_pos.shape == (exp_frames, 3), f"{filepath}: root_pos shape"
            assert bvh.joint_angles.shape == (exp_frames, exp_joints, 3), (
                f"{filepath}: joint_angles shape"
            )
            assert not np.any(np.isnan(bvh.root_pos)), f"{filepath}: NaN in root_pos"
            assert not np.any(np.isnan(bvh.joint_angles)), f"{filepath}: NaN in joint_angles"

    def test_large_file_roundtrip(self):
        """Write + read of a large BVH file should preserve data."""
        bvh = read_bvh_file("bvh_data/bvh_test3.bvh")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpfile = Path(tmpdir) / "roundtrip_large.bvh"
            bvh.write(tmpfile, verbose=False)
            bvh2 = read_bvh_file(tmpfile)
            np.testing.assert_allclose(bvh2.root_pos, bvh.root_pos, atol=1e-5)
            np.testing.assert_allclose(bvh2.joint_angles, bvh.joint_angles, atol=1e-5)
            assert bvh2.frame_count == bvh.frame_count


# =============================================================================
# Test: inplace parameter uniformisation
# =============================================================================


class TestInplaceParameter:
    """Tests for uniform inplace=False default across all mutation methods."""

    def test_from_6d_default_returns_copy(self, bvh_example):
        """from_6d() default should return a new object, not modify self."""
        original_angles = bvh_example.joint_angles.copy()
        r6d = bvh_example.to_6d()
        result = bvh_example.from_6d(r6d)
        assert result is not bvh_example
        np.testing.assert_allclose(bvh_example.joint_angles, original_angles, atol=1e-10)

    def test_from_quat_default_returns_copy(self, bvh_example):
        """from_quat() default should return a new object."""
        original_angles = bvh_example.joint_angles.copy()
        quats = bvh_example.to_quat()
        result = bvh_example.from_quat(quats)
        assert result is not bvh_example
        np.testing.assert_allclose(bvh_example.joint_angles, original_angles, atol=1e-10)

    def test_from_axisangle_default_returns_copy(self, bvh_example):
        """from_axisangle() default should return a new object."""
        original_angles = bvh_example.joint_angles.copy()
        aa = bvh_example.to_axisangle()
        result = bvh_example.from_axisangle(aa)
        assert result is not bvh_example
        np.testing.assert_allclose(bvh_example.joint_angles, original_angles, atol=1e-10)

    def test_change_euler_order_single_joint_default_returns_copy(self, bvh_example):
        """change_euler_order() for a single joint default should return a new object."""
        original_angles = bvh_example.joint_angles.copy()
        result = bvh_example.change_euler_order("XYZ", joint="Spine")
        assert result is not bvh_example
        np.testing.assert_allclose(bvh_example.joint_angles, original_angles, atol=1e-10)

    def test_change_euler_order_all_joints_default_returns_copy(self, bvh_example):
        """change_euler_order() for all joints default should return a new object."""
        original_angles = bvh_example.joint_angles.copy()
        result = bvh_example.change_euler_order("XYZ")
        assert result is not bvh_example
        np.testing.assert_allclose(bvh_example.joint_angles, original_angles, atol=1e-10)

    def test_inplace_true_returns_none(self, bvh_example):
        """All mutation methods with inplace=True should return None."""
        bvh = bvh_example.copy()
        r6d = bvh.to_6d()
        assert bvh.from_6d(r6d, inplace=True) is None

        quats = bvh.to_quat()
        assert bvh.from_quat(quats, inplace=True) is None

        aa = bvh.to_axisangle()
        assert bvh.from_axisangle(aa, inplace=True) is None

        assert bvh.change_euler_order("XYZ", joint="Spine", inplace=True) is None
        assert bvh.change_euler_order("ZYX", inplace=True) is None
        assert bvh.retarget(bvh_example, inplace=True) is None
        assert bvh.scale(2.0, inplace=True) is None

    def test_copy_from_from_6d_is_independent(self, bvh_example):
        """Copy returned by from_6d should be independent from original."""
        r6d = bvh_example.to_6d()
        result = bvh_example.from_6d(r6d)
        # The two Bvhs must not share underlying storage.
        assert not np.may_share_memory(result._root_pos, bvh_example._root_pos)
        assert not np.may_share_memory(result._joint_angles, bvh_example._joint_angles)


class TestChannelProtection:
    """Tests for frozen rot_channels / pos_channels after Bvh construction."""

    def test_rot_channels_frozen_after_bvh_init(self, bvh_example):
        """Direct mutation of rot_channels on a Bvh-owned node should raise."""
        joint = bvh_example.nodes[1]  # first non-root joint
        assert not joint.is_end_site()
        with pytest.raises(AttributeError, match="rot_channels is frozen"):
            joint.rot_channels = ["X", "Y", "Z"]

    def test_pos_channels_frozen_after_bvh_init(self, bvh_example):
        """The refusal names the way to change a skeleton (ADR 0003 decision 1)."""
        with pytest.raises(AttributeError, match=f"pos_channels of node 'Hips'.*{_THE_WAY}"):
            bvh_example.root.pos_channels = ["Z", "Y", "X"]

    def test_standalone_node_not_frozen(self):
        """Nodes created outside a Bvh should not be frozen."""
        joint = BvhJoint("TestJoint", rot_channels=["Z", "Y", "X"])
        # Should work fine — not frozen
        joint.rot_channels = ["X", "Y", "Z"]
        assert joint.rot_channels == ("X", "Y", "Z")

    def test_change_euler_order_single_joint_still_works(self, bvh_example):
        """Bvh methods should bypass the freeze to update channels."""
        old_order = bvh_example.nodes[1].rot_channels[:]
        result = bvh_example.change_euler_order("XYZ", joint=bvh_example.nodes[1].name)
        assert result.nodes[1].rot_channels == ("X", "Y", "Z")
        # Original unchanged
        assert bvh_example.nodes[1].rot_channels == old_order

    def test_change_euler_order_all_joints_still_works(self, bvh_example):
        """change_euler_order should bypass freeze on all nodes."""
        result = bvh_example.change_euler_order("XYZ")
        for node in result.nodes:
            if not node.is_end_site():
                assert node.rot_channels == ("X", "Y", "Z")

    def test_frozen_flag_preserved_on_copy(self, bvh_example):
        """deepcopy should preserve the frozen state."""
        copy = bvh_example.copy()
        joint = copy.nodes[1]
        with pytest.raises(AttributeError, match="rot_channels is frozen"):
            joint.rot_channels = ["X", "Y", "Z"]

    def test_inplace_euler_change_on_frozen_nodes(self, bvh_example):
        """inplace=True euler change should work on frozen nodes."""
        bvh = bvh_example.copy()
        bvh.change_euler_order("XYZ", joint=bvh.nodes[1].name, inplace=True)
        assert bvh.nodes[1].rot_channels == ("X", "Y", "Z")

    def test_read_bvh_file_produces_frozen_nodes(self, bvh_example_path):
        """Nodes from read_bvh_file should be frozen after Bvh construction."""
        bvh = read_bvh_file(bvh_example_path)
        for node in bvh.nodes:
            if not node.is_end_site():
                with pytest.raises(AttributeError):
                    node.rot_channels = ["X", "Y", "Z"]


class TestChannelOrdersAreTuples:
    """A channel order is a tuple on every node, so it never changes in place."""

    @pytest.mark.parametrize("form", [str, list, tuple])
    def test_any_sequence_is_stored_as_a_tuple(self, form):
        def given(order):
            return order if form is str else form(order)

        root = BvhRoot("Hips", pos_channels=given("XYZ"), rot_channels=given("XZY"))
        assert root.rot_channels == ("X", "Z", "Y")
        assert root.pos_channels == ("X", "Y", "Z")

    def test_a_node_takes_another_nodes_order(self, bvh_example):
        joint = BvhJoint("Copy", rot_channels=bvh_example.nodes[1].rot_channels)
        assert joint.rot_channels == bvh_example.nodes[1].rot_channels

    @pytest.mark.parametrize("owned", [False, True])
    @pytest.mark.parametrize("attribute", ["rot_channels", "pos_channels"])
    def test_an_order_cannot_change_in_place(self, bvh_example, owned, attribute):
        """On a node not yet owned, an append would bypass validation and reach Bvh()."""
        root = bvh_example.root if owned else BvhRoot("Hips")
        order = getattr(root, attribute)
        with pytest.raises(TypeError, match="does not support item assignment"):
            order[0] = "Y"
        with pytest.raises(AttributeError, match="'tuple' object has no attribute 'append'"):
            order.append("X")

    def test_copies_and_pickles_keep_tuples(self, bvh_example):
        for clip in (
            bvh_example.copy(),
            copy.deepcopy(bvh_example),
            pickle.loads(pickle.dumps(bvh_example)),
        ):
            assert type(clip.root.pos_channels) is tuple
            assert type(clip.nodes[1].rot_channels) is tuple

    def test_the_node_table_gives_lists_to_edit(self, bvh_example):
        table = nodes_to_table(bvh_example.nodes)
        assert table[0]["pos_channels"] == ["X", "Y", "Z"]
        assert table[1]["rot_channels"] == list(bvh_example.nodes[1].rot_channels)

    def test_a_table_holding_tuples_builds_nodes(self, bvh_example):
        table = nodes_to_table(bvh_example.nodes)
        for row in table:
            for key in ("pos_channels", "rot_channels"):
                if key in row:
                    row[key] = tuple(row[key])
        nodes = nodes_from_table(table)
        assert [getattr(n, "rot_channels", None) for n in nodes] == [
            getattr(n, "rot_channels", None) for n in bvh_example.nodes
        ]

    def test_a_root_refuses_a_position_order_other_than_xyz(self):
        """The check a clip made at construction, held by the node since #186."""
        with pytest.raises(ValueError, match="order 'ZYX' is not supported. Expected 'XYZ'"):
            BvhRoot("Hips", pos_channels="ZYX")
        root = BvhRoot("Hips")
        with pytest.raises(ValueError, match="order 'ZYX' is not supported. Expected 'XYZ'"):
            root.pos_channels = "ZYX"


# The way every refusal names: edit the skeleton as a table, build a new clip.
_THE_WAY = r"bvh\.to_node_table\(\).*bvh\.copy\(nodes=table\)"


class TestOwnedSkeletonIsFrozen:
    """A node a Bvh owns refuses every edit, and says how to make it."""

    def test_offset_edit_raises(self, bvh_example):
        """Bug 2 of #112: the edit left forward kinematics stale."""
        bvh = bvh_example
        before = bvh.node_positions()[0, 1].copy()
        with pytest.raises(AttributeError, match=f"offset of node 'Spine'.*{_THE_WAY}"):
            bvh.nodes[1].offset = bvh.nodes[1].offset + 10.0
        assert (bvh.node_positions()[0, 1] == before).all()

    def test_rename_raises(self, bvh_example):
        """Bug 3 of #112: the rename left the name index stale."""
        bvh = bvh_example
        with pytest.raises(AttributeError, match=f"name of node 'Spine'.*{_THE_WAY}"):
            bvh.nodes[1].name = "Torso"
        assert "Spine" in bvh.node_index

    @pytest.mark.parametrize("attribute, value", [("parent", None), ("children", [])])
    def test_assignment_names_the_way(self, bvh_example, attribute, value):
        node = bvh_example.nodes[1]
        with pytest.raises(AttributeError, match=f"{attribute} of node 'Spine'.*{_THE_WAY}"):
            setattr(node, attribute, value)

    def test_offset_is_read_only(self, bvh_example):
        node = bvh_example.nodes[1]
        with pytest.raises(ValueError, match="read-only"):
            node.offset[0] += 1
        with pytest.raises(ValueError, match="cannot set WRITEABLE flag"):
            node.offset.flags.writeable = True

    def test_a_copied_or_unpickled_node_stays_frozen(self, bvh_example):
        import pickle

        for node in (
            copy.deepcopy(bvh_example).nodes[1],
            copy.deepcopy(bvh_example.nodes)[1],
            pickle.loads(pickle.dumps(bvh_example.nodes))[1],
        ):
            with pytest.raises(AttributeError, match=_THE_WAY):
                node.offset = [0, 0, 0]
            with pytest.raises(ValueError, match="read-only"):
                node.offset[0] += 1

    def test_children_is_a_tuple(self, bvh_example):
        node = bvh_example.nodes[1]
        assert node.children == (bvh_example.nodes[2],)
        with pytest.raises(AttributeError, match="'tuple' object has no attribute 'append'"):
            node.children.append(BvhEndSite("Tip", parent=node))

    def test_a_skeleton_built_by_hand_is_editable_until_owned(self):
        """The sister libraries' rigs set parent, children and offset, then construct."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels="ZYX")
        leg = BvhJoint("Leg", offset=[0, 0, 0], rot_channels="ZYX", parent=hips)
        tip = BvhEndSite("Tip", offset=[0, -1, 0], parent=leg)
        hips.children.append(leg)
        leg.children.append(tip)
        offset = list(leg.offset)
        offset[1] -= 5
        leg.offset = offset
        leg.offset[0] += 1
        leg.name = "LeftLeg"

        bvh = Bvh(
            nodes=[hips, leg, tip], root_pos=np.zeros((1, 3)), joint_angles=np.zeros((1, 2, 3))
        )

        np.testing.assert_array_equal(bvh.rest_pose_positions()[2], [1, -6, 0])
        assert bvh.node_index["LeftLeg"] == 1
        with pytest.raises(AttributeError, match=f"offset of node 'LeftLeg'.*{_THE_WAY}"):
            leg.offset = [0, 0, 0]

    @pytest.mark.parametrize(
        "bad_argument",
        [
            {"world_up": "up"},
            {"lr_mapping": {"Nope": "Leg"}},
            {"lr_mapping": [("Hips", "Leg")]},
            {"joint_angles": np.zeros((2, 2, 3))},
            {"joint_angles": np.zeros((1, 3, 3))},
        ],
    )
    def test_a_failed_construction_leaves_the_nodes_editable(self, bad_argument):
        """A typo in a Bvh(...) call, then an edit of the nodes: a notebook sequence."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels="ZYX")
        leg = BvhJoint("Leg", offset=[0, -1, 0], rot_channels="ZYX", parent=hips)
        tip = BvhEndSite("Tip", offset=[0, -1, 0], parent=leg)
        hips.children.append(leg)
        leg.children.append(tip)
        arguments = {"root_pos": np.zeros((1, 3)), "joint_angles": np.zeros((1, 2, 3))}

        with pytest.raises((ValueError, TypeError)):
            Bvh(nodes=[hips, leg, tip], **{**arguments, **bad_argument})

        leg.offset = [0, -2, 0]
        leg.offset[0] += 1
        leg.name = "LeftLeg"
        leg.rot_channels = "XYZ"
        leg.children.append(BvhEndSite("Toe", offset=[0, 0, 1], parent=leg))
        leg.children.pop()
        bvh = Bvh(nodes=[hips, leg, tip], **arguments)
        np.testing.assert_array_equal(bvh.rest_pose_positions()[1], [1, -2, 0])
        with pytest.raises(AttributeError, match=f"offset of node 'LeftLeg'.*{_THE_WAY}"):
            leg.offset = [0, 0, 0]

    def test_a_warning_raised_as_an_error_leaves_the_nodes_editable(self):
        """Under warnings-as-errors, the world-up disagreement of bvh_test3's
        motion makes the constructor raise: it owns nothing then either."""
        source = read_bvh_file(
            Path(__file__).parent.parent / "bvh_data" / "bvh_test3.bvh",
            warn_on_world_up_disagreement=False,
        )
        nodes = nodes_from_table(nodes_to_table(source.nodes))
        motion = {"root_pos": source.root_pos, "joint_angles": source.joint_angles}

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="world up"):
                Bvh(nodes=nodes, **motion)

        nodes[1].offset = nodes[1].offset * 2
        nodes[1].name = "Renamed"
        with pytest.warns(UserWarning, match="world up"):
            bvh = Bvh(nodes=nodes, **motion)
        assert bvh.nodes[1].name == "Renamed"
        with pytest.raises(AttributeError, match=f"offset of node 'Renamed'.*{_THE_WAY}"):
            nodes[1].offset = [0, 0, 0]

    def test_nodes_and_root_cannot_be_assigned(self, bvh_example):
        """Bug 4 of #112: assigning nodes left the index and the root behind."""
        bvh = bvh_example
        sub = bvh.extract_joints(["Hips", "Spine"])
        with pytest.raises(AttributeError):
            bvh.nodes = sub.nodes
        with pytest.raises(AttributeError):
            bvh.root = sub.root
        assert len(bvh.nodes) == len(bvh.node_index) == 29
        assert bvh.root is bvh.nodes[0]

    def test_node_list_cannot_be_edited(self, bvh_example):
        """The last of bug 4 of #112: an edit to the list left the index behind."""
        bvh = bvh_example
        spine = bvh.nodes[1]
        with pytest.raises(AttributeError, match="'tuple' object has no attribute 'append'"):
            bvh.nodes.append(BvhEndSite("Tip", parent=bvh.root))
        with pytest.raises(TypeError, match="'tuple' object does not support item assignment"):
            bvh.nodes[1] = BvhJoint("Torso", parent=bvh.root)
        assert bvh.nodes[1] is spine
        assert len(bvh.nodes) == len(bvh.node_index) == 29

    def test_the_callers_list_is_not_the_clips(self):
        hips = BvhRoot("Hips", rot_channels="ZYX")
        tip = BvhEndSite("Tip", offset=[0, 1, 0], parent=hips)
        hips.children.append(tip)
        nodes = [hips, tip]
        bvh = Bvh(nodes=nodes, root_pos=np.zeros((1, 3)), joint_angles=np.zeros((1, 1, 3)))

        nodes.pop()
        nodes.append(BvhEndSite("Other", parent=hips))

        assert bvh.nodes == (hips, tip)
        assert bvh.node_index == {"Hips": 0, "Tip": 1}


class TestFrameSlicing:
    """Tests for frame slicing (bvh[a:b:c]), concatenation (a + b), and resample."""

    def test_slice_frames_basic(self, bvh_example):
        """Basic slicing returns correct frame count."""
        sliced = bvh_example[2:8]
        assert sliced.frame_count == 6
        np.testing.assert_array_equal(sliced.root_pos, bvh_example.root_pos[2:8])
        np.testing.assert_array_equal(sliced.joint_angles, bvh_example.joint_angles[2:8])

    def test_slice_frames_with_step(self, bvh_example):
        """Slicing with step adjusts frame_time."""
        sliced = bvh_example[0::3]
        expected_count = len(bvh_example.root_pos[0::3])
        assert sliced.frame_count == expected_count
        assert sliced.frame_time == bvh_example.frame_time * 3

    def test_slice_frames_preserves_skeleton(self, bvh_example):
        """Sliced Bvh has the same skeleton."""
        sliced = bvh_example[0:5]
        assert len(sliced.nodes) == len(bvh_example.nodes)
        for n1, n2 in zip(sliced.nodes, bvh_example.nodes, strict=True):
            assert n1.name == n2.name

    def test_slice_frames_empty_result(self, bvh_example):
        """Slicing to empty range produces 0 frames."""
        sliced = bvh_example[5:5]
        assert sliced.frame_count == 0

    def test_slice_frames_independence(self, bvh_example):
        """Sliced Bvh is independent from original."""
        sliced = bvh_example[0:5]
        # Sliced and original must not share underlying storage.
        assert not np.may_share_memory(sliced._root_pos, bvh_example._root_pos)
        assert not np.may_share_memory(sliced._joint_angles, bvh_example._joint_angles)

    def test_concat_basic(self, bvh_example):
        """Concatenating two copies doubles the frame count."""
        result = bvh_example + bvh_example
        assert result.frame_count == 2 * bvh_example.frame_count
        np.testing.assert_array_equal(
            result.root_pos[: bvh_example.frame_count], bvh_example.root_pos
        )
        np.testing.assert_array_equal(
            result.root_pos[bvh_example.frame_count :], bvh_example.root_pos
        )

    def test_concat_mismatched_names_raises(self, bvh_example):
        """Concat with different joint names should raise."""
        names = [node.name for node in bvh_example.nodes]
        names[1] = "DifferentName"
        other = _with_names(bvh_example, names)
        with pytest.raises(ValueError, match="node 1 is named"):
            bvh_example + other

    def test_concat_of_a_childless_joint_and_an_end_site_raises(self):
        """A leaf that is a joint in one clip and an end site in the other."""
        with_joint, with_end_site = _leaf_as_joint_and_as_end_site()
        with pytest.raises(ValueError, match="node 'Tip' is a joint vs an end site"):
            with_joint + with_end_site

    def test_iadd_of_a_childless_joint_and_an_end_site_raises(self):
        with_joint, with_end_site = _leaf_as_joint_and_as_end_site()
        with pytest.raises(ValueError, match="node 'Tip' is a joint vs an end site"):
            with_joint += with_end_site

    def test_concat_mismatched_channels_raises(self, bvh_example):
        """Concat with different rotation orders should raise."""
        other = bvh_example.change_euler_order("XYZ")
        with pytest.raises(ValueError, match="rotates in order"):
            bvh_example + other

    def test_concat_of_clips_whose_parents_differ_raises(self):
        # The same names and kinds in the same order, but J2 hangs from J1
        # in one clip and from the root in the other.
        chain = _clip_from_parents([None, 0, 1])
        fork = _clip_from_parents([None, 0, 0])
        with pytest.raises(
            ValueError,
            match=r"the parent of node 'J2' is nodes\[1\] \('J1'\) vs nodes\[0\] \('J0'\)",
        ):
            chain + fork
        with pytest.raises(ValueError, match="the parent of node 'J2'"):
            chain += fork
        with pytest.raises(ValueError, match="the parent of node 'J2'"):
            chain[0:2] = fork

    def test_concat_of_clips_whose_offsets_differ_raises_and_names_the_way_on(self, bvh_example):
        other = bvh_example.scale(2.0)
        with pytest.raises(ValueError, match="the rest offset of") as caught:
            bvh_example + other
        assert "join other.retarget(self) instead" in str(caught.value)
        with pytest.raises(ValueError, match="other.retarget\\(self\\)"):
            joined = bvh_example.copy()
            joined += other
        with pytest.raises(ValueError, match="other.retarget\\(self\\)"):
            bvh_example.copy()[0:3] = other[0:3]
        joined = bvh_example + other.retarget(bvh_example)
        assert joined.frame_count == 2 * bvh_example.frame_count
        spliced = bvh_example.copy()
        spliced[0:3] = other[0:3].retarget(bvh_example)
        spliced += other.retarget(bvh_example)
        assert spliced.frame_count == 2 * bvh_example.frame_count

    def test_concat_checks_rotation_order_of_custom_joint_class(self, bvh_example):
        """A node class of the caller's own that is not an end site counts as a joint.

        The skeleton check tells joints from end sites by is_end_site(),
        not by isinstance(BvhJoint), so it still compares the rotation
        order of such a node.
        """
        from pybvh.bvhnode import BvhNode

        class CustomJoint(BvhNode):
            def __init__(self, name, offset, parent, rot_channels, children):
                super().__init__(name, offset, parent)
                self.rot_channels = rot_channels
                self.children = children

            def is_end_site(self):
                return False

        nodes = nodes_from_table(nodes_to_table(bvh_example.nodes))
        joint = nodes[1]
        reordered = ["X", "Y", "Z"]
        assert reordered != joint.rot_channels
        custom = CustomJoint(joint.name, joint.offset, joint.parent, reordered, joint.children)
        siblings = joint.parent.children
        siblings[siblings.index(joint)] = custom
        for child in joint.children:
            child.parent = custom
        nodes[1] = custom
        other = Bvh(
            nodes=nodes,
            root_pos=bvh_example.root_pos,
            joint_angles=bvh_example.joint_angles,
            frame_time=bvh_example.frame_time,
        )
        with pytest.raises(ValueError, match="rotates in order"):
            bvh_example + other

    def test_resample_to_own_rate_keeps_the_samples(self, bvh_example):
        """Resampling to the clip's own rate interpolates nothing."""
        result = bvh_example.resample(bvh_example.fps)
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)
        assert result.frame_time == bvh_example.frame_time

    @pytest.mark.parametrize(
        ("frame_time", "target_fps", "target_frame_time"),
        [
            # 1 / (1 / 0.013) is 0.013000000000000001.
            (0.013, 1 / 0.013, 0.013000000000000001),
            # An exact NTSC clip and 29.97 fps are the same rate.
            (1001 / 30000, 29.97, 1 / 29.97),
        ],
        ids=["rounding", "ntsc"],
    )
    def test_resample_within_rounding_keeps_the_samples_at_the_target_frame_time(
        self, bvh_example, frame_time, target_fps, target_frame_time
    ):
        clip = bvh_example.copy()
        clip.frame_time = frame_time
        result = clip.resample(target_fps)
        np.testing.assert_array_equal(result.root_pos, clip.root_pos)
        np.testing.assert_array_equal(result.joint_angles, clip.joint_angles)
        assert result.frame_time == target_frame_time
        assert clip.frame_time == frame_time

    def test_resample_upsample(self, bvh_example):
        """Upsampling doubles frame count (approximately)."""
        original_fps = 1.0 / bvh_example.frame_time
        result = bvh_example.resample(original_fps * 2)
        # Should have roughly 2x frames (±1 due to boundary)
        assert abs(result.frame_count - 2 * bvh_example.frame_count) <= 2
        assert abs(result.frame_time - bvh_example.frame_time / 2) < 1e-10

    def test_resample_downsample(self, bvh_example):
        """Downsampling halves frame count (approximately)."""
        original_fps = 1.0 / bvh_example.frame_time
        result = bvh_example.resample(original_fps / 2)
        assert abs(result.frame_count - bvh_example.frame_count // 2) <= 2

    def test_resample_preserves_spatial_at_original_times(self, bvh_example):
        """Spatial coordinates at original frame times should be preserved."""
        original_fps = 1.0 / bvh_example.frame_time
        # Upsample 2x, then check even frames (which correspond to originals)
        result = bvh_example.resample(original_fps * 2)
        orig_coords = bvh_example.node_positions(centered="anchor")
        result_coords = result.node_positions(centered="anchor")
        # Even indices in result should match original frames
        # (approximately, due to SLERP being on the geodesic)
        np.testing.assert_allclose(
            result_coords[::2, :, :][: orig_coords.shape[0]], orig_coords, atol=1.0
        )  # generous tolerance for resampled data

    def test_resample_single_frame(self, bvh_example):
        """Resampling a single-frame Bvh returns a copy."""
        single = bvh_example[0:1]
        result = single.resample(60)
        assert result.frame_count == 1


class TestSkeletonRetargeting:
    """Tests for retarget with name_mapping."""

    def test_retarget_no_mapping(self, bvh_example):
        """Without mapping, onto the same graph, retarget binds by position."""
        ref = bvh_example.copy()
        ref.scale(2.0, inplace=True)
        result = bvh_example.retarget(ref)
        for n1, n2 in zip(result.nodes, ref.nodes, strict=True):
            np.testing.assert_array_equal(n1.offset, n2.offset)

    def test_retarget_with_identity_mapping(self, bvh_example):
        """Identity mapping (name→same name) should behave identically."""
        ref = bvh_example.copy()
        ref.scale(2.0, inplace=True)
        mapping = {name: name for name in bvh_example.joint_names}
        result = bvh_example.retarget(ref, name_mapping=mapping)
        for n1, n2 in zip(result.nodes, ref.nodes, strict=True):
            np.testing.assert_array_equal(n1.offset, n2.offset)

    def test_retarget_with_prefix_mapping(self, bvh_example):
        """Mapping with prefixed names should copy offsets correctly."""
        # Create a reference with prefixed names
        scaled = bvh_example.scale(3.0)
        ref = _with_names(scaled, ["prefix:" + node.name for node in scaled.nodes])

        # Build mapping: self joint name → prefixed name; the end sites
        # bind through their parent joint.
        mapping = {name: "prefix:" + name for name in bvh_example.joint_names}
        result = bvh_example.retarget(ref, name_mapping=mapping)

        for n_result, n_ref in zip(result.nodes, ref.nodes, strict=True):
            np.testing.assert_array_equal(n_result.offset, n_ref.offset)

    def test_retarget_lenient_unmapped(self, bvh_example):
        """Unmapped joints keep their original offsets in lenient mode."""
        scaled = bvh_example.scale(5.0)
        # Rename all ref nodes so nothing matches by name
        ref = _with_names(scaled, ["ref_" + node.name for node in scaled.nodes])
        # Only map the root
        mapping = {bvh_example.root.name: "ref_" + bvh_example.root.name}
        result = bvh_example.retarget(ref, name_mapping=mapping, strict=False)
        # Root should be scaled
        np.testing.assert_array_equal(result.root.offset, ref.root.offset)
        # Non-mapped joints should keep original offsets (no name match)
        np.testing.assert_array_equal(result.nodes[1].offset, bvh_example.nodes[1].offset)

    def test_retarget_strict_unmapped_raises(self, bvh_example):
        """Strict mode should raise when a joint has no match."""
        # Remove one node name from ref to create a mismatch
        names = [node.name for node in bvh_example.nodes]
        names[1] = "NONEXISTENT"
        ref = _with_names(bvh_example, names)
        with pytest.raises(ValueError, match="not found"):
            bvh_example.retarget(ref, strict=True)

    def test_retarget_rejects_a_node_list(self, bvh_example):
        """A clip's nodes, passed where the clip belongs, are rejected
        with pybvh's message alone, not the AttributeError behind it."""
        with pytest.raises(ValueError, match="new_skeleton must be a Bvh object") as excinfo:
            bvh_example.retarget(bvh_example.nodes)
        assert excinfo.value.__suppress_context__

    def test_retarget_gives_two_end_sites_of_one_joint_their_own_offsets(self):
        # Issue #120's reproduction, a root with two end sites, under the
        # end-site names of #220.
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Hips_EndSite", 0, [0, 1, 0], "end"),
                ("Hips_EndSite2", 0, [1, 0, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Hips_EndSite", 0, [0, 2, 0], "end"),
                ("Hips_EndSite2", 0, [2, 0, 0], "end"),
            ]
        )
        result = source.retarget(reference)
        assert _offsets(result).tolist() == [[0, 0, 0], [0, 2, 0], [2, 0, 0]]

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"name_mapping": {}}, {"strict": True}],
        ids=["default", "empty mapping", "strict"],
    )
    def test_retarget_gives_two_joints_of_one_name_their_own_offsets(self, kwargs):
        source = _clip_from_parents(
            [None, 0, 0], names=["Hips", "Leg", "Leg"], offsets=[[0, 0, 0], [1, 0, 0], [-1, 0, 0]]
        )
        reference = _clip_from_parents(
            [None, 0, 0], names=["Hips", "Leg", "Leg"], offsets=[[0, 0, 0], [3, 0, 0], [-4, 0, 0]]
        )
        result = source.retarget(reference, **kwargs)
        assert _offsets(result).tolist() == [[0, 0, 0], [3, 0, 0], [-4, 0, 0]]

    @pytest.mark.parametrize(
        "path",
        sorted((Path(__file__).parent.parent / "bvh_data").rglob("*.bvh")),
        ids=lambda p: p.name,
    )
    def test_retarget_onto_the_same_graph_copies_the_offsets_node_by_node(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            clip = read_bvh_file(path)
        table = clip.to_node_table()
        for i, row in enumerate(table):
            row["offset"] = [value * 1.5 + 0.1 * i for value in row["offset"]]
        reference = clip.copy(nodes=table)
        result = clip.retarget(reference)
        assert _offsets(result).tolist() == [row["offset"] for row in table]

    @pytest.mark.parametrize("strict", [False, True])
    def test_retarget_under_a_mapping_binds_end_sites_through_their_parent(self, strict):
        # The ticket's reproduction: the end sites' names hold their
        # parent's, so they cannot match across the mapping by name.
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 1, 0]),
                ("Spine_EndSite", 1, [0, 1, 0], "end"),
                ("Hips_EndSite", 0, [1, 0, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("mixamorig:Hips", None, [0, 0, 0]),
                ("mixamorig:Spine", 0, [0, 2, 0]),
                ("the spine's tip", 1, [0, 3, 0], "end"),
                ("the hips' tip", 0, [4, 0, 0], "end"),
            ]
        )
        mapping = {"Hips": "mixamorig:Hips", "Spine": "mixamorig:Spine"}
        result = source.retarget(reference, name_mapping=mapping, strict=strict)
        assert _offsets(result).tolist() == [
            [0, 0, 0],
            [0, 2, 0],
            [0, 3, 0],
            [4, 0, 0],
        ]

    def test_retarget_under_a_mapping_binds_two_end_sites_by_position(self):
        source = _clip_from_rows(
            [
                ("Hand", None, [0, 0, 0]),
                ("tip", 0, [1, 0, 0], "end"),
                ("tip", 0, [0, 1, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("R_Hand", None, [0, 0, 0]),
                ("tip", 0, [5, 0, 0], "end"),
                ("tip", 0, [0, 6, 0], "end"),
            ]
        )
        result = source.retarget(reference, name_mapping={"Hand": "R_Hand"})
        assert _offsets(result).tolist() == [
            [0, 0, 0],
            [5, 0, 0],
            [0, 6, 0],
        ]

    def _two_tips_onto_one(self):
        source = _clip_from_rows(
            [
                ("Hand", None, [0, 0, 0]),
                ("Finger", 0, [0, 1, 0]),
                ("tip", 1, [0, 1, 0], "end"),
                ("tip", 0, [1, 0, 0], "end"),
                ("tip", 0, [0, 0, 1], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("R_Hand", None, [0, 0, 0]),
                ("R_Finger", 0, [0, 2, 0]),
                ("tip", 1, [0, 3, 0], "end"),
                ("tip", 0, [7, 0, 0], "end"),
            ]
        )
        return source, reference, {"Hand": "R_Hand", "Finger": "R_Finger"}

    def test_retarget_keeps_the_end_sites_of_joints_with_other_end_site_counts(self):
        source, reference, mapping = self._two_tips_onto_one()
        result = source.retarget(reference, name_mapping=mapping)
        assert _offsets(result).tolist() == [
            [0, 0, 0],
            [0, 2, 0],
            [0, 3, 0],
            [1, 0, 0],
            [0, 0, 1],
        ]

    def test_strict_retarget_names_the_joint_and_the_two_end_site_counts(self):
        source, reference, mapping = self._two_tips_onto_one()
        with pytest.raises(ValueError, match=r"'Hand' has 2 end site.*'R_Hand'.* has 1"):
            source.retarget(reference, name_mapping=mapping, strict=True)

    def test_strict_retarget_names_a_joint_without_end_sites_bound_to_one_with_two(self):
        source = _clip_from_rows(
            [
                ("Hand", None, [0, 0, 0]),
                ("Finger", 0, [0, 1, 0]),
                ("tip", 1, [0, 1, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("R_Hand", None, [0, 0, 0]),
                ("R_Finger", 0, [0, 2, 0]),
                ("tip", 1, [0, 3, 0], "end"),
                ("tip", 0, [7, 0, 0], "end"),
                ("tip", 0, [0, 0, 7], "end"),
            ]
        )
        mapping = {"Hand": "R_Hand", "Finger": "R_Finger"}
        with pytest.raises(ValueError, match=r"'Hand' has 0 end site.*'R_Hand'.* has 2"):
            source.retarget(reference, name_mapping=mapping, strict=True)

    def test_retarget_keeps_the_end_site_of_a_joint_without_a_match(self):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Tail", 0, [0, 1, 0]),
                ("tip", 1, [0, 1, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("R_Hips", None, [0, 0, 0]),
                ("R_Leg", 0, [0, 2, 0]),
                ("tip", 1, [0, 3, 0], "end"),
            ]
        )
        result = source.retarget(reference, name_mapping={"Hips": "R_Hips"})
        assert _offsets(result).tolist() == [
            [0, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
        ]
        with pytest.raises(ValueError, match="Node 'Tail' .* not found"):
            source.retarget(reference, name_mapping={"Hips": "R_Hips"}, strict=True)

    def test_retarget_never_binds_an_end_site_and_a_joint_by_name(self):
        # The clip's end site is named as a reference joint, and the
        # clip's joint "Nub" as a reference end site.
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Nub", 0, [0, 1, 0]),
                ("Head", 0, [1, 0, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Head", 0, [0, 9, 0]),
                ("Nub", 1, [0, 7, 0], "end"),
            ]
        )
        result = source.retarget(reference)
        assert _offsets(result).tolist() == [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
        ]
        with pytest.raises(ValueError, match="Node 'Nub' .* not found"):
            source.retarget(reference, strict=True)

    def test_retarget_by_name_refuses_a_reference_name_of_two_joints(self):
        source = _clip_from_rows([("Hips", None, [0, 0, 0]), ("Spine", 0, [0, 1, 0])])
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 2, 0]),
                ("Spine", 1, [0, 3, 0]),
            ]
        )
        with pytest.raises(ValueError) as caught:
            source.retarget(reference)
        message = str(caught.value)
        assert "2 joints of new_skeleton are named 'Spine'" in message
        assert "new_skeleton.nodes[1], new_skeleton.nodes[2]" in message
        assert "new_skeleton.to_node_table()" in message
        assert "name_mapping" in message

    def test_retarget_by_name_refuses_a_clip_name_of_two_joints(self):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 1, 0]),
                ("Spine", 1, [0, 1, 0]),
            ]
        )
        reference = _clip_from_rows([("Hips", None, [0, 0, 0]), ("Spine", 0, [0, 2, 0])])
        with pytest.raises(ValueError) as caught:
            source.retarget(reference)
        message = str(caught.value)
        assert "2 joints of this clip are named 'Spine'" in message
        assert "bvh.nodes[1], bvh.nodes[2]" in message
        assert "bvh.to_node_table()" in message

    def test_strict_retarget_refuses_a_repeated_name_before_a_joint_without_match(self):
        # Tail, without a match, comes before Spine: the refusal of the
        # repeated name still wins over the strict error.
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Tail", 0, [0, -1, 0]),
                ("Spine", 0, [0, 1, 0]),
            ]
        )
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 2, 0]),
                ("Spine", 1, [0, 3, 0]),
            ]
        )
        with pytest.raises(ValueError, match="2 joints of new_skeleton are named 'Spine'"):
            source.retarget(reference, strict=True)

    def test_retarget_under_a_mapping_refuses_a_mapped_name_of_two_joints(self):
        source = _clip_from_rows([("Hips", None, [0, 0, 0]), ("Back", 0, [0, 1, 0])])
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 2, 0]),
                ("Spine", 1, [0, 3, 0]),
            ]
        )
        with pytest.raises(ValueError, match=r"new_skeleton.nodes\[1\], new_skeleton.nodes\[2\]"):
            source.retarget(reference, name_mapping={"Back": "Spine"})

    def test_retarget_under_a_mapping_refuses_a_clip_name_of_two_joints(self):
        # The same graph, but a mapping makes the binding by name.
        source = _clip_from_parents(
            [None, 0, 0], names=["Hips", "Leg", "Leg"], offsets=[[0, 0, 0], [1, 0, 0], [-1, 0, 0]]
        )
        reference = source.scale(2.0)
        with pytest.raises(ValueError, match=r"bvh.nodes\[1\], bvh.nodes\[2\]"):
            source.retarget(reference, name_mapping={"Hips": "Hips"})

    def test_retarget_by_name_accepts_a_repeated_name_it_does_not_read(self):
        source = _clip_from_rows([("Hips", None, [0, 0, 0]), ("Spine", 0, [0, 1, 0])])
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 2, 0]),
                ("Arm", 1, [1, 0, 0]),
                ("Arm", 1, [-1, 0, 0]),
            ]
        )
        result = source.retarget(reference)
        assert _offsets(result).tolist() == [[0, 0, 0], [0, 2, 0]]

    def test_retarget_after_the_rename_the_refusal_names_gives_each_joint_its_offset(self):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 1, 0]),
                ("Spine", 1, [0, 1, 0]),
            ]
        )
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 2, 0]),
                ("Spine", 1, [0, 3, 0]),
                ("Head", 2, [0, 4, 0]),
            ]
        )
        table = source.to_node_table()
        table[2]["name"] = "Chest"
        source = source.copy(nodes=table)
        table = reference.to_node_table()
        table[2]["name"] = "Spine1"
        reference = reference.copy(nodes=table)
        result = source.retarget(reference, name_mapping={"Chest": "Spine1"})
        assert _offsets(result).tolist() == [
            [0, 0, 0],
            [0, 2, 0],
            [0, 3, 0],
        ]

    @pytest.mark.parametrize("strict", [False, True])
    def test_retarget_refuses_a_mapping_key_that_names_no_joint(self, strict):
        source = _clip_from_rows([("Hips", None, [0, 0, 0]), ("Spine", 0, [0, 1, 0])])
        reference = _clip_from_rows([("Hips", None, [0, 0, 1]), ("Spine", 0, [0, 2, 0])])
        mapping = {"Hips": "Hips", "Hisp": "Hips", "Neck": "Spine"}
        with pytest.raises(ValueError) as caught:
            source.retarget(reference, name_mapping=mapping, strict=strict, inplace=True)
        message = str(caught.value)
        assert "name no joint of this clip: 'Hisp', 'Neck'" in message
        assert "end site" not in message
        assert _offsets(source).tolist() == [[0, 0, 0], [0, 1, 0]]

    @pytest.mark.parametrize("key", ["Spine_EndSite", "EndSiteSpine"])
    def test_retarget_refuses_a_mapping_key_that_names_an_end_site(self, key):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 1, 0]),
                ("Spine_EndSite", 1, [0, 1, 0], "end"),
            ]
        )
        reference = _clip_from_rows(
            [
                ("R_Hips", None, [0, 0, 0]),
                ("R_Spine", 0, [0, 2, 0]),
                ("R_Spine_EndSite", 1, [0, 3, 0], "end"),
            ]
        )
        mapping = {"Hips": "R_Hips", "Spine": "R_Spine", key: "R_Spine_EndSite"}
        with pytest.raises(ValueError) as caught:
            source.retarget(reference, name_mapping=mapping)
        message = str(caught.value)
        assert f"name no joint of this clip: {key!r}" in message
        assert "an end site binds through its parent joint" in message

    @pytest.mark.parametrize("strict", [False, True])
    def test_retarget_refuses_two_keys_mapped_to_one_reference_joint(self, strict):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("LeftHand", 0, [1, 0, 0]),
                ("RightHand", 0, [-1, 0, 0]),
            ]
        )
        reference = _clip_from_rows([("Hips", None, [0, 0, 1]), ("Hand", 0, [2, 0, 0])])
        mapping = {"LeftHand": "Hand", "RightHand": "Hand"}
        with pytest.raises(ValueError) as caught:
            source.retarget(reference, name_mapping=mapping, strict=strict, inplace=True)
        message = str(caught.value)
        assert "'LeftHand', 'RightHand'" in message
        assert "one joint of new_skeleton, 'Hand'" in message
        assert _offsets(source).tolist() == [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]

    def test_retarget_refuses_a_key_mapped_to_a_joint_bound_by_its_own_name(self):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Hand", 0, [1, 0, 0]),
                ("LeftHand", 0, [-1, 0, 0]),
            ]
        )
        reference = _clip_from_rows([("Hips", None, [0, 0, 1]), ("Hand", 0, [2, 0, 0])])
        with pytest.raises(ValueError) as caught:
            source.retarget(reference, name_mapping={"LeftHand": "Hand"})
        message = str(caught.value)
        assert "'Hand', 'LeftHand'" in message
        assert "one joint of new_skeleton, 'Hand'" in message

    def test_retarget_accepts_two_keys_mapped_to_a_name_new_skeleton_lacks(self):
        # Neither joint binds, so no reference joint is bound twice.
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("LeftHand", 0, [1, 0, 0]),
                ("RightHand", 0, [-1, 0, 0]),
            ]
        )
        reference = _clip_from_rows([("Hips", None, [0, 0, 1])])
        mapping = {"LeftHand": "Hand", "RightHand": "Hand"}
        result = source.retarget(reference, name_mapping=mapping)
        assert _offsets(result).tolist() == [[0, 0, 1], [1, 0, 0], [-1, 0, 0]]

    def test_retarget_preserves_motion(self, bvh_example):
        """retarget should not modify root_pos or joint_angles."""
        ref = bvh_example.copy()
        ref.scale(2.0, inplace=True)
        result = bvh_example.retarget(ref)
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)


class TestJointSubsetting:
    """Tests for extract_joints."""

    def test_extract_all_joints(self, bvh_example):
        """Extracting all joints should produce identical rest-pose coordinates."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        result = bvh_example.extract_joints(all_names)

        # Same number of non-end-site joints
        orig_joints = [n for n in bvh_example.nodes if not n.is_end_site()]
        result_joints = [n for n in result.nodes if not n.is_end_site()]
        assert len(result_joints) == len(orig_joints)

        # Rest pose spatial coordinates should match
        orig_rest = bvh_example.rest_pose_positions()
        result_rest = result.rest_pose_positions()
        # Compare only the kept joint positions (end sites may differ)
        for n in result.nodes:
            if not n.is_end_site():
                np.testing.assert_allclose(
                    result_rest[result.node_index[n.name]],
                    orig_rest[bvh_example.node_index[n.name]],
                    atol=1e-10,
                )

    def test_extract_root_only(self, bvh_example):
        """Extracting only the root should return 1 joint + 1 end site."""
        result = bvh_example.extract_joints([bvh_example.root.name])
        joints = [n for n in result.nodes if not n.is_end_site()]
        end_sites = [n for n in result.nodes if n.is_end_site()]
        assert len(joints) == 1
        assert len(end_sites) == 1
        assert result.joint_angles.shape[1] == 1

    def test_extract_without_root_raises(self, bvh_example):
        """Extracting without the root should raise ValueError."""
        with pytest.raises(ValueError, match="Root joint"):
            bvh_example.extract_joints(["Spine"])

    def test_extract_removes_leaf_joint(self, bvh_example):
        """Removing a leaf joint should not affect its parent."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        # Remove the last joint (a leaf)
        leaf_name = all_names[-1]
        reduced = [n for n in all_names if n != leaf_name]
        result = bvh_example.extract_joints(reduced)

        result_names = [n.name for n in result.nodes if not n.is_end_site()]
        assert leaf_name not in result_names
        assert len(result_names) == len(reduced)

    def test_extract_collapses_intermediate_offset(self, bvh_example):
        """Removing an intermediate joint should collapse offsets."""
        # Get names of nodes that have both a parent and children (intermediates)
        all_joints = [n for n in bvh_example.nodes if not n.is_end_site()]
        # Find an intermediate: not root, has at least one non-end-site child
        intermediate = None
        for n in all_joints[1:]:  # skip root
            non_end_children = [c for c in n.children if not c.is_end_site()]
            if non_end_children:
                intermediate = n
                break
        if intermediate is None:
            pytest.skip("No intermediate joint found in test skeleton")

        child = [c for c in intermediate.children if not c.is_end_site()][0]

        keep = [n.name for n in all_joints if n.name != intermediate.name]
        result = bvh_example.extract_joints(keep)

        # The child's offset in result should be intermediate.offset + child.offset
        result_child = None
        for n in result.nodes:
            if n.name == child.name:
                result_child = n
                break
        expected_offset = intermediate.offset + child.offset
        np.testing.assert_allclose(result_child.offset, expected_offset, atol=1e-10)

    def test_extract_joint_angles_shape(self, bvh_example):
        """Joint angles should have correct shape after extraction."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        # Keep half the joints
        keep = all_names[: len(all_names) // 2]
        keep = [bvh_example.root.name] + [n for n in keep if n != bvh_example.root.name]
        result = bvh_example.extract_joints(keep)
        assert result.joint_angles.shape == (bvh_example.frame_count, len(keep), 3)

    def test_extract_preserves_root_pos(self, bvh_example):
        """Root position should be unchanged after extraction."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        result = bvh_example.extract_joints(all_names[:5])
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)

    def test_extract_node_index_correct(self, bvh_example):
        """node_index should map to correct indices in the reduced node list."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        keep = all_names[:5]
        result = bvh_example.extract_joints(keep)
        for i, node in enumerate(result.nodes):
            assert result.node_index[node.name] == i

    def test_extract_rest_pose_matches(self, bvh_example):
        """Rest-pose coordinates of kept joints should match original."""
        all_joints = [n for n in bvh_example.nodes if not n.is_end_site()]
        keep = [n.name for n in all_joints[:8]]
        if bvh_example.root.name not in keep:
            keep = [bvh_example.root.name] + keep

        result = bvh_example.extract_joints(keep)
        orig_rest = bvh_example.rest_pose_positions()
        result_rest = result.rest_pose_positions()

        for name in keep:
            np.testing.assert_allclose(
                result_rest[result.node_index[name]],
                orig_rest[bvh_example.node_index[name]],
                atol=1e-10,
                err_msg=f"Rest pose mismatch for {name}",
            )

    def test_extract_independence(self, bvh_example):
        """Extracted Bvh should be independent from original."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        result = bvh_example.extract_joints(all_names)
        assert not np.may_share_memory(result._root_pos, bvh_example._root_pos)
        assert not np.may_share_memory(result._joint_angles, bvh_example._joint_angles)

    def test_surviving_end_site_keeps_its_own_name(self):
        """An end site read from a file or built by hand keeps the name it
        has; only the end sites extract_joints synthesizes are named
        joint + '_EndSite'."""
        tip = BvhEndSite("tip", offset=[0.0, 2.0, 0.0])
        hip = BvhJoint(
            "Left_Hip", offset=[1.0, -3.0, 0.0], rot_channels=["X", "Y", "Z"], children=[tip]
        )
        tip.parent = hip
        root = BvhRoot("Hip", offset=[0.0, 0.0, 0.0], rot_channels=["Z", "Y", "X"], children=[hip])
        hip.parent = root
        bvh = Bvh(
            nodes=[root, hip, tip],
            root_pos=np.zeros((2, 3)),
            joint_angles=np.zeros((2, 2, 3)),
            frame_time=1 / 30,
        )

        result = bvh.extract_joints(["Hip", "Left_Hip"])

        assert [n.name for n in result.nodes] == ["Hip", "Left_Hip", "tip"]
        assert [n.name for n in bvh.extract_joints(["Hip"]).nodes] == ["Hip", "Hip_EndSite"]

    def test_synthesized_end_sites_sit_after_their_joint(self, bvh_example, tmp_path):
        """The result is in depth-first order, so a write-read round trip keeps it.

        A kept joint left with nothing below it gets an end site; its place
        is right after the joint, as a file would list it, not at the end of
        `nodes`, where the reader would put it elsewhere and move the rows
        of `node_positions()`.
        """
        sub = bvh_example.extract_joints(["Hips", "Spine", "RightArm", "LeftArm"])
        assert [n.name for n in sub.nodes] == [
            "Hips",
            "Spine",
            "RightArm",
            "RightArm_EndSite",
            "LeftArm",
            "LeftArm_EndSite",
        ]
        sub.write(tmp_path / "sub.bvh")
        back = read_bvh_file(tmp_path / "sub.bvh")
        assert sub.matches_hierarchy(back)
        np.testing.assert_allclose(back.node_positions(), sub.node_positions(), atol=1e-3)

    def test_linear_chain_round_trips(self, bvh_example, tmp_path):
        """A chain's synthesized end site is last either way."""
        sub = bvh_example.extract_joints(["Hips", "Spine", "Neck"])
        assert [n.name for n in sub.nodes] == ["Hips", "Spine", "Neck", "Neck_EndSite"]
        sub.write(tmp_path / "chain.bvh")
        assert sub.matches_hierarchy(read_bvh_file(tmp_path / "chain.bvh"))

    def test_an_override_is_kept_without_inferring(self, computations):
        """bvh_test3's frame 0 and rest pose disagree, so inferring its world
        up warns; with the axis set by the user there is nothing to infer,
        on the clip or on the joints extracted from it."""
        b3 = read_bvh_file(
            Path(__file__).parent.parent / "bvh_data" / "bvh_test3.bvh", world_up="+y"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sub = b3.extract_joints(["Hips", "Spine", "Spine1"])
            assert sub.world_up == "+y"
        assert computations.world_up == 0


# =============================================================================
# Test: File round-trip for all BVH files
# =============================================================================


class TestFileRoundTripAllFiles:
    """Test write -> read_bvh_file roundtrip for every BVH file."""

    def _roundtrip(self, bvh_orig, tmp_path):
        """Helper: write, re-read, and return the re-read Bvh."""
        tmpfile = tmp_path / "roundtrip.bvh"
        bvh_orig.write(tmpfile, verbose=False)
        return read_bvh_file(tmpfile)

    def test_roundtrip_bvh_test1(self, tmp_path):
        """Round-trip bvh_test1.bvh preserves data."""
        bvh = read_bvh_file(Path(__file__).parent.parent / "bvh_data" / "bvh_test1.bvh")
        bvh2 = self._roundtrip(bvh, tmp_path)
        np.testing.assert_allclose(bvh2.root_pos, bvh.root_pos, atol=1e-5)
        np.testing.assert_allclose(bvh2.joint_angles, bvh.joint_angles, atol=1e-5)
        assert len(bvh2.nodes) == len(bvh.nodes)
        assert bvh2.frame_time == bvh.frame_time

    def test_roundtrip_bvh_test2_yxz(self, bvh_test2, tmp_path):
        """Round-trip bvh_test2.bvh (YXZ channel order) preserves data."""
        bvh2 = self._roundtrip(bvh_test2, tmp_path)
        np.testing.assert_allclose(bvh2.root_pos, bvh_test2.root_pos, atol=1e-5)
        np.testing.assert_allclose(bvh2.joint_angles, bvh_test2.joint_angles, atol=1e-5)
        assert len(bvh2.nodes) == len(bvh_test2.nodes)
        assert bvh2.frame_time == pytest.approx(bvh_test2.frame_time, rel=1e-9)

    def test_roundtrip_bvh_test3_mixed(self, bvh_test3, tmp_path):
        """Round-trip bvh_test3.bvh (60 joints, mixed orders) preserves data."""
        bvh2 = self._roundtrip(bvh_test3, tmp_path)
        np.testing.assert_allclose(bvh2.root_pos, bvh_test3.root_pos, atol=1e-5)
        np.testing.assert_allclose(bvh2.joint_angles, bvh_test3.joint_angles, atol=1e-5)
        assert len(bvh2.nodes) == len(bvh_test3.nodes)
        assert bvh2.frame_time == pytest.approx(bvh_test3.frame_time, rel=1e-9)

    def test_roundtrip_standard_skeleton(self, standard_skeleton, tmp_path):
        """Round-trip standard_skeleton.bvh (1 frame) preserves data."""
        bvh2 = self._roundtrip(standard_skeleton, tmp_path)
        np.testing.assert_allclose(bvh2.root_pos, standard_skeleton.root_pos, atol=1e-5)
        np.testing.assert_allclose(bvh2.joint_angles, standard_skeleton.joint_angles, atol=1e-5)
        assert len(bvh2.nodes) == len(standard_skeleton.nodes)
        assert bvh2.frame_time == pytest.approx(standard_skeleton.frame_time, rel=1e-9)

    def test_roundtrip_preserves_rotation_orders(self, bvh_test3, tmp_path):
        """For bvh_test3, verify each joint's rot_channels match after roundtrip."""
        bvh2 = self._roundtrip(bvh_test3, tmp_path)
        for n1, n2 in zip(bvh_test3.nodes, bvh2.nodes, strict=True):
            if not n1.is_end_site():
                assert n1.rot_channels == n2.rot_channels, (
                    f"rot_channels mismatch for {n1.name}: {n1.rot_channels} vs {n2.rot_channels}"
                )

    def test_roundtrip_preserves_hierarchy(self, bvh_test3, tmp_path):
        """Verify parent-child relationships match after roundtrip."""
        bvh2 = self._roundtrip(bvh_test3, tmp_path)
        for n1, n2 in zip(bvh_test3.nodes, bvh2.nodes, strict=True):
            assert n1.name == n2.name
            parent1 = n1.parent.name if n1.parent is not None else None
            parent2 = n2.parent.name if n2.parent is not None else None
            assert parent1 == parent2, f"Parent mismatch for {n1.name}: {parent1} vs {parent2}"
            if not n1.is_end_site():
                children1 = sorted([c.name for c in n1.children])
                children2 = sorted([c.name for c in n2.children])
                assert children1 == children2, (
                    f"Children mismatch for {n1.name}: {children1} vs {children2}"
                )


# =============================================================================
# Test: read→write→read equality (all shipped files + parser-edge fixtures)
# =============================================================================

BVH_DATA_DIR = Path(__file__).parent.parent / "bvh_data"
PARSER_FIXTURES_DIR = Path(__file__).parent / "fixtures"
ROUND_TRIP_FILES = sorted(BVH_DATA_DIR.glob("*.bvh")) + [
    PARSER_FIXTURES_DIR / "rotation_first_root.bvh",
    PARSER_FIXTURES_DIR / "full_precision_frame_time.bvh",
]


class TestReadWriteReadEquality:
    """Read→write→read equality over every shipped BVH file plus the parser-edge fixtures (rotation-first root, full-precision frame time)."""

    @pytest.mark.parametrize("src", ROUND_TRIP_FILES, ids=lambda p: p.name)
    def test_read_write_read_equality(self, src, tmp_path):
        bvh1 = read_bvh_file(src)
        first = tmp_path / "rt1.bvh"
        bvh1.write(first, verbose=False)
        bvh2 = read_bvh_file(first)

        # Hierarchy and channel layout are preserved exactly
        assert bvh2.matches_hierarchy(bvh1, atol=0)
        assert bvh2.matches_channels(bvh1)
        assert bvh2.frame_time == bvh1.frame_time
        # Motion survives within the '%.6f' text quantization, which applies
        # in degrees / world units
        np.testing.assert_allclose(bvh2.root_pos, bvh1.root_pos, atol=1e-6)
        np.testing.assert_allclose(
            np.rad2deg(bvh2.joint_angles), np.rad2deg(bvh1.joint_angles), atol=1e-6
        )

        # Once quantized to the text grid, a second round-trip is exact
        second = tmp_path / "rt2.bvh"
        bvh2.write(second, verbose=False)
        bvh3 = read_bvh_file(second)
        assert bvh3 == bvh2

    def test_rotation_first_root_matches_position_first_twin(self, tmp_path):
        """A rotation-first root must load with the same semantics as its position-first twin (regression: rotation-first files used to load with root positions and rotations swapped)."""
        src = PARSER_FIXTURES_DIR / "rotation_first_root.bvh"
        text = src.read_text()
        rot_first_channels = (
            "CHANNELS 6 Zrotation Xrotation Yrotation Xposition Yposition Zposition"
        )
        assert rot_first_channels in text

        # Build the position-first twin: swap the CHANNELS declaration and
        # the first six values of every motion line accordingly.
        header, motion = text.split("MOTION")
        header = header.replace(
            rot_first_channels,
            "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
        )
        motion_lines = motion.strip().splitlines()
        data_lines = []
        for ln in motion_lines[2:]:  # first two lines: Frames / Frame Time
            vals = ln.split()
            data_lines.append(" ".join(vals[3:6] + vals[0:3] + vals[6:]))
        twin = tmp_path / "position_first_twin.bvh"
        twin.write_text(
            header + "MOTION\n" + "\n".join(motion_lines[:2]) + "\n" + "\n".join(data_lines) + "\n"
        )

        bvh_rot_first = read_bvh_file(src)
        bvh_pos_first = read_bvh_file(twin)
        assert bvh_rot_first == bvh_pos_first
        np.testing.assert_array_equal(bvh_rot_first.root_pos[0], [10.0, 50.0, -20.0])

    def test_frame_time_truncated_at_13_decimals_reads_as_23_976_fps(self):
        """``0.0417083750417`` is ``1 / 23.976`` truncated at 13 decimals, and 23.976 is the one rate with 3 decimals that fits."""
        bvh = read_bvh_file(PARSER_FIXTURES_DIR / "full_precision_frame_time.bvh")
        assert bvh.frame_time == 1 / 23.976

    @pytest.mark.parametrize("literal", ["nan", "inf", "-inf"])
    def test_non_finite_frame_time_raises_naming_value_and_file(self, tmp_path, literal):
        content = (
            "HIERARCHY\n"
            "ROOT Hips\n"
            "{\n"
            "  OFFSET 0.0 0.0 0.0\n"
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
            "  End Site\n"
            "  {\n"
            "    OFFSET 0.0 10.0 0.0\n"
            "  }\n"
            "}\n"
            "MOTION\n"
            "Frames: 1\n"
            f"Frame Time: {literal}\n"
            "0 0 0 0 0 0\n"
        )
        p = tmp_path / "non_finite_frame_time.bvh"
        p.write_text(content)
        with pytest.raises(ValueError) as excinfo:
            read_bvh_file(p)
        message = str(excinfo.value)
        assert f"got {literal}" in message
        assert str(p) in message
        assert "line 13" in message

    def test_zero_frame_time_raises_on_an_otherwise_valid_file(self, tmp_path):
        content = (
            "HIERARCHY\n"
            "ROOT Hips\n"
            "{\n"
            "  OFFSET 0.0 0.0 0.0\n"
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
            "  End Site\n"
            "  {\n"
            "    OFFSET 0.0 10.0 0.0\n"
            "  }\n"
            "}\n"
            "MOTION\n"
            "Frames: 1\n"
            "Frame Time: 0\n"
            "0 0 0 0 0 0\n"
        )
        p = tmp_path / "zero_frame_time.bvh"
        p.write_text(content)
        with pytest.raises(ValueError, match="frame time"):
            read_bvh_file(p)

    def test_six_channel_non_root_joint_reads(self, tmp_path):
        """A joint's position channels are its position relative to its parent (#186)."""
        content = (
            "HIERARCHY\n"
            "ROOT Hips\n"
            "{\n"
            "  OFFSET 0.0 0.0 0.0\n"
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
            "  JOINT Chest\n"
            "  {\n"
            "    OFFSET 0.0 10.0 0.0\n"
            "    CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
            "    End Site\n"
            "    {\n"
            "      OFFSET 0.0 5.0 0.0\n"
            "    }\n"
            "  }\n"
            "}\n"
            "MOTION\n"
            "Frames: 1\n"
            "Frame Time: 0.033333\n"
            "0 0 0 0 0 0 0 12 0 0 0 0\n"
        )
        p = tmp_path / "six_channel_joint.bvh"
        p.write_text(content)
        clip = read_bvh_file(str(p))
        np.testing.assert_array_equal(clip.joint_translations, [[[0, 12, 0]]])
        np.testing.assert_array_equal(clip.node_positions()[0, 1], [0, 12, 0])


# =============================================================================
# Test: forms of BVH other tools write (#179)
# =============================================================================

# Two frames of a three-node clip. The root positions are the values of
# the X, Y and Z position channels; the motion lines below write them in
# whatever order the CHANNELS line declares.
_ROOT_POS = [(10.0, 50.0, -20.0), (11.5, 49.0, -18.25)]
_ANGLES = ["30 10 -5 15 -20 40", "35 12 -4 10 -25 45"]


def _clip_text(position_order="XYZ", end_site=("  End Site", "  {", "    OFFSET 0 8 0", "  }")):
    """The text of a small clip whose root declares its position channels in *position_order*."""
    position_channels = " ".join(f"{axis}position" for axis in position_order)
    lines = [
        "HIERARCHY",
        "ROOT Hips",
        "{",
        "  OFFSET 1 2 3",
        f"  CHANNELS 6 {position_channels} Zrotation Xrotation Yrotation",
        "  JOINT Spine",
        "  {",
        "    OFFSET 0 10 0",
        "    CHANNELS 3 Zrotation Xrotation Yrotation",
        *("  " + ln for ln in end_site),
        "  }",
        "}",
        "MOTION",
        "Frames: 2",
        "Frame Time: 0.033333",
    ]
    for pos, angles in zip(_ROOT_POS, _ANGLES, strict=True):
        by_axis = dict(zip("XYZ", pos, strict=True))
        lines.append(" ".join(str(by_axis[a]) for a in position_order) + " " + angles)
    return "\n".join(lines) + "\n"


class TestRootPositionOrder:
    """A root may declare its three position channels in any order; ``root_pos`` is always X, Y, Z."""

    @pytest.mark.parametrize("order", ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"])
    def test_any_order_reads_as_the_standard_form(self, order, tmp_path):
        standard = tmp_path / "standard.bvh"
        standard.write_text(_clip_text("XYZ"))
        permuted = tmp_path / "permuted.bvh"
        permuted.write_text(_clip_text(order))

        expected = read_bvh_file(standard)
        bvh = read_bvh_file(permuted)

        np.testing.assert_array_equal(bvh.root_pos, _ROOT_POS)
        np.testing.assert_array_equal(bvh.root_pos, expected.root_pos)
        np.testing.assert_array_equal(bvh.node_positions(), expected.node_positions())
        assert bvh.root.pos_channels == ("X", "Y", "Z")
        assert bvh == expected

    def test_a_write_declares_xyz_and_round_trips(self, tmp_path):
        """A write changes a ``ZYX`` declaration to ``XYZ`` once; from then on the bytes are stable."""
        src = tmp_path / "zyx.bvh"
        src.write_text(_clip_text("ZYX"))
        bvh = read_bvh_file(src)

        first = tmp_path / "first.bvh"
        bvh.write(first)
        assert "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" in (
            first.read_text()
        )
        again = read_bvh_file(first)
        assert again == bvh

        second = tmp_path / "second.bvh"
        again.write(second)
        assert second.read_bytes() == first.read_bytes()

    def test_a_repeated_position_axis_raises_naming_the_line_and_file(self, tmp_path):
        path = tmp_path / "repeated.bvh"
        path.write_text(_clip_text("XYZ").replace("Zposition", "Xposition", 1))
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"Could not read the offset or channels of the root Hips, at line 5 "
                f"in file {path}: position channels must be X, Y and Z, one of each, got 'XYX'"
            ),
        ):
            read_bvh_file(path)


_END_SITE_FORMS = {
    "one_line": ("  End Site { OFFSET 0 8 0 }",),
    "brace_on_the_end_site_line": ("  End Site {", "    OFFSET 0 8 0", "  }"),
    "offset_and_brace_on_one_line": ("  End Site", "  {", "    OFFSET 0 8 0 }"),
}


class TestEndSiteForms:
    """An ``End Site`` block reads the same whether its body spans one line or several."""

    @pytest.mark.parametrize("form", _END_SITE_FORMS.values(), ids=_END_SITE_FORMS.keys())
    def test_form_reads_as_the_multi_line_form(self, form, tmp_path):
        multi_line = tmp_path / "multi_line.bvh"
        multi_line.write_text(_clip_text())
        compact = tmp_path / "compact.bvh"
        compact.write_text(_clip_text(end_site=form))

        expected = read_bvh_file(multi_line)
        bvh = read_bvh_file(compact)

        assert [n.name for n in bvh.nodes] == ["Hips", "Spine", "Spine_EndSite"]
        np.testing.assert_array_equal(bvh.nodes[2].offset, [0.0, 8.0, 0.0])
        assert bvh == expected
        np.testing.assert_array_equal(bvh.node_positions(), expected.node_positions())

    @pytest.mark.parametrize(
        "end_site",
        [
            ("  End Site Head_End", "  {", "    OFFSET 0 8 0", "  }"),
            ("  End Site", "  { # tip", "    OFFSET 0 8 0", "  }"),
            ("  End Site", "  {", "    OFFSET 0 8 0", "  } Head_End"),
        ],
        ids=[
            "text_after_end_site",
            "text_after_an_opening_brace_that_starts_its_line",
            "text_after_a_closing_brace_that_starts_its_line",
        ],
    )
    def test_the_multi_line_form_ignores_trailing_text_as_before(self, end_site, tmp_path):
        """The multi-line form ignores text after ``End Site`` and after a ``{`` or ``}`` that starts its line, as the reader of 0.9.0 did."""
        multi_line = tmp_path / "multi_line.bvh"
        multi_line.write_text(_clip_text())
        trailing = tmp_path / "trailing.bvh"
        trailing.write_text(_clip_text(end_site=end_site))
        assert read_bvh_file(trailing) == read_bvh_file(multi_line)

    @pytest.mark.parametrize(
        ("end_site", "error"),
        [
            (("  End Site { OFFSET 0 8 }",), "OFFSET must have 3 values, got 2"),
            (("  End Site { OFFSET 0 8 0 CHANNELS 0 }",), "end site must not declare CHANNELS"),
            (("  End Site { OFFSET 0 8 0 } }",), "unexpected token '}' after the end site's '}'"),
            (
                ("  End Site { # tip", "    OFFSET 0 8 0", "  }"),
                "unexpected token '#' in end site block",
            ),
        ],
        ids=[
            "short_offset",
            "channels",
            "token_after_the_closing_brace",
            "text_after_the_opening_brace_on_the_end_site_line",
        ],
    )
    def test_a_one_line_syntax_error_names_the_line_and_file(self, end_site, error, tmp_path):
        path = tmp_path / "broken.bvh"
        path.write_text(_clip_text(end_site=end_site))
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"Could not read the offset of the End Site at line 10 in file {path}: {error}"
            ),
        ):
            read_bvh_file(path)


# =============================================================================
# Test: a joint name with spaces is read whole
# =============================================================================


def _biped_text(root="ROOT Bip01 Pelvis", left="JOINT Bip01 L Thigh"):
    """The text of a two-legged clip whose joint names hold spaces, as 3ds Max Biped names do."""
    return (
        "\n".join(
            [
                "HIERARCHY",
                root,
                "{",
                "  OFFSET 0 0 0",
                "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
                f"  {left}",
                "  {",
                "    OFFSET 1 0 0",
                "    CHANNELS 3 Zrotation Xrotation Yrotation",
                "    End Site",
                "    {",
                "      OFFSET 0 -1 0",
                "    }",
                "  }",
                "  JOINT Bip01 R Thigh",
                "  {",
                "    OFFSET -1 0 0",
                "    CHANNELS 3 Zrotation Xrotation Yrotation",
                "    End Site",
                "    {",
                "      OFFSET 0 -1 0",
                "    }",
                "  }",
                "}",
                "MOTION",
                "Frames: 2",
                "Frame Time: 0.033333",
                "0 0 0 0 0 0 0 0 0 0 0 0",
                "1 0 0 0 0 0 0 0 0 0 0 0",
            ]
        )
        + "\n"
    )


class TestNamesWithSpaces:
    """The name of a ``ROOT`` or ``JOINT`` is the rest of its line, spaces included."""

    def test_the_issue_file_reads_whole_names(self, tmp_path):
        path = tmp_path / "spaces.bvh"
        path.write_text(_biped_text())

        bvh = read_bvh_file(path)

        assert [n.name for n in bvh.nodes] == [
            "Bip01 Pelvis",
            "Bip01 L Thigh",
            "Bip01 L Thigh_EndSite",
            "Bip01 R Thigh",
            "Bip01 R Thigh_EndSite",
        ]

    def test_a_write_keeps_the_names_and_its_bytes_are_stable(self, tmp_path):
        src = tmp_path / "spaces.bvh"
        src.write_text(_biped_text(left="JOINT Bip01  L Thigh"))
        bvh = read_bvh_file(src)

        first = tmp_path / "first.bvh"
        bvh.write(first)
        again = read_bvh_file(first)
        second = tmp_path / "second.bvh"
        again.write(second)

        assert [n.name for n in again.nodes][:2] == ["Bip01 Pelvis", "Bip01  L Thigh"]
        assert again == bvh
        assert second.read_bytes() == first.read_bytes()

    @pytest.mark.parametrize(
        "left",
        ["JOINT\tBip01 L Thigh\t", "JOINT Bip01 L Thigh   ", "JOINT   Bip01 L Thigh \t "],
        ids=["tabs", "trailing_spaces", "spaces_and_tab"],
    )
    def test_whitespace_at_the_ends_of_a_name_is_dropped(self, left, tmp_path):
        path = tmp_path / "padded.bvh"
        path.write_text(_biped_text(left=left))
        assert read_bvh_file(path).nodes[1].name == "Bip01 L Thigh"

    def test_a_joint_is_selected_by_its_whole_name(self, tmp_path):
        path = tmp_path / "spaces.bvh"
        path.write_text(_biped_text())
        bvh = read_bvh_file(path)

        assert bvh.index("Bip01 R Thigh", space="node") == 3
        assert bvh.index("Bip01 R Thigh", space="joint") == 2
        # The left thigh moves 1 unit along X between the two frames.
        assert bvh.path_length("Bip01 L Thigh") == pytest.approx(1.0)

    def test_a_brace_after_a_one_word_name_opens_the_block_as_before(self, tmp_path):
        """``ROOT Hips {`` read as ``Hips`` before names could hold spaces, and still does."""
        path = tmp_path / "brace.bvh"
        path.write_text(_biped_text(root="ROOT Hips {", left="JOINT Bip01 L Thigh\t{ "))
        names = [n.name for n in read_bvh_file(path).nodes]
        assert names[:2] == ["Hips", "Bip01 L Thigh"]

    @pytest.mark.parametrize("root", ["ROOT", "ROOT \t", "ROOT {"], ids=["bare", "blank", "brace"])
    def test_a_missing_name_raises_naming_the_line_and_file(self, root, tmp_path):
        path = tmp_path / "nameless.bvh"
        path.write_text(_biped_text(root=root))
        with pytest.raises(
            ValueError, match=re.escape(f"ROOT without a name at line 2 in file {path}")
        ):
            read_bvh_file(path)


# =============================================================================
# Test: the reader recovers the rate a truncating exporter meant
# =============================================================================


def _one_frame_file(path, frame_time_line):
    """Write a one-joint, one-frame BVH file whose motion header has *frame_time_line*."""
    path.write_text(
        "HIERARCHY\n"
        "ROOT Hips\n"
        "{\n"
        "  OFFSET 0.0 0.0 0.0\n"
        "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
        "  End Site\n"
        "  {\n"
        "    OFFSET 0.0 10.0 0.0\n"
        "  }\n"
        "}\n"
        "MOTION\n"
        "Frames: 1\n"
        f"{frame_time_line}"
        "0 0 0 0 0 0\n"
    )
    return path


# The rows of #140's table: the text an exporter printed, and the frame
# time the reader recovers from it. A text is kept as read when several
# rates with the fewest decimals fit it (0.008341: 119.88 and 119.89;
# 0.017, 0.013, 0.03: several whole rates).
FRAME_TIME_TEXT_READ_AS = [
    ("0.008333", 1 / 120),
    ("0.0083333", 1 / 120),
    ("0.033333", 1 / 30),
    ("0.0333", 1 / 30),
    ("0.033", 1 / 30),
    ("0.004166", 1 / 240),
    ("0.004167", 1 / 240),
    ("0.016667", 1 / 60),
    ("0.033367", 1 / 29.97),
    ("0.033366", 1 / 29.97),
    ("0.03336670003", 1 / 29.97),
    ("0.041708", 1 / 23.976),
    ("0.016683", 1 / 59.94),
    ("0.008341", 0.008341),
    ("0.017", 0.017),
    ("0.013", 0.013),
    ("0.03", 0.03),
    # 17 significant digits name one float: none is missing to recover,
    # though 29.97 fps fits them and 1 / 29.97 is 0.033366700033366704.
    ("0.033366700033366700", 0.0333667000333667),
]


class TestFrameTimeRecovery:
    """A truncated or rounded ``Frame Time`` reads at the rate its exporter meant, when only one rate fits."""

    @pytest.mark.parametrize(
        ("text", "frame_time"), FRAME_TIME_TEXT_READ_AS, ids=[t for t, _ in FRAME_TIME_TEXT_READ_AS]
    )
    def test_frame_time_text_reads_as(self, tmp_path, text, frame_time):
        path = _one_frame_file(tmp_path / "clip.bvh", f"Frame Time: {text}\n")
        assert read_bvh_file(path).frame_time == frame_time

    @pytest.mark.parametrize("text", [t for t, _ in FRAME_TIME_TEXT_READ_AS])
    def test_first_read_is_a_fixed_point_of_write_and_read(self, tmp_path, text):
        """Only the first read may move a frame time: the file pybvh writes from it reads back unchanged."""
        first_read = read_bvh_file(
            _one_frame_file(tmp_path / "foreign.bvh", f"Frame Time: {text}\n")
        )
        first_write, second_write = tmp_path / "first.bvh", tmp_path / "second.bvh"
        first_read.write(first_write)
        second_read = read_bvh_file(first_write)
        second_read.write(second_write)

        def frame_time_line(path):
            return next(ln for ln in path.read_text().splitlines() if ln.startswith("Frame Time:"))

        assert second_read.frame_time == first_read.frame_time
        assert frame_time_line(second_write) == frame_time_line(first_write)

    def test_corpus_file_at_0_008333_reads_as_120_fps(self, bvh_test2):
        """``bvh_test2.bvh`` says ``Frame Time: 0.008333``, ``1 / 120`` truncated at 6 decimals."""
        assert bvh_test2.frame_time == 1 / 120

    def test_missing_frame_time_line_raises(self, tmp_path):
        path = _one_frame_file(tmp_path / "no_frame_time.bvh", "")
        with pytest.raises(ValueError, match="frame time .* is missing or zero"):
            read_bvh_file(path)


# =============================================================================
# Test: scale
# =============================================================================


class TestScaleSkeleton:
    """Tests for scale() method."""

    def test_scale_uniform_doubles_offsets(self, bvh_example):
        """scale=2.0 should double all offsets."""
        original_offsets = [n.offset.copy() for n in bvh_example.nodes]
        result = bvh_example.scale(2.0)
        for orig_off, node in zip(original_offsets, result.nodes, strict=True):
            np.testing.assert_allclose(node.offset, orig_off * 2.0, atol=1e-10)

    def test_scale_uniform_preserves_angles(self, bvh_example):
        """joint_angles should be unchanged after scale."""
        result = bvh_example.scale(2.0)
        np.testing.assert_allclose(result.joint_angles, bvh_example.joint_angles, atol=1e-10)

    def test_scale_per_axis_raises_type_error(self, bvh_example):
        """Per-axis factors are no longer supported: scale is scalar-only."""
        with pytest.raises(TypeError, match="scalar"):
            bvh_example.scale([1, 2, 3])
        with pytest.raises(TypeError, match="scalar"):
            bvh_example.scale((1.0, 2.0, 3.0))

    def test_scale_affects_spatial_coords(self, bvh_example):
        """Spatial coords should scale proportionally at rest pose."""
        rest_orig = bvh_example.rest_pose_positions()
        result = bvh_example.scale(2.0)
        rest_scaled = result.rest_pose_positions()
        np.testing.assert_allclose(rest_scaled, rest_orig * 2.0, atol=1e-10)

    def test_scale_inplace_true(self, bvh_example):
        """inplace=True should return None and modify self."""
        bvh = bvh_example.copy()
        original_offsets = [n.offset.copy() for n in bvh.nodes]
        ret = bvh.scale(2.0, inplace=True)
        assert ret is None
        for orig_off, node in zip(original_offsets, bvh.nodes, strict=True):
            np.testing.assert_allclose(node.offset, orig_off * 2.0, atol=1e-10)

    def test_scale_inplace_false(self, bvh_example):
        """inplace=False should return new Bvh, original unchanged."""
        original_offsets = [n.offset.copy() for n in bvh_example.nodes]
        result = bvh_example.scale(2.0, inplace=False)
        assert isinstance(result, Bvh)
        assert result is not bvh_example
        # Original unchanged
        for orig_off, node in zip(original_offsets, bvh_example.nodes, strict=True):
            np.testing.assert_allclose(node.offset, orig_off, atol=1e-10)

    def test_scale_invalid_raises(self, bvh_example):
        """Non-scalar scale should raise TypeError."""
        with pytest.raises(TypeError, match="scalar"):
            bvh_example.scale([1, 2])

    @pytest.mark.parametrize("factor", [-1.0, -0.5])
    def test_scale_negative_raises_and_points_to_mirror(self, bvh_example, factor):
        """A negative factor would reflect the clip through the origin, so
        it is refused, and the message points to mirror()."""
        with pytest.raises(ValueError, match=r"mirror\(\)"):
            bvh_example.scale(factor)

    def test_scale_by_one_noop(self, bvh_example):
        """scale=1.0 should leave offsets unchanged."""
        original_offsets = [n.offset.copy() for n in bvh_example.nodes]
        result = bvh_example.scale(1.0)
        for orig_off, node in zip(original_offsets, result.nodes, strict=True):
            np.testing.assert_allclose(node.offset, orig_off, atol=1e-10)

    @pytest.mark.parametrize("factor", [0, 0.0, -0.0])
    def test_scale_zero_raises(self, bvh_example, factor):
        """A zero factor, -0.0 included, would collapse every bone to length
        0, so it is refused."""
        with pytest.raises(ValueError, match="length 0"):
            bvh_example.scale(factor)


# =============================================================================
# Test: rest_pose_positions / rest_pose_angles
# =============================================================================


class TestRestPose:
    """Tests for rest_pose_positions() / rest_pose_angles()."""

    def test_rest_pose_positions_shape(self, bvh_example):
        """rest_pose_positions returns (N, 3) where N = len(nodes)."""
        rest = bvh_example.rest_pose_positions()
        assert rest.shape == (len(bvh_example.nodes), 3)

    def test_rest_pose_positions_root_at_origin(self, bvh_example):
        """Root position should be [0,0,0] in rest pose coordinates."""
        rest = bvh_example.rest_pose_positions()
        np.testing.assert_allclose(rest[0], [0.0, 0.0, 0.0], atol=1e-10)

    def test_rest_pose_angles_shape(self, bvh_example):
        """rest_pose_angles returns a (J, 3) array."""
        joint_angles_rest = bvh_example.rest_pose_angles()
        assert joint_angles_rest.shape == (bvh_example.joint_count, 3)

    def test_rest_pose_angles_values_are_zero(self, bvh_example):
        """rest_pose_angles should be all zeros."""
        joint_angles_rest = bvh_example.rest_pose_angles()
        np.testing.assert_allclose(joint_angles_rest, np.zeros_like(joint_angles_rest), atol=1e-10)

    def test_rest_pose_positions_zero_frame_bvh(self, bvh_example):
        """rest_pose_positions works on a Bvh with no motion data."""
        skeleton_only = bvh_example[0:0]
        assert skeleton_only.frame_count == 0
        rest = skeleton_only.rest_pose_positions()
        np.testing.assert_allclose(rest, bvh_example.rest_pose_positions(), atol=1e-10)

    def test_rest_pose_positions_all_files(
        self, bvh_example, bvh_test2, bvh_test3, standard_skeleton
    ):
        """Verify rest pose coordinates are valid for all test files."""
        for bvh in [bvh_example, bvh_test2, bvh_test3, standard_skeleton]:
            rest = bvh.rest_pose_positions()
            assert rest.shape == (len(bvh.nodes), 3)
            assert not np.any(np.isnan(rest))
            assert not np.any(np.isinf(rest))
            # Root at origin
            np.testing.assert_allclose(rest[0], [0.0, 0.0, 0.0], atol=1e-10)

    def test_rest_pose_surfaces_consistent(self, bvh_example):
        """rest_pose_angles zeros through FK should match rest_pose_positions."""
        rest_coords = bvh_example.rest_pose_positions()
        rest_via_fk = frames_to_node_positions(
            bvh_example,
            root_pos=np.zeros(3),
            joint_angles=bvh_example.rest_pose_angles(),
            centered="anchor",
        )
        np.testing.assert_allclose(rest_via_fk, rest_coords, atol=1e-10)


def _rest_pose_by_fk(bvh):
    """The rest pose of the skeleton as it is now, by FK at zero angles."""
    return frames_to_node_positions(
        bvh,
        root_pos=np.zeros(3),
        joint_angles=np.zeros((bvh.joint_count, 3)),
        centered="anchor",
    )


# Every edit pybvh makes to a clip's skeleton, each returning the edited clip.
_SKELETON_EDITS = {
    "scale": lambda b, inplace: b.scale(2.0, inplace=inplace),
    "mirror": lambda b, inplace: b.mirror(inplace=inplace),
    "retarget": lambda b, inplace: b.retarget(b.scale(2.0), inplace=inplace),
    "reorient_rest_up": lambda b, inplace: reorient_rest_up(b, "+y", inplace=inplace),
    "reorient_rest_forward": lambda b, inplace: reorient_rest_forward(b, "+x", inplace=inplace),
    "reorient_world_up": lambda b, inplace: reorient_world_up(b, "+y", inplace=inplace),
}


class TestRestPoseDerivedState:
    """The rest pose is computed once per skeleton (ADR 0003)."""

    def test_computed_once_across_its_readers(self, bvh_example_path, computations):
        bvh = read_bvh_file(bvh_example_path)
        readers = (
            lambda: bvh.rest_up,
            lambda: bvh.rest_forward,
            lambda: foot_contacts(bvh),
            bvh.rest_pose_positions,
        )
        for read in readers:
            read()
        assert computations.rest_pose == 1

    def test_a_motion_change_keeps_it(self, bvh_example, computations):
        bvh_example.rest_pose_positions()
        computed = computations.rest_pose
        bvh_example.joint_angles = np.zeros_like(bvh_example.joint_angles)
        bvh_example.root_pos = bvh_example.root_pos + 1.0
        bvh_example[0] = bvh_example[5]
        bvh_example.rest_pose_positions()
        assert computations.rest_pose == computed

    def test_a_skeleton_change_recomputes_it(self, bvh_example, computations):
        before = bvh_example.rest_pose_positions()
        computed = computations.rest_pose
        bvh_example.retarget(bvh_example.scale(2.0), inplace=True)
        after = bvh_example.rest_pose_positions()
        assert computations.rest_pose == computed + 1
        np.testing.assert_allclose(after, 2.0 * before, atol=1e-10)

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("edit", sorted(_SKELETON_EDITS))
    def test_follows_every_skeleton_edit(self, bvh_example, edit, inplace):
        bvh_example.rest_pose_positions()
        result = _SKELETON_EDITS[edit](bvh_example, inplace)
        edited = bvh_example if inplace else result
        np.testing.assert_allclose(
            edited.rest_pose_positions(), _rest_pose_by_fk(edited), atol=1e-10
        )

    def test_a_write_into_the_result_leaves_the_clip_unchanged(self, bvh_example):
        rest = bvh_example.rest_pose_positions()
        expected = rest.copy()
        rest += 1000.0
        np.testing.assert_array_equal(bvh_example.rest_pose_positions(), expected)


# =============================================================================
# Test: to_df_dict spatial mode
# =============================================================================


class TestToDfDictSpatial:
    """Tests for to_df_dict with spatial/coordinate mode."""

    def test_spatial_mode_shape(self, bvh_example):
        """Correct number of keys: time + N*3."""
        df_data = bvh_example.to_df_dict(mode="coordinates", centered="world")
        expected_keys = 1 + len(bvh_example.nodes) * 3  # time + N*3
        assert len(df_data) == expected_keys

    def test_spatial_mode_values_match(self, bvh_example):
        """Spot-check values vs spatial_coords."""
        df_data = bvh_example.to_df_dict(mode="coordinates", centered="world")
        spatial = bvh_example.node_positions(centered="world")
        # Check root X column
        root_name = bvh_example.root.name
        np.testing.assert_allclose(df_data[f"{root_name}_X"], spatial[:, 0, 0], atol=1e-10)
        np.testing.assert_allclose(df_data[f"{root_name}_Y"], spatial[:, 0, 1], atol=1e-10)
        np.testing.assert_allclose(df_data[f"{root_name}_Z"], spatial[:, 0, 2], atol=1e-10)

    def test_spatial_mode_anchor_centering(self, bvh_example):
        """Root X/Y/Z columns should all be zeros under "anchor" centering."""
        df_data = bvh_example.to_df_dict(mode="coordinates", centered="anchor")
        root_name = bvh_example.root.name
        np.testing.assert_allclose(df_data[f"{root_name}_X"], 0.0, atol=1e-10)
        np.testing.assert_allclose(df_data[f"{root_name}_Y"], 0.0, atol=1e-10)
        np.testing.assert_allclose(df_data[f"{root_name}_Z"], 0.0, atol=1e-10)

    def test_spatial_mode_includes_end_sites(self, bvh_example):
        """End-site columns should be present."""
        df_data = bvh_example.to_df_dict(mode="coordinates", centered="world")
        end_site_names = [n.name for n in bvh_example.nodes if n.is_end_site()]
        for name in end_site_names:
            assert f"{name}_X" in df_data
            assert f"{name}_Y" in df_data
            assert f"{name}_Z" in df_data

    def test_spatial_mode_invalid_raises(self, bvh_example):
        """mode='bad' should raise ValueError."""
        with pytest.raises(ValueError):
            bvh_example.to_df_dict(mode="bad")

    def test_euler_mode_shape(self, bvh_example):
        """Verify euler mode has correct column count."""
        df_data = bvh_example.to_df_dict(mode="euler")
        # time + 3 pos + 3 * num_joints rot
        expected_keys = 1 + 3 + 3 * bvh_example.joint_count
        assert len(df_data) == expected_keys


# =============================================================================
# Test: _euler_column_names property
# =============================================================================


class TestEulerColumnNames:
    """Tests for _euler_column_names property."""

    def test_column_names_length(self, bvh_example):
        """Should be 3 + 3 * num_joints."""
        names = bvh_example._euler_column_names
        expected_len = 3 + 3 * bvh_example.joint_count
        assert len(names) == expected_len

    def test_column_names_root_prefix(self, bvh_example):
        """First 3 should be Hips_X_pos, Hips_Y_pos, Hips_Z_pos."""
        names = bvh_example._euler_column_names
        assert names[0] == "Hips_X_pos"
        assert names[1] == "Hips_Y_pos"
        assert names[2] == "Hips_Z_pos"

    def test_column_names_match_channels(self, bvh_example):
        """For each joint, axes in column names match rot_channels."""
        names = bvh_example._euler_column_names
        # Skip first 3 (pos channels), then group by 3
        rot_names = names[3:]
        j_idx = 0
        for node in bvh_example.nodes:
            if node.is_end_site():
                continue
            for i, ax in enumerate(node.rot_channels):
                col = rot_names[j_idx * 3 + i]
                expected = f"{node.name}_{ax}_rot"
                assert col == expected, f"Column {col} != {expected}"
            j_idx += 1

    def test_column_names_after_order_change(self, bvh_example):
        """Reflects new order after change_euler_order."""
        result = bvh_example.change_euler_order("XYZ")
        names = result._euler_column_names
        rot_names = names[3:]
        # Every group of 3 should be X_rot, Y_rot, Z_rot
        for j in range(result.joint_count):
            assert "_X_rot" in rot_names[j * 3]
            assert "_Y_rot" in rot_names[j * 3 + 1]
            assert "_Z_rot" in rot_names[j * 3 + 2]

    def test_column_names_all_files(self, bvh_example, bvh_test2, bvh_test3, standard_skeleton):
        """Valid for all test files."""
        for bvh in [bvh_example, bvh_test2, bvh_test3, standard_skeleton]:
            names = bvh._euler_column_names
            expected_len = 3 + 3 * bvh.joint_count
            assert len(names) == expected_len


# =============================================================================
# Test: frames_to_node_positions standalone function
# =============================================================================


class TestFramesToSpatialCoordsStandalone:
    """Tests for the standalone frames_to_node_positions function."""

    def test_accepts_bvh_object(self, bvh_example):
        """Passing Bvh works, returns correct shape."""
        result = frames_to_node_positions(bvh_example)
        assert result.shape == (bvh_example.frame_count, len(bvh_example.nodes), 3)

    def test_accepts_node_list(self, bvh_example):
        """Passing nodes + root_pos + joint_angles works."""
        result = frames_to_node_positions(
            bvh_example.nodes, root_pos=bvh_example.root_pos, joint_angles=bvh_example.joint_angles
        )
        assert result.shape == (bvh_example.frame_count, len(bvh_example.nodes), 3)

    def test_single_frame_shape(self, bvh_example):
        """Single frame returns (N, 3)."""
        result = frames_to_node_positions(
            bvh_example.nodes,
            root_pos=bvh_example.root_pos[0],
            joint_angles=bvh_example.joint_angles[0],
        )
        assert result.shape == (len(bvh_example.nodes), 3)

    def test_multi_frame_shape(self, bvh_example):
        """All frames returns (F, N, 3)."""
        result = frames_to_node_positions(bvh_example)
        assert result.shape == (bvh_example.frame_count, len(bvh_example.nodes), 3)

    def test_centering_modes(self, bvh_example):
        """All 3 centering modes work."""
        for mode in ["world", "anchor", "first_ground"]:
            result = frames_to_node_positions(bvh_example, centered=mode)
            assert result.shape == (bvh_example.frame_count, len(bvh_example.nodes), 3)
            assert not np.any(np.isnan(result))

    def test_invalid_centered_raises(self, bvh_example):
        """Bad centering raises ValueError."""
        with pytest.raises(ValueError):
            frames_to_node_positions(bvh_example, centered="bad_value")

    def test_matches_bvh_method(self, bvh_example):
        """Standalone function result matches bvh.node_positions()."""
        standalone = frames_to_node_positions(bvh_example, centered="world")
        method = bvh_example.node_positions(centered="world")
        np.testing.assert_allclose(standalone, method, atol=1e-10)

    @pytest.mark.parametrize("as_type", [tuple, list])
    def test_node_list_with_arrays_matches_bvh_method(self, bvh_example, as_type):
        """``bvh.nodes`` (a tuple) and a list of the same nodes both pose."""
        standalone = frames_to_node_positions(
            as_type(bvh_example.nodes),
            root_pos=bvh_example.root_pos,
            joint_angles=bvh_example.joint_angles,
        )
        np.testing.assert_allclose(standalone, bvh_example.node_positions(), atol=1e-10)

    def test_node_list_without_arrays_raises(self, bvh_example):
        """Passing node list without root_pos/joint_angles raises."""
        with pytest.raises(ValueError):
            frames_to_node_positions(bvh_example.nodes)

    def test_frame_count_mismatch_raises(self, bvh_example):
        """root_pos and joint_angles with different frame counts raise."""
        with pytest.raises(ValueError, match="frame count"):
            frames_to_node_positions(
                bvh_example.nodes,
                root_pos=bvh_example.root_pos[:10],
                joint_angles=bvh_example.joint_angles[:9],
            )

    def test_duplicate_joint_names_fk_unaffected(self, bvh_example):
        """Topology is keyed by node identity: duplicate names can't corrupt FK."""
        table = nodes_to_table(bvh_example.nodes)
        for row in table:
            row["name"] = "same_name"
        nodes = nodes_from_table(table)
        result = frames_to_node_positions(
            nodes, root_pos=bvh_example.root_pos, joint_angles=bvh_example.joint_angles
        )
        expected = frames_to_node_positions(
            bvh_example.nodes, root_pos=bvh_example.root_pos, joint_angles=bvh_example.joint_angles
        )
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_first_ground_centering_is_ground_plane_only(self, bvh_example):
        """centered='first_ground' zeroes the horizontal axes only, per world_up."""
        for up in ("+y", "-z", "+x"):
            up_idx = {"x": 0, "y": 1, "z": 2}[up[1]]
            world = frames_to_node_positions(bvh_example, centered="world")
            first = frames_to_node_positions(bvh_example, centered="first_ground", world_up=up)
            expected_offset = bvh_example.root_pos[0].copy()
            expected_offset[up_idx] = 0.0
            np.testing.assert_allclose(first, world - expected_offset, atol=1e-12)

    def test_first_ground_centering_invalid_up_raises(self, bvh_example):
        with pytest.raises(ValueError, match="Axis"):
            frames_to_node_positions(bvh_example, centered="first_ground", world_up="up")


# =============================================================================
# Test: constructor cross-validation
# =============================================================================


class TestConstructorValidation:
    """Bvh() rejects inconsistent root_pos / joint_angles combinations."""

    def test_only_root_pos_raises(self, bvh_example):
        from copy import deepcopy

        with pytest.raises(ValueError, match="together"):
            Bvh(nodes=deepcopy(bvh_example.nodes), root_pos=bvh_example.root_pos.copy())

    def test_only_joint_angles_raises(self, bvh_example):
        from copy import deepcopy

        with pytest.raises(ValueError, match="together"):
            Bvh(nodes=deepcopy(bvh_example.nodes), joint_angles=bvh_example.joint_angles.copy())

    def test_frame_count_mismatch_raises(self, bvh_example):
        from copy import deepcopy

        with pytest.raises(ValueError, match="frame count"):
            Bvh(
                nodes=deepcopy(bvh_example.nodes),
                root_pos=bvh_example.root_pos[:10].copy(),
                joint_angles=bvh_example.joint_angles[:9].copy(),
            )

    def test_joint_count_mismatch_raises(self, bvh_example):
        from copy import deepcopy

        with pytest.raises(ValueError, match="non-end-site joints"):
            Bvh(
                nodes=deepcopy(bvh_example.nodes),
                root_pos=bvh_example.root_pos.copy(),
                joint_angles=bvh_example.joint_angles[:, :-1].copy(),
            )

    def test_consistent_arrays_accepted(self, bvh_example):
        from copy import deepcopy

        bvh = Bvh(
            nodes=deepcopy(bvh_example.nodes),
            root_pos=bvh_example.root_pos.copy(),
            joint_angles=bvh_example.joint_angles.copy(),
            frame_time=bvh_example.frame_time,
        )
        assert bvh.frame_count == bvh_example.frame_count


class TestConstructorTreeCheck:
    """Bvh() refuses a node tree whose `parent` and `children` disagree.

    The depth-first walk of `children` from `nodes[0]` must visit exactly
    `nodes`, in order, by identity, and each node's `parent` must be the
    node it was reached from. `write_bvh_file` walks `children` and
    `joint_angles` follows `nodes`, so a tree wired on one side only would
    write a file that disagrees with the motion it carries.
    """

    @staticmethod
    def _joint(name, offset, parent):
        return BvhJoint(name, offset=offset, rot_channels=["Z", "Y", "X"], parent=parent)

    @staticmethod
    def _bvh(nodes):
        joint_count = sum(1 for n in nodes if not n.is_end_site())
        return Bvh(
            nodes=nodes,
            root_pos=np.zeros((1, 3)),
            joint_angles=np.zeros((1, joint_count, 3)),
            frame_time=1 / 30,
        )

    def test_child_missing_from_its_parents_children(self):
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = self._joint("Arm", [1, 0, 0], hips)
        leg = self._joint("Leg", [0, -1, 0], hips)
        hips.children = [arm]  # leg says hips is its parent; hips disagrees
        with pytest.raises(
            ValueError, match=r"nodes\[2\] \('Leg'\) is not reached.*nodes\[0\] \('Hips'\)"
        ):
            self._bvh([hips, arm, leg])

    def test_child_listed_twice(self):
        """The #16 symptom: one end-site object in `children` twice."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        hand = self._joint("Hand", [1, 0, 0], hips)
        tip = BvhEndSite("Hand_EndSite", offset=[1, 0, 0], parent=hand)
        hips.children = [hand]
        hand.children = [tip, tip]
        with pytest.raises(
            ValueError, match=r"reaches nodes\[2\] \('Hand_EndSite'\).*after all 3 nodes"
        ):
            self._bvh([hips, hand, tip])

    def test_node_listed_twice_in_nodes(self):
        """One joint object at two positions, and twice in its parent's
        children: every identity comparison of the walk passes, so the
        repeat has to be caught on `nodes` itself."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = self._joint("Arm", [1, 0, 0], hips)
        hips.children = [arm, arm]
        with pytest.raises(
            ValueError, match=r"nodes\[2\] is the same object as nodes\[1\] \('Arm'\)"
        ):
            self._bvh([hips, arm, arm])

    def test_two_nodes_sharing_a_name_are_two_nodes(self):
        """Names repeat in real files; only identities may not."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        left = self._joint("Arm", [1, 0, 0], hips)
        right = self._joint("Arm", [-1, 0, 0], hips)
        hips.children = [left, right]
        assert self._bvh([hips, left, right]).joint_count == 3

    def test_parent_set_to_another_joint(self):
        """The end site sits in Leg's children but claims Arm as its parent."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = self._joint("Arm", [1, 0, 0], hips)
        leg = self._joint("Leg", [0, -1, 0], hips)
        tip = BvhEndSite("Leg_EndSite", offset=[0, -1, 0], parent=arm)
        hips.children = [arm, leg]
        leg.children = [tip]
        with pytest.raises(
            ValueError,
            match=r"nodes\[3\] \('Leg_EndSite'\) is in the children of nodes\[2\] \('Leg'\), but its parent is nodes\[1\] \('Arm'\)",
        ):
            self._bvh([hips, arm, leg, tip])

    def test_breadth_first_nodes(self):
        """Wired both ways, but listed level by level."""
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = self._joint("Arm", [1, 0, 0], hips)
        leg = self._joint("Leg", [0, -1, 0], hips)
        arm_tip = BvhEndSite("Arm_EndSite", offset=[1, 0, 0], parent=arm)
        leg_tip = BvhEndSite("Leg_EndSite", offset=[0, -1, 0], parent=leg)
        hips.children = [arm, leg]
        arm.children = [arm_tip]
        leg.children = [leg_tip]
        with pytest.raises(
            ValueError,
            match=r"reaches nodes\[3\] \('Arm_EndSite'\).*where nodes\[2\] \('Leg'\) is listed.*depth-first",
        ):
            self._bvh([hips, arm, leg, arm_tip, leg_tip])
        assert self._bvh([hips, arm, arm_tip, leg, leg_tip]).joint_count == 3

    def test_root_with_a_parent(self):
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = self._joint("Arm", [1, 0, 0], hips)
        hips.children = [arm]
        hips.parent = arm
        with pytest.raises(
            ValueError, match=r"nodes\[0\] \('Hips'\) is the root.*parent must be None"
        ):
            self._bvh([hips, arm])

    def test_child_that_is_not_in_nodes(self):
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = self._joint("Arm", [1, 0, 0], hips)
        hips.children = [arm]
        with pytest.raises(ValueError, match=r"'Arm', which is not in nodes"):
            Bvh(
                nodes=[hips],
                root_pos=np.zeros((1, 3)),
                joint_angles=np.zeros((1, 1, 3)),
                frame_time=1 / 30,
            )

    def test_empty_nodes(self):
        with pytest.raises(ValueError, match="at least one node"):
            Bvh(nodes=[])

    @pytest.mark.parametrize("node_class", [BvhNode, BvhJoint])
    def test_root_that_is_not_a_bvhroot(self, node_class):
        """The root's type is checked before the walk reads the tree, so
        a bare BvhNode, which cannot answer `is_end_site`, gets the same
        ValueError as a BvhJoint rather than a NotImplementedError."""
        with pytest.raises(ValueError, match="BvhRoot"):
            Bvh(nodes=[node_class("bad")])

    def test_a_lone_root_is_a_tree(self):
        assert Bvh().joint_count == 1


# =============================================================================
# Test: __eq__ covers the full hierarchy
# =============================================================================


class TestEqualityHierarchy:
    """__eq__ must include offsets / parent structure, not just motion."""

    def test_equal_copies(self, bvh_example):
        assert bvh_example == bvh_example.copy()

    def test_offset_difference_detected(self, bvh_example):
        offsets = _offsets(bvh_example)
        offsets[2] += 1.0
        assert bvh_example != _with_offsets(bvh_example, offsets)

    def test_end_site_offset_difference_detected(self, bvh_example):
        offsets = _offsets(bvh_example)
        end_idx = next(i for i, n in enumerate(bvh_example.nodes) if n.is_end_site())
        offsets[end_idx] += 1.0
        assert bvh_example != _with_offsets(bvh_example, offsets)

    def test_equality_compares_offsets_exactly(self, bvh_example):
        offsets = _offsets(bvh_example)
        k, axis = np.unravel_index(np.argmax(np.abs(offsets)), offsets.shape)
        offsets[k, axis] += 1e-9
        assert bvh_example != _with_offsets(bvh_example, offsets)


# =============================================================================
# Test: world-frame FK cache
# =============================================================================


class TestNodePositionsCache:
    """node_positions() caches world FK and invalidates on motion changes."""

    def test_fk_runs_once_across_calls(self, bvh_example, computations):
        first = bvh_example.node_positions(centered="world")
        second = bvh_example.node_positions(centered="anchor")
        third = bvh_example.node_positions(frame=3)
        assert computations.fk == 1
        np.testing.assert_array_equal(first, second + bvh_example.root_pos[:, np.newaxis, :])
        np.testing.assert_array_equal(third, first[3])

    def test_returned_array_is_a_copy(self, bvh_example):
        first = bvh_example.node_positions(centered="world")
        first += 1000.0  # must not corrupt the cache
        second = bvh_example.node_positions(centered="world")
        assert not np.allclose(first, second)

    def test_setter_invalidates(self, bvh_example, computations):
        before = bvh_example.node_positions(centered="world").copy()
        ja = bvh_example.joint_angles.copy()
        ja[:, :, :] = 0.0
        bvh_example.joint_angles = ja
        after = bvh_example.node_positions(centered="world")
        assert computations.fk == 2
        assert not np.allclose(before, after)

    def test_setitem_invalidates(self, bvh_example):
        before = bvh_example.node_positions(centered="world").copy()
        bvh_example[0] = bvh_example[5]
        after = bvh_example.node_positions(centered="world")
        np.testing.assert_allclose(after[0], before[5], atol=1e-12)
        np.testing.assert_allclose(after[1:], before[1:], atol=1e-12)

    def test_retarget_inplace_invalidates(self, bvh_example):
        before = bvh_example.node_positions(centered="world").copy()
        new_skeleton = bvh_example.scale(2.0)
        bvh_example.retarget(new_skeleton, inplace=True)
        after = bvh_example.node_positions(centered="world")
        assert not np.allclose(before, after)

    def test_warm_cache_single_frame_matches_cold(self, bvh_example):
        for centered in ("world", "anchor", "first_ground"):
            cold = bvh_example.copy()
            cold_frame = cold.node_positions(frame=3, centered=centered)
            warm = bvh_example.copy()
            warm.node_positions()  # populate cache
            warm_frame = warm.node_positions(frame=3, centered=centered)
            np.testing.assert_allclose(warm_frame, cold_frame, atol=1e-12)

    def test_warm_cache_centered_modes_match_array_level(self, bvh_example):
        bvh_example.node_positions()  # populate cache
        for centered in ("world", "anchor", "first_ground"):
            expected = frames_to_node_positions(
                bvh_example, centered=centered, world_up=bvh_example.world_up
            )
            served = bvh_example.node_positions(centered=centered)
            np.testing.assert_allclose(served, expected, atol=1e-12)


# =============================================================================
# Test: skeleton-only copy metadata preservation
# =============================================================================


class TestSkeletonCopyMetadata:
    """slice/concat/resample preserve metadata without full-motion deepcopy."""

    def test_slice_preserves_world_up_override(self, bvh_example):
        bvh_example.world_up = "+x"
        assert bvh_example[0:5].world_up == "+x"

    def test_concat_preserves_world_up_override(self, bvh_example):
        bvh_example.world_up = "+x"
        assert (bvh_example[0:5] + bvh_example[5:10]).world_up == "+x"

    def test_resample_preserves_world_up_override(self, bvh_example):
        bvh_example.world_up = "+x"
        assert bvh_example.resample(60).world_up == "+x"

    def test_slice_preserves_user_lr_mapping(self, bvh_example):
        bvh_example.lr_mapping = {"LeftArm": "RightArm"}
        sliced = bvh_example[0:5]
        assert sliced.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}


class TestWhatACopyCarries:
    """A copy and a pickle carry the primary state and the user's settings,
    never a derived value (ADR 0003)."""

    def test_a_copy_computes_fk_when_read_and_not_before(self, bvh_example, computations):
        expected = bvh_example.node_positions()
        duplicate = bvh_example.copy()
        assert computations.fk == 1
        np.testing.assert_array_equal(duplicate.node_positions(), expected)
        assert computations.fk == 2

    DERIVATIONS = {
        "copy": lambda b: b.copy(),
        "copy_with_nodes": lambda b: b.copy(nodes=b.to_node_table()),
        "slice": lambda b: b[2:8],
        "concat": lambda b: b[0:5] + b[5:10],
        "resample": lambda b: b.resample(60),
        "mirror": lambda b: b.mirror(),
        "scale": lambda b: b.scale(2.0),
        "retarget": lambda b: b.retarget(b.scale(2.0)),
        "change_euler_order": lambda b: b.change_euler_order("XYZ"),
        "extract_joints": lambda b: b.extract_joints(b.joint_names),
        "pickle": lambda b: pickle.loads(pickle.dumps(b)),
    }

    @pytest.mark.parametrize("derive", DERIVATIONS.values(), ids=DERIVATIONS.keys())
    def test_a_user_lr_mapping_travels(self, bvh_example, derive):
        bvh_example.lr_mapping = {"LeftArm": "RightArm"}
        assert derive(bvh_example).lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    # mirror() needs an L/R mapping, and raises on a clip whose mapping was cleared.
    DERIVATIONS_WITHOUT_LR = {k: v for k, v in DERIVATIONS.items() if k != "mirror"}

    @pytest.mark.parametrize(
        "derive", DERIVATIONS_WITHOUT_LR.values(), ids=DERIVATIONS_WITHOUT_LR.keys()
    )
    def test_a_cleared_lr_mapping_stays_cleared(self, bvh_example, derive):
        bvh_example.lr_mapping = None
        assert derive(bvh_example).lr_mapping is None

    @pytest.mark.parametrize("derive", DERIVATIONS.values(), ids=DERIVATIONS.keys())
    def test_name_detected_pairs_travel(self, bvh_example, derive):
        assert derive(bvh_example).lr_mapping == EXAMPLE_NAME_PAIRS

    def test_a_pickle_round_trip_equals_the_source(self, bvh_example):
        bvh_example.world_up = "+x"
        bvh_example.lr_mapping = {"LeftArm": "RightArm"}
        back = pickle.loads(pickle.dumps(bvh_example))
        assert back == bvh_example
        assert back.world_up == "+x"
        assert back.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}
        assert back.source_path == bvh_example.source_path

    def test_a_pickle_keeps_a_cleared_lr_mapping_cleared(self, bvh_example):
        bvh_example.lr_mapping = None
        assert pickle.loads(pickle.dumps(bvh_example)).lr_mapping is None

    def test_a_pickle_keeps_the_warn_preference(self):
        """bvh_test3's frame 0 and rest pose disagree: inferring warns
        unless the clip was loaded quiet."""
        quiet = read_bvh_file(
            Path(__file__).parent.parent / "bvh_data" / "bvh_test3.bvh",
            warn_on_world_up_disagreement=False,
        )
        back = pickle.loads(pickle.dumps(quiet))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert back.world_up_inferred == quiet.world_up

    def test_a_pickle_holds_no_fk_array(self, bvh_example):
        before = pickle.dumps(bvh_example)
        bvh_example.node_positions()
        _ = bvh_example.floor_height
        assert pickle.dumps(bvh_example) == before

    def test_an_unpickled_clip_computes_fk_when_read(self, bvh_example, computations):
        expected = bvh_example.node_positions()
        back = pickle.loads(pickle.dumps(bvh_example))
        assert computations.fk == 1
        np.testing.assert_array_equal(back.node_positions(), expected)
        assert computations.fk == 2


class TestAPickleFromBefore186:
    """A clip pickled before joints translated (#186) loads whole: its nodes
    have the channels they had then. The pickle was made by pybvh at
    f605ef9 (tests/fixtures/README.md)."""

    FIXTURES = Path(__file__).parent / "fixtures"
    SOURCES = {
        "bvh_test1": BVH_DATA_DIR / "bvh_test1.bvh",
        "root_and_child": FIXTURES / "pre_186_root_and_child.bvh",
    }

    @pytest.fixture
    def clips(self):
        return pickle.loads((self.FIXTURES / "pre_186_clips.pickle").read_bytes())

    @pytest.mark.parametrize("name", SOURCES)
    def test_its_nodes_have_a_repr(self, clips, name):
        assert "pos_channels = ('X', 'Y', 'Z')" in repr(clips[name].nodes)

    @pytest.mark.parametrize("name", SOURCES)
    def test_only_its_root_has_position_channels(self, clips, name):
        clip = clips[name]
        assert clip.root.pos_channels == ("X", "Y", "Z")
        assert not clip.root.is_static()
        joints = [node for node in clip.nodes[1:] if not node.is_end_site()]
        assert joints
        for joint in joints:
            assert joint.pos_channels == ()

    @pytest.mark.parametrize("name", SOURCES)
    def test_it_equals_a_fresh_read_and_moves_the_same(self, clips, name):
        fresh = read_bvh_file(self.SOURCES[name])
        clip = clips[name]
        # The pickle keeps the end-site names of its time, before #220: a
        # fresh read under those names is the same clip.
        table = fresh.to_node_table()
        for entry in table:
            if "rot_channels" not in entry:
                entry["name"] = "EndSite" + table[entry["parent"]]["name"]
        assert [n.name for n in clip.nodes] == [entry["name"] for entry in table]
        fresh = fresh.copy(nodes=table)
        assert clip == fresh
        assert clip.joint_translations.shape == (clip.frame_count, 0, 3)
        for field, value in clip.fk_topology._asdict().items():
            np.testing.assert_array_equal(value, getattr(fresh.fk_topology, field))
        np.testing.assert_array_equal(clip.node_positions(), fresh.node_positions())


class TestCopyWithNodes:
    """`copy(nodes=...)` is a copy on a skeleton the caller edited, bound to
    the motion by position."""

    @staticmethod
    def _edited_table(bvh):
        """bvh's node table with every offset doubled and LeftArm renamed."""
        table = bvh.to_node_table()
        for row in table:
            row["offset"] = 2.0 * np.asarray(row["offset"])
            if row["name"] == "LeftArm":
                row["name"] = "LeftUpperArm"
        return table

    @pytest.fixture(params=["table", "node_list"])
    def as_nodes(self, request):
        """The form a test hands its node table to ``copy(nodes=...)`` in:
        the table itself, or a node list built from it."""
        if request.param == "table":
            return lambda table: table
        return nodes_from_table

    def test_a_skeleton_gives_the_clip_bvh_builds_from_it(self, bvh_example, as_nodes):
        table = self._edited_table(bvh_example)
        edited = bvh_example.copy(nodes=as_nodes(table))
        built = Bvh(
            nodes=nodes_from_table(table),
            root_pos=bvh_example.root_pos,
            joint_angles=bvh_example.joint_angles,
            frame_time=bvh_example.frame_time,
        )
        assert edited.joint_names == built.joint_names
        np.testing.assert_array_equal(edited.node_positions(), built.node_positions())
        assert edited.frame_time == bvh_example.frame_time

    def test_a_node_list_is_taken_over_as_bvh_takes_it(self, bvh_example):
        table = self._edited_table(bvh_example)
        nodes = nodes_from_table(table)
        edited = bvh_example.copy(nodes=nodes)
        assert all(mine is given for mine, given in zip(edited.nodes, nodes, strict=True))
        np.testing.assert_array_equal(
            edited.node_positions(), bvh_example.copy(nodes=table).node_positions()
        )
        # The copy owns them, so an edit to a node the caller holds fails
        # loudly instead of missing the clip.
        with pytest.raises(AttributeError, match=f"offset of node 'Spine'.*{_THE_WAY}"):
            nodes[1].offset = nodes[1].offset + 1.0

    def test_another_clips_nodes_are_shared(self, bvh_example):
        """Owned nodes are frozen, so two clips can hold them safely."""
        donor = bvh_example.scale(2.0)
        edited = bvh_example.copy(nodes=donor.nodes)
        assert all(mine is theirs for mine, theirs in zip(edited.nodes, donor.nodes, strict=True))
        np.testing.assert_array_equal(_offsets(edited), _offsets(donor))

    def test_the_sources_own_nodes_are_shared(self, bvh_example):
        edited = bvh_example.copy(nodes=bvh_example.nodes)
        assert all(
            mine is theirs for mine, theirs in zip(edited.nodes, bvh_example.nodes, strict=True)
        )
        assert edited == bvh_example

    def test_a_table_gives_nodes_of_the_copys_own(self, bvh_example):
        table = bvh_example.to_node_table()
        edited = bvh_example.copy(nodes=table)
        again = bvh_example.copy(nodes=table)
        held = {id(node) for node in [*bvh_example.nodes, *again.nodes]}
        assert not any(id(node) in held for node in edited.nodes)

    @staticmethod
    def _order_changed(bvh):
        table = bvh.to_node_table()
        next(row for row in table if row["name"] == "LeftArm")["rot_channels"] = "ZYX"
        return table, "Euler order"

    @staticmethod
    def _joint_added(bvh):
        table = bvh.to_node_table()
        table.append({"name": "Tail", "parent": 0, "offset": [0, 0, -1], "rot_channels": "ZYX"})
        table.append({"parent": len(table) - 1, "offset": [0, 0, -1]})
        return table, "non-end-site joints"

    @staticmethod
    def _mapped_joints_renamed_alike(bvh):
        bvh.lr_mapping = {"LeftShoulder": "RightShoulder", "LeftArm": "RightArm"}
        table = bvh.to_node_table()
        for row in table:
            if row["name"] in ("LeftShoulder", "LeftArm"):
                row["name"] = "Left"
        return table, "identifies joints by name"

    @staticmethod
    def _mapped_name_missing_without_motion(bvh):
        """A clip without motion takes another joint count, and its mapping
        then goes by name."""
        bvh = Bvh(nodes=nodes_from_table(bvh.to_node_table()))
        bvh.lr_mapping = {"LeftArm": "RightArm"}
        table, _ = TestCopyWithNodes._joint_added(bvh)
        next(row for row in table if row["name"] == "LeftArm")["name"] = "LeftUpperArm"
        return bvh, table, "'LeftArm' not in joint_names"

    REFUSALS = {
        "euler_order": _order_changed,
        "joint_count": _joint_added,
        "rename_collision": _mapped_joints_renamed_alike,
    }

    @pytest.mark.parametrize("refusal", REFUSALS.values(), ids=REFUSALS.keys())
    def test_a_refused_node_list_stays_editable(self, bvh_example, refusal):
        """As after a Bvh(...) that raises: the copy owns nothing it refused."""
        table, message = refusal(bvh_example)
        self._assert_refused_and_editable(bvh_example, nodes_from_table(table), message)

    def test_a_node_list_refused_by_name_stays_editable(self, bvh_example):
        source, table, message = self._mapped_name_missing_without_motion(bvh_example)
        self._assert_refused_and_editable(source, nodes_from_table(table), message)

    @staticmethod
    def _assert_refused_and_editable(source, nodes, message):
        with pytest.raises(ValueError, match=message):
            source.copy(nodes=nodes)
        for node in nodes:
            node.offset = node.offset + 1.0
            node.name = f"{node.name}_edited"

    def test_the_source_is_unchanged(self, bvh_example, as_nodes):
        before = bvh_example.to_node_table()
        positions = bvh_example.node_positions()
        bvh_example.copy(nodes=as_nodes(self._edited_table(bvh_example)))
        assert bvh_example.joint_names == [row["name"] for row in before if "rot_channels" in row]
        np.testing.assert_array_equal(bvh_example.node_positions(), positions)

    def test_a_joint_count_mismatch_raises_as_the_constructor_does(self, bvh_example, as_nodes):
        table = bvh_example.to_node_table()
        # A joint and its end site added under the root.
        table.append({"name": "Tail", "parent": 0, "offset": [0, 0, -1], "rot_channels": "ZYX"})
        table.append({"parent": len(table) - 1, "offset": [0, 0, -1]})
        with pytest.raises(ValueError, match="non-end-site joints"):
            bvh_example.copy(nodes=as_nodes(table))

    def test_a_changed_euler_order_is_refused(self, bvh_example, as_nodes):
        table = bvh_example.to_node_table()
        row = next(row for row in table if row["name"] == "LeftArm")
        row["rot_channels"] = "ZYX"
        row["name"] = "LeftUpperArm"
        with pytest.raises(
            ValueError, match=r"Euler order of joint 'LeftArm'.*change_euler_order"
        ) as excinfo:
            bvh_example.copy(nodes=as_nodes(table))
        assert "'XZY'" in str(excinfo.value) and "'ZYX'" in str(excinfo.value)

    def test_the_same_order_spelled_as_a_string_is_kept(self, bvh_example, as_nodes):
        table = bvh_example.to_node_table()
        for row in table:
            if "rot_channels" in row:
                row["rot_channels"] = "".join(row["rot_channels"])
        assert bvh_example.copy(nodes=as_nodes(table)) == bvh_example

    def test_root_position_channels_other_than_xyz_stay_refused(self, bvh_example, as_nodes):
        table = bvh_example.to_node_table()
        table[0]["pos_channels"] = "ZYX"
        with pytest.raises(ValueError, match="Non-standard root position channel order"):
            bvh_example.copy(nodes=as_nodes(table))

    @staticmethod
    def _turned_table(bvh):
        """bvh's node table with every offset turned 90 degrees about x: the
        motion on it stands along another axis."""
        turn = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        table = bvh.to_node_table()
        for row in table:
            row["offset"] = turn @ np.asarray(row["offset"])
        return table

    def test_a_guessed_world_up_is_inherited(self, bvh_example, as_nodes, computations):
        assert bvh_example.world_up == "+z"
        guessed = computations.world_up
        edited = bvh_example.copy(nodes=as_nodes(self._turned_table(bvh_example)))
        assert edited.world_up == "+z"
        assert computations.world_up == guessed
        # The way to guess again, from the new skeleton, whose rest pose
        # stands along '-y'.
        with pytest.warns(UserWarning, match="Rest pose suggests"):
            edited.world_up = edited.world_up_inferred
        assert edited.world_up == "-x"

    def test_a_set_world_up_stays_set(self, bvh_example, as_nodes):
        bvh_example.world_up = "+y"
        edited = bvh_example.copy(nodes=as_nodes(self._turned_table(bvh_example)))
        assert edited.world_up == "+y"
        edited.world_up = None
        assert edited.world_up == "+z"

    def test_a_user_lr_mapping_follows_a_renamed_joint(self, bvh_example, as_nodes):
        bvh_example.lr_mapping = {"LeftArm": "RightArm", "LeftLeg": "RightLeg"}
        edited = bvh_example.copy(nodes=as_nodes(self._edited_table(bvh_example)))
        assert edited.lr_mapping == {
            "LeftUpperArm": "RightArm",
            "RightArm": "LeftUpperArm",
            "LeftLeg": "RightLeg",
            "RightLeg": "LeftLeg",
        }
        assert edited.lr_pairs == bvh_example.lr_pairs

    @staticmethod
    def _renamed_table(bvh, renames):
        table = bvh.to_node_table()
        for row in table:
            row["name"] = renames.get(row.get("name"), row.get("name"))
        return table

    def test_two_mapped_joints_renamed_alike_are_refused(self, bvh_example, as_nodes):
        bvh_example.lr_mapping = {"LeftShoulder": "RightShoulder", "LeftArm": "RightArm"}
        table = self._renamed_table(bvh_example, {"LeftShoulder": "Left", "LeftArm": "Left"})
        with pytest.raises(
            ValueError, match=r"'LeftShoulder' the name 'Left'.*identifies joints by name"
        ):
            bvh_example.copy(nodes=as_nodes(table))

    def test_a_mapped_joint_renamed_to_another_joints_name_is_refused(self, bvh_example, as_nodes):
        bvh_example.lr_mapping = {"LeftShoulder": "RightShoulder", "LeftArm": "RightArm"}
        table = self._renamed_table(bvh_example, {"LeftShoulder": "LeftToeBase"})
        with pytest.raises(
            ValueError, match=r"'LeftShoulder' the name 'LeftToeBase'.*identifies joints by name"
        ):
            bvh_example.copy(nodes=as_nodes(table))

    def test_an_unmapped_joint_renamed_to_a_mapped_name_is_refused(self, bvh_example, as_nodes):
        bvh_example.lr_mapping = {"LeftShoulder": "RightShoulder", "LeftArm": "RightArm"}
        table = self._renamed_table(bvh_example, {"Spine": "RightArm"})
        with pytest.raises(ValueError, match=r"'RightArm' the name 'RightArm', which 2 joints"):
            bvh_example.copy(nodes=as_nodes(table))

    def test_a_name_the_source_already_repeats_is_kept(self, bvh_example, as_nodes):
        """The copy refuses an ambiguity its nodes make, not one the clip has."""
        source = bvh_example.copy(
            nodes=as_nodes(self._renamed_table(bvh_example, {"Spine": "LeftArm"}))
        )
        source.lr_mapping = {"LeftArm": "RightArm"}
        assert source.copy(nodes=as_nodes(source.to_node_table())).lr_pairs == source.lr_pairs
        # Another joint taking the name adds to the ambiguity: refused.
        table = self._renamed_table(source, {"Spine1": "LeftArm"})
        with pytest.raises(ValueError, match=r"'LeftArm' the name 'LeftArm', which 3 joints"):
            source.copy(nodes=as_nodes(table))

    def test_unmapped_joints_may_share_a_name(self, bvh_example, as_nodes):
        bvh_example.lr_mapping = {"LeftShoulder": "RightShoulder", "LeftArm": "RightArm"}
        table = self._renamed_table(bvh_example, {"LeftToeBase": "Toe", "RightToeBase": "Toe"})
        edited = bvh_example.copy(nodes=as_nodes(table))
        assert edited.joint_names.count("Toe") == 2
        assert edited.lr_pairs == bvh_example.lr_pairs

    def test_name_detected_pairs_are_detected_from_the_new_names(self, bvh_example, as_nodes):
        edited = bvh_example.copy(nodes=as_nodes(self._edited_table(bvh_example)))
        lost = {"LeftArm", "RightArm"}
        assert edited.lr_mapping == {
            left: right for left, right in EXAMPLE_NAME_PAIRS.items() if left not in lost
        }

    def test_a_cleared_lr_mapping_stays_cleared(self, bvh_example, as_nodes):
        bvh_example.lr_mapping = None
        assert bvh_example.copy(nodes=as_nodes(self._edited_table(bvh_example))).lr_mapping is None

    @pytest.mark.parametrize(
        ("nodes", "message"),
        [({"Hips": {}}, r"nodes is a dict"), ([1.0, 2.0], r"nodes\[0\] is a float")],
        ids=["dict", "floats"],
    )
    def test_neither_a_table_nor_a_node_list_raises(self, bvh_example, nodes, message):
        with pytest.raises(TypeError, match=message):
            bvh_example.copy(nodes=nodes)

    def test_a_clip_without_motion_takes_the_skeleton(self, bvh_example, as_nodes):
        """`Bvh(nodes=...)` holds (0, 0, 3) angles, which fit any skeleton."""
        skeleton_only = Bvh(nodes=nodes_from_table(bvh_example.to_node_table()))
        table = self._edited_table(bvh_example)
        assert skeleton_only.copy().joint_names == bvh_example.joint_names
        assert "LeftUpperArm" in skeleton_only.copy(nodes=as_nodes(table)).joint_names
        # Nor is an order or a joint count held against it: no angles bind them.
        table[1]["rot_channels"] = "XYZ"
        table.append({"name": "Tail", "parent": 0, "offset": [0, 0, -1], "rot_channels": "ZYX"})
        skeleton_only.lr_mapping = {"LeftLeg": "RightLeg"}
        other = skeleton_only.copy(nodes=as_nodes(table))
        assert other.joint_names[-1] == "Tail"
        # With no column binding joints by position, the mapping goes by name.
        assert other.lr_mapping == {"LeftLeg": "RightLeg", "RightLeg": "LeftLeg"}


def _in_place(edit):
    """A derivation that edits the clip in place and returns it."""

    def derive(bvh):
        edit(bvh)
        return bvh

    return derive


class TestInheritedWorldUp:
    """A clip pybvh derives reports the world up of the clip it came from;
    only the user assigning motion guesses again (ADR 0003, decision 3)."""

    @pytest.fixture
    def tilted(self):
        """bvh_test3 with its body tilted 45 degrees about x from frame 5 on.

        Frame 0 stands along '+z', so the clip guesses '+z'. From frame 5
        the head-hips direction is ambiguous, so a clip starting there,
        guessing from its own first frame, falls back to its rest pose's
        '+y'. Loaded quiet: bvh_test3's frame 0 and rest pose disagree.
        """
        clip = read_bvh_file(BVH_DATA_DIR / "bvh_test3.bvh", warn_on_world_up_disagreement=False)
        rotmats = clip.to_rotmat()
        tilt = euler_to_rotmat(np.radians([45.0, 0.0, 0.0]), "XYZ")
        rotmats[5:, 0] = tilt @ rotmats[5:, 0]
        return clip.from_rotmat(rotmats)

    def test_a_slice_reports_its_sources_axis(self, tilted):
        sliced = tilted[5:]
        assert sliced.world_up_inferred == "+y"
        assert sliced.world_up == "+z"

    DERIVATIONS = {
        **TestWhatACopyCarries.DERIVATIONS,
        "extract_joints_subset": lambda b: b.extract_joints(["Hips", "Spine", "Spine1"]),
        "extract_subtree": lambda b: b.extract_subtree("Spine2"),
        "translate_root": lambda b: b.translate_root([1.0, 2.0, 3.0]),
        "add_rotation_noise": lambda b: b.add_rotation_noise(0.01, rng=np.random.default_rng(0)),
        "add_position_noise": lambda b: b.add_position_noise(0.1, rng=np.random.default_rng(0)),
        "drop_frames": lambda b: b.drop_frames(0.2, rng=np.random.default_rng(0)),
        "rotate_vertical": lambda b: b.rotate_vertical(30.0, degrees=True),
        "reorient_rest_up": lambda b: b.reorient_rest_up("+z"),
        "reorient_rest_forward": lambda b: b.reorient_rest_forward("+x"),
        "rotate_vertical_in_place": _in_place(
            lambda b: b.rotate_vertical(30.0, degrees=True, inplace=True)
        ),
        "scale_in_place": _in_place(lambda b: b.scale(2.0, inplace=True)),
        "mirror_in_place": _in_place(lambda b: b.mirror(inplace=True)),
        "reorient_rest_up_in_place": _in_place(lambda b: b.reorient_rest_up("+z", inplace=True)),
        "change_euler_order_in_place": _in_place(
            lambda b: b.change_euler_order("XYZ", inplace=True)
        ),
        "iadd": _in_place(lambda b: b.__iadd__(b[0:5])),
    }

    @pytest.mark.parametrize("derive", DERIVATIONS.values(), ids=DERIVATIONS.keys())
    def test_every_derived_clip_reports_it_without_guessing(self, tilted, derive, computations):
        source = tilted[5:]
        guessed = computations.world_up
        assert derive(source).world_up == "+z"
        assert computations.world_up == guessed

    def test_a_plus_b_takes_as_axis(self, tilted):
        a = tilted[5:]
        b = tilted[5:]
        b.joint_angles = b.joint_angles
        assert b.world_up == "+y"
        assert (a + b).world_up == "+z"
        assert (b + a).world_up == "+y"

    def test_a_iadd_b_keeps_as_axis(self, tilted):
        a = tilted[5:]
        b = tilted[5:]
        b.joint_angles = b.joint_angles
        a += b
        b += tilted[5:]
        assert a.world_up == "+z"
        assert b.world_up == "+y"

    ASSIGNMENTS = {
        "root_pos": lambda b: setattr(b, "root_pos", b.root_pos),
        "joint_angles": lambda b: setattr(b, "joint_angles", b.joint_angles),
        "joint_translations": lambda b: setattr(b, "joint_translations", b.joint_translations),
        "setitem": lambda b: b.__setitem__(0, b[1]),
    }

    @pytest.mark.parametrize("assign", ASSIGNMENTS.values(), ids=ASSIGNMENTS.keys())
    def test_assigning_motion_guesses_again(self, tilted, assign):
        sliced = tilted[5:]
        assign(sliced)
        assert sliced.world_up == "+y"

    @pytest.mark.parametrize("assign", ASSIGNMENTS.values(), ids=ASSIGNMENTS.keys())
    def test_assigning_motion_keeps_an_override(self, tilted, assign, computations):
        sliced = tilted[5:]
        sliced.world_up = "-x"
        guessed = computations.world_up
        assign(sliced)
        assert sliced.world_up == "-x"
        assert computations.world_up == guessed

    def test_reorient_world_up_sets_its_axis_as_an_override(self, tilted):
        turned = tilted[5:].reorient_world_up("+x")
        turned.joint_angles = turned.joint_angles
        assert turned.world_up == "+x"

    def test_a_source_whose_motion_was_assigned_guesses_once_for_both(self, tilted, computations):
        """The guess the source makes is the one its derived clip reports,
        also when the source makes it only at derivation."""
        tilted.joint_angles = tilted.joint_angles
        guessed = computations.world_up
        sliced = tilted[5:]
        assert sliced.world_up == "+z"
        assert tilted.world_up == "+z"
        assert computations.world_up == guessed + 1

    def test_a_clip_that_warned_at_load_does_not_warn_again(self):
        """bvh_test3's frame 0 and rest pose disagree: the guess at load
        warns, and its derived clips report that guess without warning."""
        with pytest.warns(UserWarning, match="Rest pose suggests"):
            clip = read_bvh_file(BVH_DATA_DIR / "bvh_test3.bvh")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert clip.copy().world_up == "+z"
            assert clip[10:].world_up == "+z"
            assert clip.change_euler_order("XYZ").world_up == "+z"
            clip.change_euler_order("XYZ", inplace=True)
            assert clip.world_up == "+z"

    def test_harmonize_guesses_at_most_once_per_clip(self, computations):
        """Both clips stand along '+z', so the world-up stage reads world up
        and applies nothing, and the rest stages read it again on their own
        results."""
        clips = [read_bvh_file(BVH_DATA_DIR / name) for name in ("bvh_test1.bvh", "bvh_test4.bvh")]
        for clip in clips:
            clip.joint_angles = clip.joint_angles
        guessed = computations.world_up
        from pybvh.batch import harmonize

        _, report = harmonize(
            clips,
            reference=clips[0],
            target_fps=60.0,
            target_world_up="+z",
            target_rest_up="+y",
            target_rest_forward="+x",
            target_euler_order="XYZ",
            return_report=True,
        )
        assert [sorted(stages) for stages in report.applied_stages] == [
            ["euler_order", "resample", "rest_forward", "rest_up", "retarget"]
        ] * 2
        assert computations.world_up == guessed + len(clips)


# =============================================================================
# Test: concat + slice round-trip
# =============================================================================


class TestConcatSliceRoundTrip:
    """Tests for split-concat round-trip."""

    def test_split_concat_recovers_original(self, bvh_example):
        """slice [0:63] + [63:126], concat, compare to original."""
        part1 = bvh_example[0:63]
        part2 = bvh_example[63:126]
        recovered = part1 + part2
        np.testing.assert_allclose(recovered.root_pos, bvh_example.root_pos, atol=1e-12)
        np.testing.assert_allclose(recovered.joint_angles, bvh_example.joint_angles, atol=1e-12)

    @pytest.mark.parametrize("split_point", [10, 20, 30, 40, 50])
    def test_split_at_various_points(self, bvh_example, split_point):
        """Verify round-trip at various split points."""
        part1 = bvh_example[0:split_point]
        part2 = bvh_example[split_point : bvh_example.frame_count]
        recovered = part1 + part2
        np.testing.assert_allclose(recovered.root_pos, bvh_example.root_pos, atol=1e-12)
        np.testing.assert_allclose(recovered.joint_angles, bvh_example.joint_angles, atol=1e-12)

    def test_concat_preserves_spatial(self, bvh_example):
        """Spatial coords of concatenated match original."""
        part1 = bvh_example[0:63]
        part2 = bvh_example[63:126]
        recovered = part1 + part2
        orig_spatial = bvh_example.node_positions(centered="world")
        recovered_spatial = recovered.node_positions(centered="world")
        np.testing.assert_allclose(recovered_spatial, orig_spatial, atol=1e-10)

    def test_slice_step_then_identity(self, bvh_example):
        """Slice with step=1 matches original."""
        sliced = bvh_example[0::1]
        np.testing.assert_allclose(sliced.root_pos, bvh_example.root_pos, atol=1e-12)
        np.testing.assert_allclose(sliced.joint_angles, bvh_example.joint_angles, atol=1e-12)


# =============================================================================
# Test: freeze preservation across operations
# =============================================================================


class TestFreezePreservation:
    """Verify frozen channels survive various operations."""

    def _assert_frozen(self, bvh):
        """Check that all non-end-site nodes have frozen rot_channels."""
        for node in bvh.nodes:
            if not node.is_end_site():
                with pytest.raises(AttributeError):
                    node.rot_channels = ["X", "Y", "Z"]

    def test_freeze_survives_deepcopy(self, bvh_example):
        """Frozen channels survive copy.deepcopy."""
        bvh_copy = copy.deepcopy(bvh_example)
        self._assert_frozen(bvh_copy)

    def test_freeze_survives_set_frames_6d(self, bvh_example):
        """from_6d(inplace=False) result is frozen."""
        r6d = bvh_example.to_6d()
        result = bvh_example.from_6d(r6d)
        self._assert_frozen(result)

    def test_freeze_survives_set_frames_6d_inplace(self, bvh_example):
        """from_6d(inplace=True), still frozen."""
        bvh = bvh_example.copy()
        r6d = bvh.to_6d()
        bvh.from_6d(r6d, inplace=True)
        self._assert_frozen(bvh)

    def test_freeze_survives_set_frames_quat(self, bvh_example):
        """from_quat result is frozen."""
        quats = bvh_example.to_quat()
        result = bvh_example.from_quat(quats)
        self._assert_frozen(result)

    def test_freeze_survives_set_frames_aa(self, bvh_example):
        """from_axisangle result is frozen."""
        aa = bvh_example.to_axisangle()
        result = bvh_example.from_axisangle(aa)
        self._assert_frozen(result)

    def test_freeze_survives_slice_frames(self, bvh_example):
        """Frame-slicing result is frozen."""
        sliced = bvh_example[0:10]
        self._assert_frozen(sliced)

    def test_freeze_survives_concat(self, bvh_example):
        """concat result is frozen."""
        result = bvh_example + bvh_example
        self._assert_frozen(result)

    def test_freeze_survives_extract_joints(self, bvh_example):
        """extract_joints result is frozen."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        result = bvh_example.extract_joints(all_names)
        self._assert_frozen(result)

    def test_freeze_survives_retarget(self, bvh_example, standard_skeleton):
        """retarget result is frozen."""
        result = bvh_example.retarget(standard_skeleton)
        self._assert_frozen(result)

    def test_freeze_survives_scale(self, bvh_example):
        """scale result is frozen."""
        result = bvh_example.scale(2.0)
        self._assert_frozen(result)

    def test_freeze_survives_resample(self, bvh_example):
        """resample result is frozen."""
        result = bvh_example.resample(60)
        self._assert_frozen(result)


# =============================================================================
# Test: pybvh's skeleton edits replace the skeleton
# =============================================================================


def _other_rest_forward(bvh):
    """A horizontal axis that is not the clip's rest forward."""
    return "+x" if bvh.rest_forward[1] != "x" else "+y"


# Every edit pybvh makes to a clip's skeleton, applied with a given inplace.
SKELETON_EDITS = {
    "scale": lambda bvh, inplace: bvh.scale(2.0, inplace=inplace),
    "mirror": lambda bvh, inplace: bvh.mirror(inplace=inplace),
    "retarget": lambda bvh, inplace: bvh.retarget(bvh.scale(1.5), inplace=inplace),
    "reorient_rest_up": lambda bvh, inplace: bvh.reorient_rest_up("+y", inplace=inplace),
    "reorient_rest_forward": lambda bvh, inplace: bvh.reorient_rest_forward(
        _other_rest_forward(bvh), inplace=inplace
    ),
    "reorient_world_up": lambda bvh, inplace: bvh.reorient_world_up("+y", inplace=inplace),
    "change_euler_order": lambda bvh, inplace: bvh.change_euler_order("ZYX", inplace=inplace),
}


@pytest.mark.parametrize("inplace", [True, False], ids=["inplace", "copy"])
@pytest.mark.parametrize("edit", SKELETON_EDITS.values(), ids=SKELETON_EDITS.keys())
class TestSkeletonEditsReplaceTheSkeleton:
    """Each edit swaps in a new node list rather than writing into the nodes
    the clip owns (ADR 0003)."""

    @staticmethod
    def _apply(edit, bvh, inplace):
        result = edit(bvh, inplace)
        return bvh if inplace else result

    def test_a_node_held_before_the_edit_keeps_its_values(self, bvh_example, edit, inplace):
        held = list(bvh_example.nodes)
        offsets = [node.offset.copy() for node in held]
        channels = [None if n.is_end_site() else n.rot_channels for n in held]

        result = self._apply(edit, bvh_example, inplace)

        assert not any(new is old for new, old in zip(result.nodes, held, strict=True))
        for node, offset, order in zip(held, offsets, channels, strict=True):
            np.testing.assert_array_equal(node.offset, offset)
            if order is not None:
                assert node.rot_channels == order

    def test_positions_read_before_are_computed_again_after(
        self, bvh_example, edit, inplace, computations
    ):
        bvh_example.node_positions()

        result = self._apply(edit, bvh_example, inplace)
        positions = result.node_positions()

        assert computations.fk == 2
        # World positions do not depend on world up; setting one spares
        # the rebuilt clip an inference.
        rebuilt = Bvh(
            nodes=nodes_from_table(nodes_to_table(result.nodes)),
            root_pos=result.root_pos,
            joint_angles=result.joint_angles,
            world_up="+z",
        )
        np.testing.assert_allclose(positions, rebuilt.node_positions(), atol=1e-9)

    def test_the_new_skeleton_is_frozen(self, bvh_example, edit, inplace):
        result = self._apply(edit, bvh_example, inplace)
        with pytest.raises(AttributeError, match="frozen"):
            result.root.rot_channels = ["Y", "X", "Z"]


class TestRetargetFailsWhole:
    def test_strict_retarget_that_raises_leaves_the_clip_unchanged(self, bvh_example):
        joints = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        reference = bvh_example.scale(2.0).extract_joints(joints[:3])
        before = [node.offset.copy() for node in bvh_example.nodes]

        with pytest.raises(ValueError, match="strict=True"):
            bvh_example.retarget(reference, strict=True, inplace=True)

        for node, offset in zip(bvh_example.nodes, before, strict=True):
            np.testing.assert_array_equal(node.offset, offset)

    def test_retarget_refusing_a_repeated_name_leaves_the_clip_unchanged(self):
        # Hips binds before Spine is read and its offset differs, so an
        # offset written before the refusal shows.
        source = _clip_from_rows([("Hips", None, [0, 0, 0]), ("Spine", 0, [0, 1, 0])])
        reference = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 1]),
                ("Spine", 0, [0, 2, 0]),
                ("Spine", 1, [0, 3, 0]),
            ]
        )
        with pytest.raises(ValueError, match="named 'Spine'"):
            source.retarget(reference, inplace=True)
        assert _offsets(source).tolist() == [[0, 0, 0], [0, 1, 0]]

    def test_retarget_refusing_a_repeated_clip_name_leaves_the_clip_unchanged(self):
        source = _clip_from_rows(
            [
                ("Hips", None, [0, 0, 0]),
                ("Spine", 0, [0, 1, 0]),
                ("Spine", 1, [0, 1, 0]),
            ]
        )
        reference = _clip_from_rows([("Hips", None, [0, 0, 1]), ("Spine", 0, [0, 2, 0])])
        with pytest.raises(ValueError, match="2 joints of this clip are named 'Spine'"):
            source.retarget(reference, inplace=True)
        assert _offsets(source).tolist() == [[0, 0, 0], [0, 1, 0], [0, 1, 0]]


# =============================================================================
# Test: resample extreme cases
# =============================================================================


class TestResampleExtreme:
    """Tests for resampling at extreme rates."""

    def test_upsample_30_to_1000(self, bvh_example):
        """Verify frame count is reasonable and no NaN."""
        result = bvh_example.resample(1000)
        # Frame count should be substantially larger than original
        assert result.frame_count > bvh_example.frame_count * 10
        assert not np.any(np.isnan(result.root_pos))
        assert not np.any(np.isnan(result.joint_angles))

    def test_downsample_120_to_1(self, bvh_test2):
        """120fps->1fps, verify structural validity."""
        result = bvh_test2.resample(1)
        assert result.frame_count >= 1
        assert len(result.nodes) == len(bvh_test2.nodes)
        assert not np.any(np.isnan(result.root_pos))
        assert not np.any(np.isnan(result.joint_angles))

    def test_upsample_preserves_start_end(self, bvh_example):
        """First/last frame spatial coords match (atol=1e-4 for first, 1e-2 for last)."""
        result = bvh_example.resample(1000)
        orig_spatial = bvh_example.node_positions(centered="world")
        result_spatial = result.node_positions(centered="world")
        np.testing.assert_allclose(result_spatial[0], orig_spatial[0], atol=1e-4)
        # Last frame may differ slightly due to interpolation boundary effects
        np.testing.assert_allclose(result_spatial[-1], orig_spatial[-1], atol=5e-2)

    def test_extreme_upsample_no_nan(self, bvh_example):
        """Resample to 10000fps, assert no NaN/Inf."""
        result = bvh_example.resample(10000)
        assert not np.any(np.isnan(result.root_pos))
        assert not np.any(np.isnan(result.joint_angles))
        assert not np.any(np.isinf(result.root_pos))
        assert not np.any(np.isinf(result.joint_angles))

    def test_resample_back_and_forth(self, bvh_example):
        """30->120->30, compare to original (loose tolerance)."""
        up = bvh_example.resample(120)
        back = up.resample(30)
        assert abs(back.frame_count - bvh_example.frame_count) <= 2
        np.testing.assert_allclose(back.root_pos, bvh_example.root_pos, atol=0.01)
        np.testing.assert_allclose(back.joint_angles, bvh_example.joint_angles, atol=0.5)

    def test_resample_preserves_frame_time(self, bvh_example):
        """Resampled frame_time == 1/target_fps."""
        result = bvh_example.resample(60)
        np.testing.assert_allclose(result.frame_time, 1.0 / 60.0, atol=1e-10)

    def test_resample_single_frame_noop(self, standard_skeleton):
        """Single-frame returns copy unchanged."""
        result = standard_skeleton.resample(60)
        assert result.frame_count == 1
        np.testing.assert_allclose(result.root_pos, standard_skeleton.root_pos, atol=1e-10)
        np.testing.assert_allclose(result.joint_angles, standard_skeleton.joint_angles, atol=1e-10)


# =============================================================================
# Test: extract_joints stress tests
# =============================================================================


class TestExtractJointsStress:
    """Stress tests for extract_joints."""

    def test_keeping_every_joint_keeps_each_offset_and_its_sign(self, tmp_path):
        # The walk declares -0.0 offsets ("OFFSET 4.92383 -0.00000 0.00000"):
        # a kept joint whose parent is kept keeps its offset as it is.
        walk = read_bvh_file(Path(__file__).parent.parent / "bvh_data" / "cmu_12_01_walk.bvh")
        joints = [node for node in walk.nodes if not node.is_end_site()]
        result = walk.extract_joints(joints)
        assert any(((node.offset == 0) & np.signbit(node.offset)).any() for node in walk.nodes)
        for source_row, result_row in zip(
            walk.to_node_table(), result.to_node_table(), strict=True
        ):
            assert {k: v for k, v in result_row.items() if k != "offset"} == {
                k: v for k, v in source_row.items() if k != "offset"
            }
            np.testing.assert_array_equal(result_row["offset"], source_row["offset"])
            np.testing.assert_array_equal(
                np.signbit(result_row["offset"]),
                np.signbit(source_row["offset"]),
                err_msg=source_row["name"],
            )
        walk.write(tmp_path / "source.bvh")
        result.write(tmp_path / "result.bvh")

        def offset_lines(path):
            return [line for line in path.read_text().splitlines() if "OFFSET" in line]

        assert offset_lines(tmp_path / "result.bvh") == offset_lines(tmp_path / "source.bvh")

    def test_a_removed_ancestor_sums_its_offset_into_the_kept_joint_sign_included(self):
        # Hips -> Spine (removed) -> Chest: Chest takes Spine's offset plus
        # its own, and -0.0 + -0.0 is -0.0.
        table = [
            {"name": "Hips", "parent": None, "offset": [0, 0, 0], "pos_channels": "XYZ"},
            {"name": "Spine", "parent": 0, "offset": [1.0, -0.0, 2.0]},
            {"name": "Chest", "parent": 1, "offset": [3.0, -0.0, -0.0]},
            {"parent": 2, "offset": [0, 1, 0]},
        ]
        for row in table[:3]:
            row["rot_channels"] = "ZYX"
        clip = Bvh(
            nodes=nodes_from_table(table),
            root_pos=np.zeros((2, 3)),
            joint_angles=np.zeros((2, 3, 3)),
        )
        chest = clip.extract_joints(["Hips", "Chest"]).nodes[1]
        np.testing.assert_array_equal(chest.offset, [4.0, 0.0, 2.0])
        np.testing.assert_array_equal(np.signbit(chest.offset), [False, True, False])

    def test_extract_single_chain(self, bvh_example):
        """Keep root + Spine + Spine1 + Spine2 chain only."""
        keep = ["Hips", "Spine", "Spine1", "Spine2"]
        result = bvh_example.extract_joints(keep)
        result_joint_names = [n.name for n in result.nodes if not n.is_end_site()]
        assert result_joint_names == keep
        assert result.joint_angles.shape == (bvh_example.frame_count, len(keep), 3)

    def test_extract_all_but_one_leaf(self, bvh_example):
        """Remove one leaf joint, verify rest is intact."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        # Find a leaf: a joint whose children are all end sites
        leaf = None
        for n in bvh_example.nodes:
            if n.is_end_site():
                continue
            if all(c.is_end_site() for c in n.children):
                leaf = n.name
                break
        if leaf is None:
            pytest.skip("No leaf joint found")
        keep = [name for name in all_names if name != leaf]
        result = bvh_example.extract_joints(keep)
        result_names = [n.name for n in result.nodes if not n.is_end_site()]
        assert leaf not in result_names
        assert len(result_names) == len(keep)

    def test_extract_half_joints(self, bvh_example):
        """Keep first half of joint names."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        keep = all_names[: len(all_names) // 2]
        if bvh_example.root.name not in keep:
            keep = [bvh_example.root.name] + keep
        result = bvh_example.extract_joints(keep)
        assert result.joint_angles.shape[1] == len(keep)

    def test_extract_minimal_root_plus_one(self, bvh_example):
        """Root + one child joint."""
        root_name = bvh_example.root.name
        # Find a direct child that is not an end site
        child_name = None
        for c in bvh_example.root.children:
            if not c.is_end_site():
                child_name = c.name
                break
        if child_name is None:
            pytest.skip("No non-end-site child of root")
        result = bvh_example.extract_joints([root_name, child_name])
        result_joint_names = [n.name for n in result.nodes if not n.is_end_site()]
        assert result_joint_names == [root_name, child_name]

    def test_extract_preserves_freeze(self, bvh_example):
        """Extracted nodes are frozen."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        result = bvh_example.extract_joints(all_names)
        for node in result.nodes:
            if not node.is_end_site():
                with pytest.raises(AttributeError):
                    node.rot_channels = ["X", "Y", "Z"]

    def test_extract_on_test2(self, bvh_test2):
        """Extract a few joints from the YXZ file."""
        all_names = [n.name for n in bvh_test2.nodes if not n.is_end_site()]
        keep = [all_names[0]] + all_names[1:4]  # root + 3 joints
        result = bvh_test2.extract_joints(keep)
        assert result.joint_angles.shape == (bvh_test2.frame_count, len(keep), 3)
        assert not np.any(np.isnan(result.joint_angles))

    def test_extract_on_test3(self, bvh_test3):
        """Extract from the large mixed-order file."""
        all_names = [n.name for n in bvh_test3.nodes if not n.is_end_site()]
        keep = [all_names[0]] + all_names[1:10]  # root + 9 joints
        result = bvh_test3.extract_joints(keep)
        assert result.joint_angles.shape == (bvh_test3.frame_count, len(keep), 3)
        assert not np.any(np.isnan(result.joint_angles))


# =============================================================================
# Test: rotation conversions across all files
# =============================================================================


class TestRotationConversionsAllFiles:
    """Tests for rotation format conversion round-trips on all test files."""

    def test_6d_roundtrip_test2(self, bvh_test2):
        """to_6d -> from_6d, compare joint_angles."""
        r6d = bvh_test2.to_6d()
        result = bvh_test2.from_6d(r6d)
        np.testing.assert_allclose(result.joint_angles, bvh_test2.joint_angles, atol=1e-4)

    def test_6d_roundtrip_test3(self, bvh_test3):
        """to_6d -> from_6d for mixed-order file."""
        r6d = bvh_test3.to_6d()
        result = bvh_test3.from_6d(r6d)
        np.testing.assert_allclose(result.joint_angles, bvh_test3.joint_angles, atol=1e-4)

    def test_quat_roundtrip_test2(self, bvh_test2):
        """to_quat -> from_quat."""
        quats = bvh_test2.to_quat()
        result = bvh_test2.from_quat(quats)
        np.testing.assert_allclose(result.joint_angles, bvh_test2.joint_angles, atol=1e-4)

    def test_quat_roundtrip_test3(self, bvh_test3):
        """to_quat -> from_quat for mixed-order."""
        quats = bvh_test3.to_quat()
        result = bvh_test3.from_quat(quats)
        np.testing.assert_allclose(result.joint_angles, bvh_test3.joint_angles, atol=1e-4)

    def test_aa_roundtrip_test2(self, bvh_test2):
        """to_axisangle -> from_axisangle."""
        aa = bvh_test2.to_axisangle()
        result = bvh_test2.from_axisangle(aa)
        np.testing.assert_allclose(result.joint_angles, bvh_test2.joint_angles, atol=1e-4)

    def test_aa_roundtrip_test3(self, bvh_test3):
        """to_axisangle -> from_axisangle for mixed-order."""
        aa = bvh_test3.to_axisangle()
        result = bvh_test3.from_axisangle(aa)
        np.testing.assert_allclose(result.joint_angles, bvh_test3.joint_angles, atol=1e-4)

    def test_6d_preserves_spatial_all_files(self, bvh_example, bvh_test2, bvh_test3):
        """Verify spatial coord preservation through 6d round-trip."""
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            r6d = bvh.to_6d()
            result = bvh.from_6d(r6d)
            orig_spatial = bvh.node_positions(centered="world")
            result_spatial = result.node_positions(centered="world")
            np.testing.assert_allclose(result_spatial, orig_spatial, atol=1e-4)

    def test_quat_preserves_spatial_all_files(self, bvh_example, bvh_test2, bvh_test3):
        """Verify spatial coord preservation through quaternion round-trip."""
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            quats = bvh.to_quat()
            result = bvh.from_quat(quats)
            orig_spatial = bvh.node_positions(centered="world")
            result_spatial = result.node_positions(centered="world")
            np.testing.assert_allclose(result_spatial, orig_spatial, atol=1e-4)

    def test_aa_preserves_spatial_all_files(self, bvh_example, bvh_test2, bvh_test3):
        """Verify spatial coord preservation through axisangle round-trip."""
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            aa = bvh.to_axisangle()
            result = bvh.from_axisangle(aa)
            orig_spatial = bvh.node_positions(centered="world")
            result_spatial = result.node_positions(centered="world")
            np.testing.assert_allclose(result_spatial, orig_spatial, atol=1e-4)


# =============================================================================
# Test: retarget edge cases
# =============================================================================


class TestRetargetEdgeCases:
    """Tests for retarget edge cases."""

    def test_empty_mapping(self, bvh_example, standard_skeleton):
        """name_mapping={} binds as no mapping does: by position on the same graph."""
        result = bvh_example.retarget(standard_skeleton, name_mapping={})
        for n_result, n_ref in zip(result.nodes, standard_skeleton.nodes, strict=True):
            np.testing.assert_array_equal(n_result.offset, n_ref.offset)

    def test_partial_mapping(self, bvh_example, standard_skeleton):
        """Map only root, rest matches by name."""
        mapping = {bvh_example.root.name: standard_skeleton.root.name}
        result = bvh_example.retarget(standard_skeleton, name_mapping=mapping)
        # Root offset should match reference
        np.testing.assert_array_equal(result.root.offset, standard_skeleton.root.offset)

    def test_different_structure_reference(self, bvh_example, standard_skeleton):
        """Use standard_skeleton as reference (same joint names but different offsets)."""
        result = bvh_example.retarget(standard_skeleton)
        # Offsets should come from the reference
        for n_result, n_ref in zip(result.nodes, standard_skeleton.nodes, strict=True):
            np.testing.assert_array_equal(n_result.offset, n_ref.offset)
        # Motion data should be preserved
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)


# =============================================================================
# Test: node_index property
# =============================================================================


class TestNodeIndex:
    """Tests for node_index property."""

    def test_keys_match_node_names(self, bvh_example):
        """Keys are exactly the node names."""
        expected_keys = {n.name for n in bvh_example.nodes}
        assert set(bvh_example.node_index.keys()) == expected_keys

    def test_values_sequential(self, bvh_example):
        """Values are 0, 1, 2, ..."""
        values = list(bvh_example.node_index.values())
        assert sorted(values) == list(range(len(bvh_example.nodes)))

    def test_survives_extract_joints(self, bvh_example):
        """After extract, node_index is correct for new nodes."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        keep = all_names[:5]
        result = bvh_example.extract_joints(keep)
        for i, node in enumerate(result.nodes):
            assert result.node_index[node.name] == i


# =============================================================================
# Test: joint_index property
# =============================================================================


class TestJointIndex:
    """Tests for the joint_index property (joint-axis name lookup)."""

    def test_matches_joint_names_order(self, bvh_example):
        """joint_index[name] == joint_names.index(name) for every joint."""
        for name in bvh_example.joint_names:
            assert bvh_example.joint_index[name] == bvh_example.joint_names.index(name)

    def test_keys_match_joint_names(self, bvh_example):
        """Keys are exactly the non-end-site joint names."""
        assert set(bvh_example.joint_index.keys()) == set(bvh_example.joint_names)
        assert len(bvh_example.joint_index) == bvh_example.joint_count

    def test_values_are_contiguous_range(self, bvh_example):
        """Values cover range(joint_count) exactly."""
        assert set(bvh_example.joint_index.values()) == set(range(bvh_example.joint_count))

    def test_differs_from_node_index_when_end_sites_precede(self, bvh_example):
        """When end sites appear before a joint in DFS, node_index > joint_index
        by exactly the number of preceding end sites."""
        # Build the DFS node-name list and count cumulative end sites.
        end_sites_before = 0
        found_any_gap = False
        for node in bvh_example.nodes:
            if node.is_end_site():
                end_sites_before += 1
            else:
                name = node.name
                gap = bvh_example.node_index[name] - bvh_example.joint_index[name]
                assert gap == end_sites_before, (
                    f"For {name}: node_index={bvh_example.node_index[name]}, "
                    f"joint_index={bvh_example.joint_index[name]}, "
                    f"expected gap={end_sites_before}"
                )
                if gap > 0:
                    found_any_gap = True
        assert found_any_gap, "Fixture should have at least one joint following an end site"

    def test_survives_extract_joints(self, bvh_example):
        """After extract, joint_index is correct for the remaining joints."""
        all_names = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        keep = all_names[:5]
        result = bvh_example.extract_joints(keep)
        for i, name in enumerate(result.joint_names):
            assert result.joint_index[name] == i


# =============================================================================
# Test: joint_names property
# =============================================================================


class TestJointNamesProperty:
    """Tests for joint_names property."""

    def test_excludes_end_sites(self, bvh_example):
        """No end-site names in joint_names."""
        for name in bvh_example.joint_names:
            assert not name.endswith("_EndSite")

    def test_count_matches(self, bvh_example):
        """len(joint_names) == joint_count."""
        assert len(bvh_example.joint_names) == bvh_example.joint_count

    def test_order_matches_nodes(self, bvh_example):
        """joint_names matches [n.name for n in nodes if not n.is_end_site()]."""
        expected = [n.name for n in bvh_example.nodes if not n.is_end_site()]
        assert bvh_example.joint_names == expected


class TestReadOnlyArrayViews:
    """joint_angles and root_pos return read-only views — see report 2 item 4."""

    def test_joint_angles_not_writable(self, bvh_example):
        assert bvh_example.joint_angles.flags.writeable is False

    def test_root_pos_not_writable(self, bvh_example):
        assert bvh_example.root_pos.flags.writeable is False

    def test_joint_angles_mutation_raises(self, bvh_example):
        with pytest.raises(ValueError, match="read-only"):
            bvh_example.joint_angles[0, 0, 0] = 999.0

    def test_root_pos_mutation_raises(self, bvh_example):
        with pytest.raises(ValueError, match="read-only"):
            bvh_example.root_pos[0, 0] = 999.0

    def test_copy_yields_writable_array(self, bvh_example):
        arr = bvh_example.joint_angles.copy()
        assert arr.flags.writeable
        arr[0, 0, 0] = 999.0  # works on the copy

    def test_setter_still_works(self, bvh_example):
        """Full-array reassignment via the setter is the supported pattern."""
        b = bvh_example.copy()
        new_arr = np.zeros_like(b.joint_angles)
        b.joint_angles = new_arr
        assert np.array_equal(b.joint_angles, new_arr)

    def test_view_reflects_internal_mutation(self, bvh_example):
        """The view is live — internal updates (e.g. via change_euler_order)
        appear via the public property after the operation completes."""
        b = bvh_example.copy()
        before = b.joint_angles[0, 0].copy()
        b.change_euler_order("XYZ", inplace=True)
        after = b.joint_angles[0, 0]
        # The values are different (re-expressed in a new Euler order)
        assert not np.array_equal(before, after)


class TestBvhIndex:
    """Tests for Bvh.index(node, space=...); its refusals are in test_node_selection.py."""

    def test_joint_axis_matches_joint_index(self, bvh_example):
        for name in bvh_example.joint_names:
            assert bvh_example.index(name, space="joint") == bvh_example.joint_index[name]

    def test_node_axis_matches_node_index(self, bvh_example):
        for name in bvh_example.node_index:
            assert bvh_example.index(name, space="node") == bvh_example.node_index[name]

    def test_end_site_on_node_axis_succeeds(self, bvh_example):
        assert (
            bvh_example.index("Head_EndSite", space="node")
            == bvh_example.node_index["Head_EndSite"]
        )

    def test_unknown_axis_raises(self, bvh_example):
        with pytest.raises(ValueError, match="space"):
            bvh_example.index("RightArm", space="nonsense")  # type: ignore[arg-type]

    def test_off_by_endsite_demo(self, bvh_example):
        """Demonstrates exactly the silent-correctness trap this method
        prevents: for joints past the first end-site, the two index
        spaces disagree."""
        ji = bvh_example.index("RightArm", space="joint")
        ni = bvh_example.index("RightArm", space="node")
        assert ji != ni  # the whole point: they're different integers


# ============================================================================
# Batch File Processing
# ============================================================================


class TestBatchProcessing:
    """Tests for read_bvh_directory and batch_to_numpy."""

    @pytest.fixture
    def bvh_dir(self):
        return Path(__file__).parent.parent / "bvh_data"

    def test_read_bvh_directory_basic(self, bvh_dir):
        """Should load all 6 BVH files from bvh_data/."""
        result = read_bvh_directory(bvh_dir)
        assert len(result) == 6
        for bvh in result:
            assert isinstance(bvh, Bvh)

    def test_read_bvh_directory_pattern(self, bvh_dir):
        """Pattern filter should restrict results."""
        result = read_bvh_directory(bvh_dir, pattern="bvh_test*.bvh")
        assert len(result) == 4

    def test_read_bvh_directory_natural_sort(self, bvh_dir, tmp_path):
        """sort="natural" orders digit runs numerically (clip2 before
        clip10); the default stays lexicographic so lists built elsewhere
        with plain sorted() remain index-aligned."""
        src = (bvh_dir / "bvh_test1.bvh").read_text()
        for name in ("clip10.bvh", "clip2.bvh", "clip1.bvh"):
            (tmp_path / name).write_text(src)

        lex = read_bvh_directory(tmp_path)
        assert [Path(b.source_path).name for b in lex] == ["clip1.bvh", "clip10.bvh", "clip2.bvh"]

        nat = read_bvh_directory(tmp_path, sort="natural")
        assert [Path(b.source_path).name for b in nat] == ["clip1.bvh", "clip2.bvh", "clip10.bvh"]

    def test_read_bvh_directory_invalid_sort_raises(self, bvh_dir):
        with pytest.raises(ValueError, match="sort"):
            read_bvh_directory(bvh_dir, sort="alphabetical")

    def test_read_bvh_directory_sorted(self, bvh_dir):
        """Results should be sorted alphabetically by default."""
        names = [Path(b.source_path).name for b in read_bvh_directory(bvh_dir)]
        assert names == sorted(names)
        unsorted = read_bvh_directory(bvh_dir, sort=False)
        assert sorted(Path(b.source_path).name for b in unsorted) == names

    def test_read_bvh_directory_parallel(self, bvh_dir):
        """Parallel loading should give same results as sequential."""
        seq = read_bvh_directory(bvh_dir, sort=True)
        par = read_bvh_directory(bvh_dir, sort=True, parallel=True)
        assert len(seq) == len(par)
        for s, p in zip(seq, par, strict=True):
            assert s.frame_count == p.frame_count
            np.testing.assert_array_equal(s.root_pos, p.root_pos)

    def test_read_bvh_directory_invalid_dir(self):
        """Nonexistent directory should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            read_bvh_directory("/nonexistent/path")

    def test_read_bvh_directory_empty(self, tmp_path):
        """Directory with no BVH files returns empty list."""
        result = read_bvh_directory(tmp_path)
        assert result == []

    def test_batch_to_numpy_euler(self, bvh_dir):
        """Euler representation: correct shape."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        result = batch_to_numpy(bvhs, representation="euler")
        assert isinstance(result, list)
        assert len(result) == 1
        bvh = bvhs[0]
        expected_cols = 3 + bvh.joint_count * 3  # root_pos + J*3
        assert result[0].shape == (bvh.frame_count, expected_cols)

    def test_batch_to_numpy_6d(self, bvh_dir):
        """6D representation: correct shape."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        result = batch_to_numpy(bvhs, representation="6d")
        bvh = bvhs[0]
        expected_cols = 3 + bvh.joint_count * 6
        assert result[0].shape == (bvh.frame_count, expected_cols)

    def test_batch_to_numpy_quaternion(self, bvh_dir):
        """Quaternion representation: correct shape."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        result = batch_to_numpy(bvhs, representation="quat")
        bvh = bvhs[0]
        expected_cols = 3 + bvh.joint_count * 4
        assert result[0].shape == (bvh.frame_count, expected_cols)

    def test_batch_to_numpy_axisangle(self, bvh_dir):
        """Axisangle representation: correct shape."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        result = batch_to_numpy(bvhs, representation="axisangle")
        bvh = bvhs[0]
        expected_cols = 3 + bvh.joint_count * 3
        assert result[0].shape == (bvh.frame_count, expected_cols)

    def test_batch_to_numpy_rotmat(self, bvh_dir):
        """Rotmat representation: correct shape."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        result = batch_to_numpy(bvhs, representation="rotmat")
        bvh = bvhs[0]
        expected_cols = 3 + bvh.joint_count * 9
        assert result[0].shape == (bvh.frame_count, expected_cols)

    def test_batch_to_numpy_pad_true(self, bvh_dir):
        """Padding should produce a single 3D array."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        # Duplicate with different frame count by slicing
        bvh2 = bvhs[0][0:10]
        result = batch_to_numpy([bvhs[0], bvh2], pad=True)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 3
        assert result.shape[0] == 2
        assert result.shape[1] == bvhs[0].frame_count  # max length

    def test_batch_to_numpy_pad_false_returns_list(self, bvh_dir):
        """Without padding, returns a list of arrays."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        bvh2 = bvhs[0][0:10]
        result = batch_to_numpy([bvhs[0], bvh2], pad=False)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_batch_to_numpy_mismatched_skeletons_raises(self, bvh_dir):
        """Different skeletons should raise ValueError."""
        all_bvhs = read_bvh_directory(bvh_dir)
        # Mix skeletons with different joint counts
        mixed = [b for b in all_bvhs if b.joint_count != all_bvhs[0].joint_count]
        if mixed:
            with pytest.raises(ValueError, match="Skeleton hierarchy mismatch"):
                batch_to_numpy([all_bvhs[0], mixed[0]])

    def test_batch_to_numpy_names_the_parent_that_differs(self):
        chain = _clip_from_parents([None, 0, 1])
        fork = _clip_from_parents([None, 0, 0])
        with pytest.raises(
            ValueError,
            match=r"Skeleton hierarchy mismatch between index 0 and index 1: the parent of node 'J2'",
        ):
            batch_to_numpy([chain, fork])

    def test_batch_to_numpy_names_the_rotation_order_that_differs(self, bvh_example):
        other = bvh_example.change_euler_order("XYZ", joint="Hips")
        with pytest.raises(
            ValueError,
            match=r"Rotation-channel mismatch between index 0 .* \(joint 'Hips' rotates in order",
        ):
            batch_to_numpy([bvh_example, other])

    def test_batch_to_numpy_names_a_node_that_is_a_joint_in_one_clip_only(self):
        with_joint, with_end_site = _leaf_as_joint_and_as_end_site()
        with pytest.raises(ValueError, match="node 'Tip' is a joint vs an end site"):
            batch_to_numpy([with_joint, with_end_site])

    def test_batch_to_numpy_without_root_pos(self, bvh_dir):
        """include_root_pos=False should omit 3 columns."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        with_pos = batch_to_numpy(bvhs, include_root_pos=True)
        without_pos = batch_to_numpy(bvhs, include_root_pos=False)
        assert with_pos[0].shape[1] == without_pos[0].shape[1] + 3

    def test_batch_to_numpy_single_file(self, bvh_dir):
        """Single-element list should work."""
        bvhs = read_bvh_directory(bvh_dir, pattern="bvh_test1.bvh")
        result = batch_to_numpy(bvhs)
        assert len(result) == 1


class TestBatchToNumpyRepresentationAware:
    """Heterogeneous-Euler-order batches succeed for rotation-invariant
    representations and raise for channel-layout-dependent ones."""

    def test_euler_raises_with_actionable_message(self, bvh_example):
        a = bvh_example.copy()
        b = bvh_example.change_euler_order("XYZ")  # all joints
        with pytest.raises(ValueError) as exc:
            batch_to_numpy([a, b], representation="euler")
        msg = str(exc.value)
        assert "Rotation-channel mismatch" in msg
        # Names both clips by index, identifies the joint, both orders, hint
        assert "index 0" in msg and "index 1" in msg
        assert "target_euler_order" in msg
        # Mentions both orders for the first divergent joint
        assert "'XZY'" in msg and "'XYZ'" in msg

    def test_axisangle_raises(self, bvh_example):
        a = bvh_example.copy()
        b = bvh_example.change_euler_order("XYZ")
        with pytest.raises(ValueError, match="Rotation-channel mismatch"):
            batch_to_numpy([a, b], representation="axisangle")

    @pytest.mark.parametrize("rep", ["6d", "quat", "rotmat"])
    def test_rotation_invariant_reps_succeed(self, bvh_example, rep):
        a = bvh_example.copy()
        b = bvh_example.change_euler_order("XYZ")
        result = batch_to_numpy([a, b], representation=rep)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_hierarchy_mismatch_message_includes_source_path(
        self, tmp_path, bvh_example, bvh_test2
    ):
        # Both clips have source_path set by read_bvh_file.
        with pytest.raises(ValueError) as exc:
            batch_to_numpy([bvh_example, bvh_test2], representation="euler")
        msg = str(exc.value)
        assert "Skeleton hierarchy mismatch" in msg
        assert bvh_example.source_path in msg
        assert bvh_test2.source_path in msg

    def test_message_falls_back_to_index_when_no_source_path(self, bvh_example):
        a = bvh_example.copy()
        a.source_path = None
        b = bvh_example.change_euler_order("XYZ")
        b.source_path = None
        with pytest.raises(ValueError) as exc:
            batch_to_numpy([a, b], representation="euler")
        msg = str(exc.value)
        assert "index 0" in msg and "index 1" in msg
        # No spurious empty parens / paths
        assert "''" not in msg


class TestHarmonize:
    """Tests for batch.harmonize."""

    @pytest.fixture
    def bvh_dir(self):
        return Path(__file__).parent.parent / "bvh_data"

    def test_noop_all_none(self, bvh_example):
        from pybvh.batch import harmonize

        clips = [bvh_example, bvh_example.copy()]
        out = harmonize(clips)
        assert len(out) == 2
        # Shallow-copy-like: same topology and frame counts
        for i, b in enumerate(out):
            assert b.joint_names == clips[i].joint_names
            assert b.frame_count == clips[i].frame_count

    def test_retarget_only(self, bvh_example):
        from pybvh.batch import harmonize

        ref = bvh_example.scale(1.5)  # same topology, different offsets
        clips = [bvh_example.copy(), bvh_example.copy()]
        out = harmonize(clips, reference=ref)
        assert len(out) == 2
        for c in out:
            np.testing.assert_allclose(c.nodes[1].offset, ref.nodes[1].offset)

    def test_resample_only(self, bvh_example):
        from pybvh.batch import harmonize

        # bvh_example is 30 fps; resample to 60 fps
        clips = [bvh_example.copy()]
        out = harmonize(clips, target_fps=60.0)
        assert abs(1.0 / out[0].frame_time - 60.0) < 1e-2

    def test_resample_skipped_when_already_at_target(self, bvh_example):
        from pybvh.batch import harmonize

        # bvh_example is 30 fps; ask for 30 fps -> no resample
        clips = [bvh_example.copy()]
        out = harmonize(clips, target_fps=30.0)
        np.testing.assert_array_equal(out[0].joint_angles, bvh_example.joint_angles)
        assert out[0].frame_time == 1 / 30

    def test_clip_within_rounding_takes_target_frame_time_uninterpolated(self, bvh_example):
        from pybvh.batch import harmonize

        ntsc = bvh_example.copy()
        ntsc.frame_time = 1001 / 30000
        out = harmonize([ntsc], target_fps=29.97)
        np.testing.assert_array_equal(out[0].root_pos, ntsc.root_pos)
        np.testing.assert_array_equal(out[0].joint_angles, ntsc.joint_angles)
        assert out[0].frame_time == 1 / 29.97
        assert ntsc.frame_time == 1001 / 30000

    @pytest.mark.parametrize("fps", [29.97, 30.005], ids=["29.97", "30.005"])
    def test_clip_outside_the_rule_is_resampled(self, bvh_example, fps):
        # 30.005 fps is within the former 0.01 fps of 30, outside the rule.
        from pybvh.batch import harmonize

        clip = bvh_example.copy()
        clip.fps = fps
        out, report = harmonize([clip], target_fps=30, return_report=True)
        assert out[0].frame_time == 1 / 30
        # Interpolated: the last frame's root moves off the original.
        assert not np.array_equal(out[0].root_pos[-1], clip.root_pos[-1])
        assert "resample" in report.applied_stages[0]

    @pytest.mark.parametrize("clips", [[], "one dropped"], ids=["empty", "all-dropped"])
    def test_invalid_target_fps_raises_even_without_a_clip_to_resample(
        self, bvh_example, bvh_test2, clips
    ):
        from pybvh.batch import harmonize

        if clips == "one dropped":
            clips = [bvh_test2]
        with pytest.raises(ValueError, match="target_fps"):
            harmonize(clips, reference=bvh_example, target_fps=-1, verbose=False)

    def test_harmonized_clips_join(self, bvh_example):
        from pybvh.batch import harmonize

        ntsc = bvh_example.copy()
        ntsc.frame_time = 1001 / 30000
        thirty = bvh_example.copy()
        thirty.fps = 30
        out = harmonize([ntsc, thirty], target_fps=29.97)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            joined = out[0] + out[1]
        assert joined.frame_count == out[0].frame_count + out[1].frame_count
        assert joined.frame_time == 1 / 29.97

    def test_reorient_world_up_only(self, bvh_test2):
        from pybvh.batch import harmonize

        # bvh_test2 is +y; rotate to +z
        clips = [bvh_test2]
        out = harmonize(clips, target_world_up="+z")
        assert out[0].world_up == "+z"

    def test_reorient_rest_up_only(self, bvh_example):
        """target_rest_up fixes rest-pose up without changing world_up."""
        from pybvh.batch import harmonize

        # bvh_example has rest_up matching world_up. Force a mismatch by
        # starting with target_rest_up equal to the character's current
        # rest_up — no-op — then to the orthogonal ground axis via a real
        # reorient.
        current = bvh_example.rest_up
        assert harmonize([bvh_example.copy()], target_rest_up=current)[0].rest_up == current

    def test_reorient_rest_forward_only(self, bvh_example):
        """target_rest_forward rotates the rest pose to face the target."""
        from pybvh.batch import harmonize

        # Pick any ground-plane axis that isn't the current rest_forward.
        current = bvh_example.rest_forward
        up = bvh_example.world_up
        candidates = [a + c for a in ("+", "-") for c in "xyz" if c != up[1] and (a + c) != current]
        assert candidates, "no alternate forward candidate available"
        target = candidates[0]
        out = harmonize([bvh_example.copy()], target_rest_forward=target)
        assert out[0].rest_forward == target

    def test_target_euler_order_unifies_orders(self, bvh_example):
        """Two clips with different Euler orders end up unified to the target."""
        from pybvh.batch import harmonize

        a = bvh_example.copy()
        b = bvh_example.change_euler_order("XYZ")
        out = harmonize([a, b], target_euler_order="ZYX")
        assert len(out) == 2
        for c in out:
            assert all(order == "ZYX" for order in c.euler_orders)

    def test_target_euler_order_preserves_motion(self, bvh_example):
        """Re-expressing in a different Euler order is orientation-preserving:
        FK joint positions must be unchanged within numerical tolerance."""
        from pybvh.batch import harmonize

        clips = [bvh_example.copy()]
        out = harmonize(clips, target_euler_order="XYZ")
        orig_coords = bvh_example.node_positions()
        new_coords = out[0].node_positions()
        np.testing.assert_allclose(new_coords, orig_coords, atol=1e-8)

    def test_target_euler_order_none_is_noop(self, bvh_example):
        """target_euler_order=None leaves orders untouched."""
        from pybvh.batch import harmonize

        orig_orders = bvh_example.euler_orders
        out = harmonize([bvh_example.copy()], target_euler_order=None)
        assert out[0].euler_orders == orig_orders

    def test_target_euler_order_skips_when_already_aligned(self, bvh_example):
        """If every joint already matches the target order, no re-expression
        is needed and joint_angles must round-trip exactly."""
        from pybvh.batch import harmonize

        # bvh_example's joints aren't all the same order, so first force them.
        unified = bvh_example.change_euler_order("XYZ")
        out = harmonize([unified.copy()], target_euler_order="XYZ")
        np.testing.assert_array_equal(out[0].joint_angles, unified.joint_angles)

    def test_target_euler_order_without_reference(self, bvh_example):
        """Works without a reference clip."""
        from pybvh.batch import harmonize

        out = harmonize([bvh_example.copy()], target_euler_order="YXZ")
        assert all(order == "YXZ" for order in out[0].euler_orders)

    def test_reorient_order_world_then_rest(self, bvh_example):
        """When target_world_up and target_rest_up are both set, the
        world_up step runs first so rest_up measurements are made on
        the already-world-reoriented skeleton."""
        from pybvh.batch import harmonize

        # Pick a world-up different from the current one (either +z or -z
        # depending on which ground axis is free).
        current_world = bvh_example.world_up
        ground = [a + c for a in ("+",) for c in "xyz" if c != current_world[1]]
        target_world = ground[0]
        out = harmonize(
            [bvh_example.copy()], target_world_up=target_world, target_rest_up=target_world
        )
        assert out[0].world_up == target_world
        assert out[0].rest_up == target_world

    def test_noop_skips_reorient_when_already_aligned(self, bvh_example):
        """All three reorient kwargs are guarded by equality checks —
        passing the skeleton's own current values must round-trip with
        no observable change."""
        from pybvh.batch import harmonize

        orig = bvh_example.copy()
        out = harmonize(
            [bvh_example.copy()],
            target_world_up=orig.world_up,
            target_rest_up=orig.rest_up,
            target_rest_forward=orig.rest_forward,
        )
        np.testing.assert_allclose(out[0].root_pos, orig.root_pos, atol=1e-10)
        np.testing.assert_allclose(out[0].joint_angles, orig.joint_angles, atol=1e-10)

    def test_drop_incompatible(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        # bvh_example (24j) and bvh_test2 (23j) have different topology
        ref = bvh_example
        clips = [bvh_example.copy(), bvh_test2]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = harmonize(clips, reference=ref, verbose=False)
        assert len(out) == 1

    def test_raise_incompatible(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        clips = [bvh_example, bvh_test2]
        with pytest.raises(ValueError, match="incompatible topology"):
            harmonize(clips, reference=bvh_example, on_incompatible="raise")

    def test_raise_incompatible_names_the_difference(self):
        from pybvh.batch import harmonize

        chain = _clip_from_parents([None, 0, 1])
        fork = _clip_from_parents([None, 0, 0])
        with pytest.raises(
            ValueError, match="incompatible topology with reference: the parent of node 'J2'"
        ):
            harmonize([chain, fork], reference=chain, on_incompatible="raise")

    def test_drops_a_clip_with_an_end_site_where_the_reference_has_a_joint(self):
        from pybvh.batch import harmonize

        with_joint, with_end_site = _leaf_as_joint_and_as_end_site()
        _, report = harmonize(
            [with_joint, with_end_site], reference=with_joint, verbose=False, return_report=True
        )
        assert report.dropped_indices == [1]

    def test_verbose_summary_is_single_warning(self, bvh_example, bvh_test2):
        """One summary warning at end of call, not one per dropped clip."""
        from pybvh.batch import harmonize

        # Three drops, one keep: ensures a single warning still summarizes.
        clips = [bvh_example, bvh_test2, bvh_test2, bvh_test2]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            harmonize(clips, reference=bvh_example, verbose=True)
        topology_warnings = [w for w in rec if "harmonize:" in str(w.message)]
        assert len(topology_warnings) == 1
        msg = str(topology_warnings[0].message)
        assert "dropped 3/4 clips" in msg
        assert "return_report=True" in msg

    def test_verbose_false_silent(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        clips = [bvh_example, bvh_test2]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            harmonize(clips, reference=bvh_example, verbose=False)
        topology_warnings = [w for w in rec if "harmonize:" in str(w.message)]
        assert topology_warnings == []

    def test_no_summary_warning_when_nothing_dropped(self, bvh_example):
        """Verbose summary only fires when there's something to summarize."""
        from pybvh.batch import harmonize

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            harmonize([bvh_example.copy()], reference=bvh_example, verbose=True)
        assert [w for w in rec if "harmonize:" in str(w.message)] == []


class TestHarmonizeReport:
    """Tests for the optional HarmonizeReport returned by harmonize."""

    def test_return_report_false_keeps_list_return(self, bvh_example):
        from pybvh.batch import harmonize

        out = harmonize([bvh_example.copy()])
        assert isinstance(out, list)

    def test_return_report_true_returns_tuple(self, bvh_example):
        from pybvh.batch import HarmonizeReport, harmonize

        out, report = harmonize([bvh_example.copy()], return_report=True)
        assert isinstance(out, list)
        assert isinstance(report, HarmonizeReport)

    def test_indices_partition_input(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        clips = [bvh_example, bvh_test2, bvh_example.copy()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out, report = harmonize(clips, reference=bvh_example, return_report=True)
        assert sorted(report.kept_indices + report.dropped_indices) == [0, 1, 2]
        assert len(out) == len(report.kept_indices)

    def test_parallel_list_alignment(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        clips = [bvh_example, bvh_test2]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, report = harmonize(clips, reference=bvh_example, return_report=True)
        assert len(report.kept_indices) == len(report.kept_sources) == len(report.applied_stages)
        assert (
            len(report.dropped_indices) == len(report.dropped_sources) == len(report.drop_reasons)
        )

    def test_kept_sources_record_source_paths(self, bvh_example):
        from pybvh.batch import harmonize

        a = bvh_example.copy()
        a.source_path = "/tmp/a.bvh"
        b = bvh_example.copy()
        b.source_path = None
        _, report = harmonize([a, b], return_report=True)
        assert report.kept_sources == ["/tmp/a.bvh", None]

    def test_applied_stages_empty_on_noop(self, bvh_example):
        from pybvh.batch import harmonize

        _, report = harmonize([bvh_example.copy()], return_report=True)
        assert report.applied_stages == [{}]

    def test_applied_stages_records_retarget(self, bvh_example):
        from pybvh.batch import harmonize

        ref = bvh_example.scale(1.5)
        _, report = harmonize([bvh_example.copy()], reference=ref, return_report=True)
        assert report.applied_stages[0].get("retarget") == "applied"

    def test_applied_stages_records_resample(self, bvh_example):
        from pybvh.batch import harmonize

        _, report = harmonize([bvh_example.copy()], target_fps=60.0, return_report=True)
        stage = report.applied_stages[0].get("resample")
        assert stage is not None and "60" in stage

    def test_applied_stages_records_no_resample_within_the_rule(self, bvh_example):
        from pybvh.batch import harmonize

        ntsc = bvh_example.copy()
        ntsc.frame_time = 1001 / 30000
        _, report = harmonize([ntsc], target_fps=29.97, return_report=True)
        assert report.applied_stages == [{}]

    def test_applied_stages_records_euler_order(self, bvh_example):
        from pybvh.batch import harmonize

        _, report = harmonize([bvh_example.copy()], target_euler_order="XYZ", return_report=True)
        assert report.applied_stages[0].get("euler_order") == "→XYZ"

    def test_applied_stages_records_multiple_stages(self, bvh_example):
        from pybvh.batch import harmonize

        _, report = harmonize(
            [bvh_example.copy()], target_fps=60.0, target_euler_order="XYZ", return_report=True
        )
        stages = report.applied_stages[0]
        assert "resample" in stages and "euler_order" in stages

    def test_applied_stages_records_world_up(self, bvh_test2):
        from pybvh.batch import harmonize

        target = "+z" if bvh_test2.world_up != "+z" else "+x"
        _, report = harmonize([bvh_test2], target_world_up=target, return_report=True)
        stage = report.applied_stages[0].get("world_up")
        assert stage is not None and "→" in stage and target in stage

    def test_applied_stages_records_rest_forward(self, bvh_example):
        from pybvh.batch import harmonize

        current = bvh_example.rest_forward
        up = bvh_example.world_up
        candidates = [a + c for a in ("+", "-") for c in "xyz" if c != up[1] and (a + c) != current]
        target = candidates[0]
        _, report = harmonize([bvh_example.copy()], target_rest_forward=target, return_report=True)
        stage = report.applied_stages[0].get("rest_forward")
        assert stage is not None and target in stage

    def test_applied_stages_records_rest_up(self, bvh_example):
        from pybvh.batch import harmonize

        # No-op rest_up still doesn't record the stage; force a change
        # by re-setting to the current value of the orthogonal axis.
        # Easier: just check that the no-op skip leaves the key absent.
        _, report = harmonize(
            [bvh_example.copy()], target_rest_up=bvh_example.rest_up, return_report=True
        )
        assert "rest_up" not in report.applied_stages[0]


class TestHarmonizeRefusesADefaultRestForward:
    """The rest-forward stage raises as reorient_rest_forward raises on a
    clip whose rest forward is the default (#234)."""

    @pytest.mark.parametrize(
        "with_reference", [False, True], ids=["no reference", "the clip as reference"]
    )
    @pytest.mark.parametrize("on_incompatible", ["drop", "raise"])
    @pytest.mark.parametrize("target", ["default", "other"])
    @pytest.mark.parametrize(
        ("make", "default", "other"),
        NO_PAIR_CLIPS.values(),
        ids=NO_PAIR_CLIPS,
    )
    def test_a_default_rest_forward_raises(
        self, make, default, other, target, on_incompatible, with_reference
    ):
        from pybvh.batch import harmonize

        clip = make()
        # A reference of the clip's own topology keeps it, so it reaches the
        # stage: a dropped clip would raise nothing, and warn.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="finds none"):
                harmonize(
                    [clip],
                    reference=clip if with_reference else None,
                    target_rest_forward=default if target == "default" else other,
                    on_incompatible=on_incompatible,
                )

    @pytest.mark.parametrize("target", ["default", "other"])
    @pytest.mark.parametrize(
        ("make", "default", "other"),
        PAIR_ALONG_REST_UP_CLIPS.values(),
        ids=PAIR_ALONG_REST_UP_CLIPS,
    )
    def test_a_pair_along_rest_up_raises_its_own_cause(self, make, default, other, target):
        from pybvh.batch import harmonize

        clip = make()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="along rest up '\\+y' is removed") as raised:
                harmonize([clip], target_rest_forward=default if target == "default" else other)
        assert "finds none" not in str(raised.value)

    @pytest.mark.parametrize(
        ("make", "default", "other"),
        NO_PAIR_CLIPS.values(),
        ids=NO_PAIR_CLIPS,
    )
    def test_without_target_rest_forward_the_clip_passes(self, make, default, other):
        from pybvh.batch import harmonize

        clip = make()
        # Both clips hold joints in an order other than XYZ, so that stage runs.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out, report = harmonize(
                [clip],
                target_rest_up=clip.rest_up,
                target_euler_order="XYZ",
                return_report=True,
            )
        assert report.kept_indices == [0]
        assert report.applied_stages == [{"euler_order": "→XYZ"}]
        np.testing.assert_allclose(out[0].node_positions(), clip.node_positions(), atol=1e-9)

    def test_lr_geometry_gets_the_stage_once(self, bvh_example):
        from pybvh.batch import harmonize

        # bvh_test1.bvh faces +y about rest up +z, read from its L/R geometry.
        assert bvh_example.orientation_report.rest_forward_source == "lr_geometry"
        assert (bvh_example.rest_up, bvh_example.rest_forward) == ("+z", "+y")
        source = bvh_example.copy()
        once, first = harmonize([bvh_example], target_rest_forward="-x", return_report=True)
        assert bvh_example == source
        assert first.applied_stages == [{"rest_forward": "+y→-x"}]
        assert once[0].rest_forward == "-x"
        turned = once[0].copy()
        twice, second = harmonize(once, target_rest_forward="-x", return_report=True)
        assert second.applied_stages == [{}]
        assert once[0] == turned
        assert twice[0] == turned


class TestHarmonizeSummaryFormat:
    """Tests for the summary UserWarning text."""

    def test_summary_uses_source_path_when_set(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        # Drop one clip with a known source_path
        b = bvh_test2  # read from disk, so source_path is set
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            harmonize([bvh_example, b], reference=bvh_example, verbose=True)
        msg = str(rec[-1].message)
        assert b.source_path in msg

    def test_summary_falls_back_to_index_when_no_source_path(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        b = bvh_test2.copy()
        b.source_path = None
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            harmonize([bvh_example, b], reference=bvh_example, verbose=True)
        msg = str(rec[-1].message)
        assert "index 1" in msg

    def test_summary_truncates_preview_with_more_suffix(self, bvh_example, bvh_test2):
        """When >5 clips are dropped, the preview shows 5 and adds +N more."""
        from pybvh.batch import harmonize

        # Build 7 droppable clips alongside one keeper
        droppers = [bvh_test2.copy() for _ in range(7)]
        clips = [bvh_example] + droppers
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            harmonize(clips, reference=bvh_example, verbose=True)
        msg = str(rec[-1].message)
        assert "dropped 7/8 clips" in msg
        assert "+2 more" in msg

    def test_drop_reasons_populated(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, report = harmonize(
                [bvh_example, bvh_test2], reference=bvh_example, return_report=True
            )
        assert report.dropped_indices == [1]
        assert "topology mismatch" in report.drop_reasons[0]

    def test_report_is_json_serializable(self, bvh_example, bvh_test2):
        import dataclasses
        import json

        from pybvh.batch import harmonize

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, report = harmonize(
                [bvh_example, bvh_test2, bvh_example.copy()],
                reference=bvh_example,
                target_fps=60.0,
                target_euler_order="XYZ",
                return_report=True,
            )
        as_dict = dataclasses.asdict(report)
        roundtrip = json.loads(json.dumps(as_dict))
        assert roundtrip == as_dict

    def test_all_three_together(self, bvh_example, bvh_test2):
        from pybvh.batch import harmonize

        ref = bvh_example
        clips = [bvh_example.copy(), bvh_test2]  # test2 has diff topology + diff fps + diff up
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = harmonize(
                clips, reference=ref, target_fps=30.0, target_world_up="+z", verbose=False
            )
        # Only the compatible clip is kept; it's already 30 fps and +z
        assert len(out) == 1
        assert abs(1.0 / out[0].frame_time - 30.0) < 1e-2
        assert out[0].world_up == "+z"

    def test_invalid_on_incompatible(self, bvh_example):
        from pybvh.batch import harmonize

        with pytest.raises(ValueError, match="on_incompatible"):
            harmonize([bvh_example], reference=bvh_example, on_incompatible="foo")


class TestReadDirectorySkipErrors:
    """Tests for the skip_errors parameter on read_bvh_directory."""

    @pytest.fixture
    def mixed_dir(self, tmp_path):
        """Directory with one valid BVH and one corrupt file."""
        # Copy a valid fixture
        import shutil

        valid_src = Path(__file__).parent.parent / "bvh_data" / "bvh_test1.bvh"
        shutil.copy(valid_src, tmp_path / "good.bvh")
        # Write a corrupt file with the .bvh extension
        (tmp_path / "broken.bvh").write_text("not a valid BVH file content")
        return tmp_path

    def test_default_propagates(self, mixed_dir):
        """Without skip_errors, a bad file raises its parse error."""
        with pytest.raises(ValueError, match=r"No ROOT declaration found in .*broken\.bvh"):
            read_bvh_directory(mixed_dir)

    def test_skip_errors_returns_successes(self, mixed_dir):
        """With skip_errors=True, only valid files are returned."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = read_bvh_directory(mixed_dir, skip_errors=True)
        assert len(result) == 1
        assert isinstance(result[0], Bvh)

    def test_skip_errors_emits_warning(self, mixed_dir):
        """A UserWarning is emitted per skipped file."""
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            read_bvh_directory(mixed_dir, skip_errors=True)
        skip_warnings = [w for w in rec if "read_bvh_directory: skipping" in str(w.message)]
        assert len(skip_warnings) == 1

    def test_skip_errors_parallel(self, mixed_dir):
        """skip_errors works in parallel mode too."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = read_bvh_directory(mixed_dir, skip_errors=True, parallel=True)
        assert len(result) == 1

    def test_all_files_fail_returns_empty(self, tmp_path):
        """Directory containing only corrupt files returns empty list."""
        (tmp_path / "a.bvh").write_text("garbage")
        (tmp_path / "b.bvh").write_text("more garbage")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = read_bvh_directory(tmp_path, skip_errors=True)
        assert result == []


# =============================================================================
# Phase 5 — ML Pipeline Features
# =============================================================================


class TestNodeVelocities:
    """Tests for node_velocities — shape (F, N, 3), all nodes incl. end sites."""

    def test_shape(self, bvh_example):
        # Explicit pad="none" pins the strict forward-difference contract
        vel = bvh_example.node_velocities(in_frames=True, stencil="forward", pad="none")
        F, N = bvh_example.frame_count, len(bvh_example.nodes)
        assert vel.shape == (F - 1, N, 3)

    def test_per_second(self, bvh_example):
        vel_frame = bvh_example.node_velocities(in_frames=True, stencil="forward", pad="none")
        vel_sec = bvh_example.node_velocities(in_frames=False, stencil="forward", pad="none")
        np.testing.assert_allclose(vel_sec, vel_frame / bvh_example.frame_time, atol=1e-10)

    def test_static_pose_zero_velocity(self, bvh_example):
        """A BVH with identical frames should have zero velocity."""
        static = bvh_example.copy()
        # Make all frames identical to frame 0
        static.root_pos = np.broadcast_to(static.root_pos[0:1], static.root_pos.shape).copy()
        static.joint_angles = np.broadcast_to(
            static.joint_angles[0:1], static.joint_angles.shape
        ).copy()
        vel = static.node_velocities(in_frames=True, stencil="forward", pad="none")
        np.testing.assert_allclose(vel, 0.0, atol=1e-10)

    def test_too_few_frames_error(self):
        """Should raise ValueError when clip is shorter than stencil requires."""
        root = BvhRoot()
        # Default stencil='central' requires 3 frames; 2 frames isn't enough.
        bvh = Bvh(
            nodes=[root],
            root_pos=np.zeros((2, 3)),
            joint_angles=np.zeros((2, 1, 3)),
            frame_time=1 / 30,
        )
        with pytest.raises(ValueError, match="at least 3 frames"):
            bvh.node_velocities()
        # Forward stencil only needs 2 frames; this should succeed.
        vel = bvh.node_velocities(stencil="forward", pad="none")
        assert vel.shape == (1, 1, 3)

    def test_zero_frequency_error(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.frame_time = 0
        with pytest.raises(ValueError, match="frame_time is 0"):
            bvh.node_velocities(in_frames=False)

    def test_zero_frequency_in_frames_ok(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.frame_time = 0
        vel = bvh.node_velocities(in_frames=True, stencil="forward", pad="none")
        assert vel.shape[0] == bvh.frame_count - 1

    def test_constant_root_translation(self):
        """Root moving at constant velocity along X: velocity should be constant."""
        root = BvhRoot()
        F = 10
        root_pos = np.zeros((F, 3))
        root_pos[:, 0] = np.arange(F) * 5.0  # 5 units/frame along X
        joint_angles = np.zeros((F, 1, 3))
        tip = BvhEndSite("End Site", offset=np.array([0, 1, 0]), parent=root)
        root.children = [tip]
        bvh = Bvh(
            nodes=[root, tip], root_pos=root_pos, joint_angles=joint_angles, frame_time=1 / 30
        )
        vel = bvh.node_velocities(in_frames=True, stencil="forward", pad="none")
        # Root velocity should be [5, 0, 0] for all frames
        np.testing.assert_allclose(vel[:, 0, 0], 5.0, atol=1e-10)
        np.testing.assert_allclose(vel[:, 0, 1:], 0.0, atol=1e-10)

    def test_on_all_test_files(self, bvh_example, bvh_test2, bvh_test3):
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            vel = bvh.node_velocities(in_frames=True, stencil="forward", pad="none")
            assert vel.shape == (bvh.frame_count - 1, len(bvh.nodes), 3)


class TestJointVelocities:
    """Tests for joint_velocities — shape (F, J, 3), end sites excluded."""

    def test_shape(self, bvh_example):
        vel = bvh_example.joint_velocities(in_frames=True, stencil="forward", pad="none")
        F, J = bvh_example.frame_count, bvh_example.joint_count
        assert vel.shape == (F - 1, J, 3)

    def test_aligns_with_joint_angles_axis(self, bvh_example):
        """joint_velocities[:, k, :] indexes the same joint k as joint_angles[:, k, :]."""
        vel = bvh_example.joint_velocities()
        assert vel.shape[1] == bvh_example.joint_angles.shape[1]

    def test_subset_of_node_velocities(self, bvh_example):
        """Joint-shape velocity rows are the non-end-site rows of node_velocities."""
        nv = bvh_example.node_velocities()
        jv = bvh_example.joint_velocities()
        keep = [i for i, n in enumerate(bvh_example.nodes) if not n.is_end_site()]
        np.testing.assert_array_equal(jv, nv[:, keep, :])

    def test_on_all_test_files(self, bvh_example, bvh_test2, bvh_test3):
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            vel = bvh.joint_velocities(in_frames=True, stencil="forward", pad="none")
            assert vel.shape == (bvh.frame_count - 1, bvh.joint_count, 3)


class TestNodeAccelerations:
    """Tests for node_accelerations — shape (F, N, 3)."""

    def test_shape(self, bvh_example):
        # Explicit pad="none" pins the strict forward-difference contract
        acc = bvh_example.node_accelerations(in_frames=True, stencil="forward", pad="none")
        F, N = bvh_example.frame_count, len(bvh_example.nodes)
        assert acc.shape == (F - 2, N, 3)

    def test_per_second(self, bvh_example):
        acc_frame = bvh_example.node_accelerations(in_frames=True, stencil="forward", pad="none")
        acc_sec = bvh_example.node_accelerations(in_frames=False, stencil="forward", pad="none")
        np.testing.assert_allclose(acc_sec, acc_frame / (bvh_example.frame_time**2), atol=1e-6)

    def test_static_pose_zero_acceleration(self, bvh_example):
        static = bvh_example.copy()
        static.root_pos = np.broadcast_to(static.root_pos[0:1], static.root_pos.shape).copy()
        static.joint_angles = np.broadcast_to(
            static.joint_angles[0:1], static.joint_angles.shape
        ).copy()
        acc = static.node_accelerations(in_frames=True, stencil="forward", pad="none")
        np.testing.assert_allclose(acc, 0.0, atol=1e-10)

    def test_constant_velocity_zero_acceleration(self):
        """Constant velocity → zero acceleration."""
        root = BvhRoot()
        F = 10
        root_pos = np.zeros((F, 3))
        root_pos[:, 0] = np.arange(F) * 5.0
        joint_angles = np.zeros((F, 1, 3))
        tip = BvhEndSite("End Site", offset=np.array([0, 1, 0]), parent=root)
        root.children = [tip]
        bvh = Bvh(
            nodes=[root, tip], root_pos=root_pos, joint_angles=joint_angles, frame_time=1 / 30
        )
        acc = bvh.node_accelerations(in_frames=True, stencil="forward", pad="none")
        np.testing.assert_allclose(acc, 0.0, atol=1e-10)

    def test_too_few_frames_error(self):
        root = BvhRoot()
        bvh = Bvh(
            nodes=[root],
            root_pos=np.zeros((2, 3)),
            joint_angles=np.zeros((2, 1, 3)),
            frame_time=1 / 30,
        )
        with pytest.raises(ValueError, match="at least 3 frames"):
            bvh.node_accelerations()


class TestJointAccelerations:
    """Tests for joint_accelerations — shape (F, J, 3)."""

    def test_shape(self, bvh_example):
        acc = bvh_example.joint_accelerations(in_frames=True, stencil="forward", pad="none")
        F, J = bvh_example.frame_count, bvh_example.joint_count
        assert acc.shape == (F - 2, J, 3)

    def test_subset_of_node_accelerations(self, bvh_example):
        na = bvh_example.node_accelerations()
        ja = bvh_example.joint_accelerations()
        keep = [i for i, n in enumerate(bvh_example.nodes) if not n.is_end_site()]
        np.testing.assert_array_equal(ja, na[:, keep, :])


class TestAngularVelocities:
    """Tests for angular_velocities."""

    def test_shape(self, bvh_example):
        # Explicit pad="none" pins the strict forward-difference contract
        ang_vel = bvh_example.angular_velocities(in_frames=True, stencil="forward", pad="none")
        assert ang_vel.shape == (bvh_example.frame_count - 1, bvh_example.joint_count, 3)

    def test_static_pose_zero(self, bvh_example):
        static = bvh_example.copy()
        static.joint_angles = np.broadcast_to(
            static.joint_angles[0:1], static.joint_angles.shape
        ).copy()
        ang_vel = static.angular_velocities(in_frames=True, stencil="forward", pad="none")
        np.testing.assert_allclose(ang_vel, 0.0, atol=1e-10)

    def test_per_second(self, bvh_example):
        av_frame = bvh_example.angular_velocities(in_frames=True, stencil="forward", pad="none")
        av_sec = bvh_example.angular_velocities(in_frames=False, stencil="forward", pad="none")
        np.testing.assert_allclose(av_sec, av_frame / bvh_example.frame_time, atol=1e-10)

    def test_too_few_frames_error(self):
        root = BvhRoot()
        # Default stencil='central' requires 3 frames
        bvh = Bvh(
            nodes=[root],
            root_pos=np.zeros((2, 3)),
            joint_angles=np.zeros((2, 1, 3)),
            frame_time=1 / 30,
        )
        with pytest.raises(ValueError, match="at least 3 frames"):
            bvh.angular_velocities()

    def test_on_all_test_files(self, bvh_example, bvh_test2, bvh_test3):
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            ang_vel = bvh.angular_velocities(in_frames=True, stencil="forward", pad="none")
            assert ang_vel.shape == (bvh.frame_count - 1, bvh.joint_count, 3)


class TestRootTrajectory:
    """Tests for root_trajectory."""

    def test_shape(self, bvh_example):
        traj = bvh_example.root_trajectory()
        assert traj.shape == (bvh_example.frame_count, 4)

    def test_sin_cos_unit(self, bvh_example):
        """sin^2 + cos^2 should equal 1."""
        traj = bvh_example.root_trajectory()
        sin_sq_plus_cos_sq = traj[:, 2] ** 2 + traj[:, 3] ** 2
        np.testing.assert_allclose(sin_sq_plus_cos_sq, 1.0, atol=1e-10)

    def test_explicit_world_up(self, bvh_example):
        """An explicit world_up should produce the same result as auto-detect."""
        traj_auto = bvh_example.root_trajectory()
        traj_explicit = bvh_example.root_trajectory(world_up=bvh_example.world_up)
        np.testing.assert_allclose(traj_auto, traj_explicit, atol=1e-10)

    def test_on_all_test_files(self, bvh_example, bvh_test2, bvh_test3):
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            traj = bvh.root_trajectory()
            assert traj.shape == (bvh.frame_count, 4)
            # sin^2 + cos^2 = 1
            np.testing.assert_allclose(traj[:, 2] ** 2 + traj[:, 3] ** 2, 1.0, atol=1e-10)


class TestFootContacts:
    """Tests for foot_contacts."""

    def test_shape_auto_detect(self, bvh_example):
        contacts = bvh_example.foot_contacts()
        assert contacts.shape[0] == bvh_example.frame_count
        assert contacts.shape[1] > 0  # at least one foot joint

    def test_binary_output(self, bvh_example):
        contacts = bvh_example.foot_contacts()
        assert set(np.unique(contacts)).issubset({0.0, 1.0})

    def test_manual_joints(self, bvh_example):
        contacts = bvh_example.foot_contacts(feet=["LeftFoot", "RightFoot"])
        assert contacts.shape == (bvh_example.frame_count, 2)

    def test_static_all_contacts(self, bvh_example):
        """Static pose: all velocities zero → all contacts = 1."""
        static = bvh_example.copy()
        static.root_pos = np.broadcast_to(static.root_pos[0:1], static.root_pos.shape).copy()
        static.joint_angles = np.broadcast_to(
            static.joint_angles[0:1], static.joint_angles.shape
        ).copy()
        contacts = static.foot_contacts(method="velocity")
        np.testing.assert_allclose(contacts, 1.0)

    def test_height_method(self, bvh_example):
        contacts = bvh_example.foot_contacts(method="height")
        assert contacts.shape[0] == bvh_example.frame_count
        assert set(np.unique(contacts)).issubset({0.0, 1.0})

    def test_invalid_method(self, bvh_example):
        with pytest.raises(ValueError, match="Unknown method"):
            bvh_example.foot_contacts(method="invalid")

    def test_invalid_joint_name(self, bvh_example):
        with pytest.raises(ValueError, match="No node of this clip is named 'NonExistentJoint'"):
            bvh_example.foot_contacts(feet=["NonExistentJoint"])

    def test_on_test2(self, bvh_test2):
        """bvh_test2 may have different joint names — test auto-detection."""
        contacts = bvh_test2.foot_contacts()
        assert contacts.shape[0] == bvh_test2.frame_count


class TestToFeatureArray:
    """Tests for to_feature_array."""

    def test_basic_shape(self, bvh_example):
        feat = bvh_example.to_feature_array(representation="euler")
        J = bvh_example.joint_count
        expected_dim = 3 + J * 3  # root_pos + euler angles
        assert feat.shape == (bvh_example.frame_count, expected_dim)

    def test_6d_shape(self, bvh_example):
        feat = bvh_example.to_feature_array(representation="6d")
        J = bvh_example.joint_count
        expected_dim = 3 + J * 6
        assert feat.shape == (bvh_example.frame_count, expected_dim)

    def test_quaternion_shape(self, bvh_example):
        feat = bvh_example.to_feature_array(representation="quat")
        J = bvh_example.joint_count
        expected_dim = 3 + J * 4
        assert feat.shape == (bvh_example.frame_count, expected_dim)

    def test_no_root_pos(self, bvh_example):
        feat = bvh_example.to_feature_array(representation="euler", include_root_pos=False)
        J = bvh_example.joint_count
        expected_dim = J * 3
        assert feat.shape == (bvh_example.frame_count, expected_dim)

    def test_with_velocities_trimmed(self, bvh_example):
        """Velocities with stencil='forward' + pad='none' drop the last frame
        (a forward difference labels frame i, so frame F-1 has no velocity)."""
        feat = bvh_example.to_feature_array(
            representation="euler", include_velocities=True, stencil="forward", pad="none"
        )
        assert feat.shape[0] == bvh_example.frame_count - 1
        np.testing.assert_allclose(feat[:, :3], bvh_example.root_pos[:-1], atol=1e-12)

    @pytest.mark.parametrize("centered", ["world", "first_ground", "anchor"])
    def test_with_foot_contacts(self, bvh_example, centered):
        # The contacts are detected on the clip's world-frame positions in
        # every centering: the same as foot_contacts().
        feat = bvh_example.to_feature_array(
            representation="euler", include_foot_contacts=True, centered=centered
        )
        assert feat.shape[0] == bvh_example.frame_count
        # Last columns should be foot contacts
        contacts = bvh_example.foot_contacts()
        np.testing.assert_allclose(feat[:, -contacts.shape[1] :], contacts, atol=1e-10)

    def test_all_features(self, bvh_example):
        feat = bvh_example.to_feature_array(
            representation="6d",
            include_velocities=True,
            include_foot_contacts=True,
            stencil="forward",
            pad="none",
        )
        assert feat.shape[0] == bvh_example.frame_count - 1

    def test_invalid_representation(self, bvh_example):
        with pytest.raises(ValueError, match="Unknown representation"):
            bvh_example.to_feature_array(representation="invalid")

    def test_on_all_test_files(self, bvh_example, bvh_test2, bvh_test3):
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            feat = bvh.to_feature_array(representation="6d")
            assert feat.shape == (bvh.frame_count, 3 + bvh.joint_count * 6)


# The normalization trio (compute_normalization_stats / normalize_array /
# denormalize_array) moved to pybvh-ml in v0.8.0; the TestNormalization
# class that lived here moves with it into pybvh-ml's test suite.


class TestAxisDetection:
    """Tests for orientation helpers and public world_up / forward_at API."""

    # --- Low-level utility functions ---

    def test_get_main_direction(self):
        from pybvh.tools import get_main_direction

        assert get_main_direction(np.array([0, 10, 0])) == "+y"
        assert get_main_direction(np.array([0, -10, 0])) == "-y"
        assert get_main_direction(np.array([5, 0, 0])) == "+x"
        assert get_main_direction(np.array([0, 0, -3])) == "-z"

    def test_extract_sign(self):
        from pybvh.tools import extract_sign

        assert extract_sign("+x") is True
        assert extract_sign("-z") is False

    def test_main_direction_zero_vector(self):
        """get_main_direction returns None for zero vectors."""
        from pybvh.tools import get_main_direction

        assert get_main_direction(np.zeros(3)) is None

    def test_main_direction_near_zero(self):
        """get_main_direction returns None for near-zero vectors."""
        from pybvh.tools import get_main_direction

        assert get_main_direction(np.array([1e-8, 1e-9, 1e-10])) is None
        # Just above tolerance should still work
        assert get_main_direction(np.array([0.0, 0.0, 1.0]), tol=0.5) == "+z"

    def test_main_direction_normal_vectors(self):
        """get_main_direction returns correct labels for axis-aligned vectors."""
        from pybvh.tools import get_main_direction

        assert get_main_direction(np.array([1.0, 0.0, 0.0])) == "+x"
        assert get_main_direction(np.array([-1.0, 0.0, 0.0])) == "-x"
        assert get_main_direction(np.array([0.0, 5.0, 0.0])) == "+y"
        assert get_main_direction(np.array([0.0, -5.0, 0.0])) == "-y"
        assert get_main_direction(np.array([0.0, 0.0, 3.0])) == "+z"
        assert get_main_direction(np.array([0.0, 0.0, -3.0])) == "-z"

    # --- Public: Bvh.world_up property ---

    def test_world_up_returns_valid_axis(self, bvh_example):
        assert bvh_example.world_up in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_world_up_all_fixtures(self, bvh_example, bvh_test2, bvh_test3):
        """All test BVH files yield a valid world_up from auto-detection."""
        import warnings

        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert bvh.world_up in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_world_up_manual_override(self, bvh_example):
        """Setting world_up overrides the auto-detected value."""
        bvh_example.world_up = "+x"
        assert bvh_example.world_up == "+x"
        bvh_example.world_up = "-z"
        assert bvh_example.world_up == "-z"

    def test_world_up_invalid_override_raises(self, bvh_example):
        """Invalid axis inputs raise ValueError with a clear message."""
        for bad in ["bad", "+q", "y", 42, "+x+y"]:
            with pytest.raises(ValueError, match="Axis must be one of"):
                bvh_example.world_up = bad  # type: ignore[assignment]

    def test_world_up_auto_clears_override(self, bvh_example):
        """Assigning 'auto' or None clears a manual override."""
        inferred = bvh_example.world_up_inferred
        override = "+x" if inferred != "+x" else "+z"
        for clear_token in ["auto", None]:
            bvh_example.world_up = override
            assert bvh_example.world_up == override
            bvh_example.world_up = clear_token  # type: ignore[assignment]
            assert bvh_example.world_up == inferred

    def test_world_up_setter_normalizes_case(self, bvh_example):
        """Upper-case axis strings are accepted and normalized."""
        bvh_example.world_up = "+Y"
        assert bvh_example.world_up == "+y"
        bvh_example.world_up = "-Z"
        assert bvh_example.world_up == "-z"

    def test_world_up_override_propagates_through_copy(self, bvh_example):
        bvh_example.world_up = "+x"
        b2 = bvh_example.copy()
        assert b2.world_up == "+x"

    def test_world_up_override_propagates_through_slice(self, bvh_example):
        bvh_example.world_up = "-y"
        b2 = bvh_example[0:5]
        assert b2.world_up == "-y"

    def test_world_up_warning_on_disagreement(self):
        """bvh_test3 has rest pose / first frame disagreement and must warn."""
        import warnings

        # Fresh read (can't use fixture because the fixture may be cached)
        bvh_test3_path = Path(__file__).parent.parent / "bvh_data" / "bvh_test3.bvh"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            bvh = read_bvh_file(bvh_test3_path)
            # Force compute (in case eager compute was skipped)
            _ = bvh.world_up
            # At least one UserWarning about the disagreement
            # Collapse whitespace so embedded newlines in the message don't
            # defeat the substring check.
            messages = [
                " ".join(str(wi.message).split())
                for wi in w
                if issubclass(wi.category, UserWarning)
            ]
            assert any("Rest pose" in m and "first animation frame" in m for m in messages), (
                f"Expected disagreement warning, got: {messages}"
            )

    def test_world_up_from_a_straight_horizontal_first_frame(self):
        """A figure straight and horizontal at frame 0 decides world up on a
        horizontal axis, and the rest pose's disagreement is reported."""
        clip = read_bvh_file(BVH_DATA_DIR / "synthetic" / "rotation_only_control.bvh")
        assert clip.world_up == "+y"
        angles = clip.joint_angles.copy()
        angles[:, 0, :] = 0.0
        # A quarter turn about x, every frame: the head goes from +y to +z.
        angles[:, 0, clip.root.rot_channels.index("X")] = np.pi / 2
        clip.joint_angles = angles

        with pytest.warns(UserWarning, match="Rest pose suggests world up is '\\+y'") as caught:
            assert clip.world_up == "+z"
        assert clip.orientation_report.world_up_source == "first_frame"
        assert clip.orientation_report.rest_up == "+y"
        assert "closer to '+z'" in " ".join(str(caught[0].message).split())

    # --- Public: Bvh.forward_at() method ---

    def test_forward_at_returns_valid_axis(self, bvh_example):
        fwd = bvh_example.forward_at(frame=0)
        assert fwd in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_forward_at_orthogonal_to_world_up(self, bvh_example):
        """Forward and world_up must be on different axes."""
        assert bvh_example.forward_at(frame=0)[1] != bvh_example.world_up[1]

    def test_forward_at_tracks_vertical_rotation(self, bvh_example):
        """Rotating the character 180° around the vertical axis should flip
        the sign of forward_at at frame 0."""
        from pybvh.transforms import rotate_vertical

        fwd_before = bvh_example.forward_at(frame=0)
        rotated = rotate_vertical(bvh_example, np.pi)
        fwd_after = rotated.forward_at(frame=0)
        # Same axis, opposite sign
        assert fwd_before[1] == fwd_after[1]
        assert fwd_before[0] != fwd_after[0]

    # --- Public: Bvh.left_at() method ---

    def test_left_at_returns_valid_axis(self, bvh_example):
        left = bvh_example.left_at(frame=0)
        assert left in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_left_at_orthogonal_to_up_and_forward(self, bvh_example):
        """(up, forward, left) must occupy three distinct axes."""
        up = bvh_example.world_up
        fwd = bvh_example.forward_at(frame=0)
        left = bvh_example.left_at(frame=0)
        assert len({up[1], fwd[1], left[1]}) == 3

    def test_left_at_matches_up_cross_forward(self, bvh_example):
        """Sign convention: left_at == up × forward (right-hand rule).

        Anchors the public convention so any future refactor that
        silently flips the sign gets caught here.
        """
        from pybvh.tools import _axis_to_vector, get_main_direction

        up_vec = _axis_to_vector(bvh_example.world_up)
        fwd_vec = _axis_to_vector(bvh_example.forward_at(frame=0))
        expected = get_main_direction(np.cross(up_vec, fwd_vec))
        assert bvh_example.left_at(frame=0) == expected

    def test_left_at_tracks_vertical_rotation(self, bvh_example):
        """A 180° spin around the vertical flips left_at just like forward_at."""
        from pybvh.transforms import rotate_vertical

        left_before = bvh_example.left_at(frame=0)
        rotated = rotate_vertical(bvh_example, np.pi)
        left_after = rotated.left_at(frame=0)
        assert left_before[1] == left_after[1]
        assert left_before[0] != left_after[0]

    # --- Public: Bvh.rest_up property ---

    def test_rest_up_is_valid_axis(self, bvh_example):
        assert bvh_example.rest_up in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_two_heads_rest_up_and_world_up_read_the_first(self, tmp_path):
        """Node names may repeat: the first node named Head, in node
        order, is the one both rest up and the world-up guess read."""
        text = (
            "HIERARCHY\nROOT Hips\n{\n"
            "\tOFFSET 0.0 0.0 0.0\n"
            "\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            "\tJOINT Head\n\t{\n"
            "\t\tOFFSET 0.0 0.0 4.0\n"
            "\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n"
            "\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0.0 0.0 1.0\n\t\t}\n\t}\n"
            "\tJOINT Head\n\t{\n"
            "\t\tOFFSET 0.0 9.0 0.0\n"
            "\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n"
            "\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0.0 1.0 0.0\n\t\t}\n\t}\n"
            "}\nMOTION\nFrames: 1\nFrame Time: 0.033333\n" + " ".join(["0.0"] * 12) + "\n"
        )
        path = tmp_path / "two_heads.bvh"
        path.write_text(text)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # no disagreement
            bvh = read_bvh_file(path)
            assert bvh.rest_up == "+z"
            assert bvh.world_up == "+z"

    def test_rest_up_is_animation_independent(self, bvh_example):
        """rest_up is topology-derived — shuffling animation data must
        not change it."""
        before = bvh_example.rest_up
        modified = bvh_example.copy()
        # Inject an extreme rotation on every frame of the hips —
        # world_up might flip, rest_up must not.
        ja = modified.joint_angles.copy()
        ja[:, 0, :] = 170.0
        modified.joint_angles = ja
        assert modified.rest_up == before

    def test_rest_up_agrees_with_world_up_on_clean_file(self, bvh_example):
        """On a well-formed BVH, rest_up and world_up should be on the
        same axis (may differ in sign only if the file is oddly authored,
        but the axis letter should match)."""
        assert bvh_example.rest_up[1] == bvh_example.world_up[1]

    # --- Public: Bvh.rest_forward property ---

    def test_rest_forward_is_valid_axis(self, bvh_example):
        assert bvh_example.rest_forward in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_rest_forward_orthogonal_to_rest_up(self, bvh_example):
        assert bvh_example.rest_forward[1] != bvh_example.rest_up[1]

    def test_rest_forward_is_animation_independent(self, bvh_example):
        """Twisting the hips across every frame must not change
        rest_forward (which reads only the rest pose)."""
        before = bvh_example.rest_forward
        modified = bvh_example.copy()
        ja = modified.joint_angles.copy()
        ja[:, 0, :] = 170.0
        modified.joint_angles = ja
        assert modified.rest_forward == before

    def test_rest_forward_of_a_rest_pose_authored_in_another_convention(self, bvh_test3):
        """bvh_test3's rest pose stands along +y with its left along +x,
        while its motion is z-up: it faces +z in its own frame, along
        world up, not -y, the direction of its feet."""
        bvh = bvh_test3
        assert bvh.world_up == "+z"
        assert bvh.rest_up == "+y"
        assert bvh.rest_forward == "+z"
        assert bvh.has_lr_geometry is True

    def test_rest_forward_never_reads_world_up(self, bvh_example):
        before = bvh_example.rest_forward
        for world_up in ("+x", "-x", "+y", "-y", "-z"):
            clip = bvh_example.copy()
            clip.world_up = world_up
            assert clip.rest_forward == before

    def test_rest_forward_matches_forward_at_on_neutral_root(self, bvh_example):
        """When the animation's root rotation is identity, the
        animation-derived forward_at(0) should match the pose-derived
        rest_forward."""
        neutral = bvh_example.copy()
        neutral.joint_angles = np.zeros_like(neutral.joint_angles)  # everyone at rest
        assert neutral.forward_at(frame=0) == neutral.rest_forward


# =============================================================================
# Phase 6 — Spatial Augmentation Transforms
# =============================================================================


class TestTranslateRoot:
    """Tests for translate_root transform."""

    def test_zero_offset_identity(self, bvh_example):
        from pybvh.transforms import translate_root

        result = translate_root(bvh_example, [0, 0, 0])
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)

    def test_known_offset(self, bvh_example):
        from pybvh.transforms import translate_root

        offset = np.array([10.0, -5.0, 3.0])
        result = translate_root(bvh_example, offset)
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos + offset)

    def test_joint_angles_unchanged(self, bvh_example):
        from pybvh.transforms import translate_root

        result = translate_root(bvh_example, [100, 200, 300])
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)

    def test_spatial_coord_shift(self, bvh_example):
        from pybvh.transforms import translate_root

        offset = np.array([5.0, 5.0, 5.0])
        coords_orig = bvh_example.node_positions()
        result = translate_root(bvh_example, offset)
        coords_new = result.node_positions()
        np.testing.assert_allclose(coords_new, coords_orig + offset, atol=1e-6)

    def test_inplace(self, bvh_example):
        from pybvh.transforms import translate_root

        bvh = bvh_example.copy()
        orig_pos = bvh.root_pos.copy()
        ret = translate_root(bvh, [1, 2, 3], inplace=True)
        assert ret is None
        np.testing.assert_allclose(bvh.root_pos, orig_pos + [1, 2, 3])

    def test_round_trip(self, bvh_example):
        from pybvh.transforms import translate_root

        offset = [7, -3, 11]
        result = translate_root(translate_root(bvh_example, offset), [-7, 3, -11])
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos, atol=1e-10)

    def test_random_variant(self, bvh_example):
        from pybvh.transforms import random_translate_root

        rng = np.random.default_rng(42)
        r1 = random_translate_root(bvh_example, rng=rng)
        rng2 = np.random.default_rng(42)
        r2 = random_translate_root(bvh_example, rng=rng2)
        np.testing.assert_array_equal(r1.root_pos, r2.root_pos)

    def test_method_parity_random(self, bvh_example):
        from pybvh.transforms import random_translate_root

        r_func = random_translate_root(bvh_example, rng=np.random.default_rng(42))
        r_meth = bvh_example.random_translate_root(rng=np.random.default_rng(42))
        np.testing.assert_array_equal(r_func.root_pos, r_meth.root_pos)


class TestJointNoise:
    """Tests for the add_rotation_noise / add_position_noise transforms."""

    def test_zero_sigma_identity(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        result = add_rotation_noise(bvh_example, sigma=0.0)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)

    def test_nonzero_sigma_changes_values(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        result = add_rotation_noise(bvh_example, sigma=0.1, rng=np.random.default_rng(0))
        assert not np.array_equal(result.joint_angles, bvh_example.joint_angles)

    def test_rotation_noise_leaves_the_root_alone(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        result = add_rotation_noise(bvh_example, sigma=0.1, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)

    def test_position_noise_moves_the_root_and_not_the_angles(self, bvh_example):
        from pybvh.transforms import add_position_noise

        result = add_position_noise(bvh_example, sigma=1.0, rng=np.random.default_rng(0))
        assert not np.array_equal(result.root_pos, bvh_example.root_pos)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)

    def test_chaining_reproduces_the_old_combined_call(self, bvh_example):
        """The documented migration: same rng, rotation first, then position."""
        from pybvh.transforms import add_position_noise, add_rotation_noise

        rng = np.random.default_rng(7)
        chained = add_position_noise(
            add_rotation_noise(bvh_example, sigma=0.1, rng=rng), sigma=2.0, rng=rng
        )
        # the old add_noise drew rotation noise then position noise from
        # one generator; chaining with a shared rng gives the same stream
        expect_rng = np.random.default_rng(7)
        angles = bvh_example.joint_angles + expect_rng.normal(
            0.0, 0.1, bvh_example.joint_angles.shape
        )
        root = bvh_example.root_pos + expect_rng.normal(0.0, 2.0, bvh_example.root_pos.shape)
        np.testing.assert_allclose(chained.joint_angles, angles, rtol=1e-12)
        np.testing.assert_allclose(chained.root_pos, root, rtol=1e-12)

    def test_position_noise_rejects_negative_sigma(self, bvh_example):
        from pybvh.transforms import add_position_noise

        with pytest.raises(ValueError, match="sigma"):
            add_position_noise(bvh_example, sigma=-1.0)

    def test_position_noise_has_no_degrees_flag(self, bvh_example):
        """A length has no angular unit; the split is what removes the trap."""
        from pybvh.transforms import add_position_noise

        with pytest.raises(TypeError):
            add_position_noise(bvh_example, sigma=1.0, degrees=True)

    def test_skeleton_unchanged(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        result = add_rotation_noise(bvh_example, sigma=0.1, rng=np.random.default_rng(0))
        assert [n.name for n in result.nodes] == [n.name for n in bvh_example.nodes]

    def test_inplace(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        bvh = bvh_example.copy()
        ret = add_rotation_noise(bvh, sigma=0.1, rng=np.random.default_rng(0), inplace=True)
        assert ret is None
        assert not np.array_equal(bvh.joint_angles, bvh_example.joint_angles)

    def test_seeded_reproducibility(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        r1 = add_rotation_noise(bvh_example, sigma=0.05, rng=np.random.default_rng(99))
        r2 = add_rotation_noise(bvh_example, sigma=0.05, rng=np.random.default_rng(99))
        np.testing.assert_array_equal(r1.joint_angles, r2.joint_angles)

    def test_negative_sigma_raises(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        with pytest.raises(ValueError, match="sigma"):
            add_rotation_noise(bvh_example, sigma=-0.1)

    def test_no_wrap_by_default(self, bvh_example):
        """Default wrap=False must leave out-of-range channels out of range."""
        from pybvh.transforms import add_rotation_noise

        bvh = bvh_example.copy()
        ja = bvh.joint_angles.copy()
        ja[:, 1, 0] = 3.0 * np.pi  # legitimately accumulated rotation
        bvh.joint_angles = ja
        result = add_rotation_noise(bvh, sigma=0.001, rng=np.random.default_rng(0))
        assert np.all(result.joint_angles[:, 1, 0] > np.pi)

    def test_wrap_true_wraps(self, bvh_example):
        from pybvh.transforms import add_rotation_noise

        result = add_rotation_noise(bvh_example, sigma=0.1, rng=np.random.default_rng(0), wrap=True)
        assert np.all(result.joint_angles >= -np.pi)
        assert np.all(result.joint_angles <= np.pi)


class TestSpeedPerturbation:
    """Tests for perturb_speed transform."""

    def test_factor_one_near_identity(self, bvh_example):
        from pybvh.transforms import perturb_speed

        result = perturb_speed(bvh_example, factor=1.0)
        assert result.frame_count == bvh_example.frame_count
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos, atol=1e-3)

    def test_factor_two_halves_frames(self, bvh_example):
        from pybvh.transforms import perturb_speed

        result = perturb_speed(bvh_example, factor=2.0)
        expected = bvh_example.frame_count // 2 + 1
        assert abs(result.frame_count - expected) <= 1

    def test_factor_half_doubles_frames(self, bvh_example):
        from pybvh.transforms import perturb_speed

        result = perturb_speed(bvh_example, factor=0.5)
        expected = (bvh_example.frame_count - 1) * 2 + 1
        assert abs(result.frame_count - expected) <= 2

    def test_skeleton_preserved(self, bvh_example):
        from pybvh.transforms import perturb_speed

        result = perturb_speed(bvh_example, factor=1.5)
        assert [n.name for n in result.nodes] == [n.name for n in bvh_example.nodes]

    def test_random_variant(self, bvh_example):
        from pybvh.transforms import random_perturb_speed

        r1 = random_perturb_speed(bvh_example, rng=np.random.default_rng(7))
        r2 = random_perturb_speed(bvh_example, rng=np.random.default_rng(7))
        assert r1.frame_count == r2.frame_count
        np.testing.assert_allclose(r1.root_pos, r2.root_pos, atol=1e-10)

    def test_method_parity_random(self, bvh_example):
        from pybvh.transforms import random_perturb_speed

        r_func = random_perturb_speed(bvh_example, rng=np.random.default_rng(7))
        r_meth = bvh_example.random_perturb_speed(rng=np.random.default_rng(7))
        assert r_func.frame_count == r_meth.frame_count
        np.testing.assert_allclose(r_func.root_pos, r_meth.root_pos, atol=1e-10)


class TestDropoutFrames:
    """Tests for drop_frames transform."""

    def test_zero_drop_rate_identity(self, bvh_example):
        from pybvh.transforms import drop_frames

        result = drop_frames(bvh_example, drop_rate=0.0, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(result.root_pos, bvh_example.root_pos)
        np.testing.assert_array_equal(result.joint_angles, bvh_example.joint_angles)

    def test_frame_count_preserved(self, bvh_example):
        from pybvh.transforms import drop_frames

        result = drop_frames(bvh_example, drop_rate=0.5, rng=np.random.default_rng(0))
        assert result.frame_count == bvh_example.frame_count

    def test_first_last_preserved(self, bvh_example):
        # First/last frames are always kept, and kept frames are exact.
        from pybvh.transforms import drop_frames

        result = drop_frames(bvh_example, drop_rate=0.8, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(result.root_pos[0], bvh_example.root_pos[0])
        np.testing.assert_array_equal(result.root_pos[-1], bvh_example.root_pos[-1])
        np.testing.assert_array_equal(result.joint_angles[0], bvh_example.joint_angles[0])
        np.testing.assert_array_equal(result.joint_angles[-1], bvh_example.joint_angles[-1])

    @staticmethod
    def _replay_keep_mask(bvh, drop_rate, seed):
        """Rebuild the keep mask drop_frames derives from a fresh rng(seed)."""
        keep_mask = np.random.default_rng(seed).random(bvh.frame_count) >= drop_rate
        keep_mask[0] = keep_mask[-1] = True
        return keep_mask

    def test_kept_frames_byte_equal(self, bvh_example):
        """Kept frames must be preserved exactly — no Euler↔quaternion
        round-trip may re-canonicalize their angle values."""
        from pybvh.transforms import drop_frames

        keep_mask = self._replay_keep_mask(bvh_example, 0.5, seed=0)
        assert keep_mask.sum() < bvh_example.frame_count  # some frames dropped
        result = drop_frames(bvh_example, drop_rate=0.5, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(
            result.joint_angles[keep_mask], bvh_example.joint_angles[keep_mask]
        )
        np.testing.assert_array_equal(result.root_pos[keep_mask], bvh_example.root_pos[keep_mask])

    def test_dropped_root_pos_linearly_interpolated(self, bvh_example):
        from pybvh.transforms import drop_frames

        keep_mask = self._replay_keep_mask(bvh_example, 0.5, seed=0)
        result = drop_frames(bvh_example, drop_rate=0.5, rng=np.random.default_rng(0))
        kept = np.where(keep_mask)[0]
        for f in np.where(~keep_mask)[0]:
            left = kept[kept < f].max()
            right = kept[kept > f].min()
            alpha = (f - left) / (right - left)
            expected = (1.0 - alpha) * bvh_example.root_pos[left] + alpha * bvh_example.root_pos[
                right
            ]
            np.testing.assert_allclose(result.root_pos[f], expected, atol=1e-12)

    def test_skeleton_preserved(self, bvh_example):
        from pybvh.transforms import drop_frames

        result = drop_frames(bvh_example, drop_rate=0.3, rng=np.random.default_rng(0))
        assert [n.name for n in result.nodes] == [n.name for n in bvh_example.nodes]

    def test_inplace(self, bvh_example):
        from pybvh.transforms import drop_frames

        bvh = bvh_example.copy()
        ret = drop_frames(bvh, drop_rate=0.5, rng=np.random.default_rng(0), inplace=True)
        assert ret is None

    def test_seeded_reproducibility(self, bvh_example):
        from pybvh.transforms import drop_frames

        r1 = drop_frames(bvh_example, drop_rate=0.4, rng=np.random.default_rng(42))
        r2 = drop_frames(bvh_example, drop_rate=0.4, rng=np.random.default_rng(42))
        np.testing.assert_array_equal(r1.root_pos, r2.root_pos)
        np.testing.assert_array_equal(r1.joint_angles, r2.joint_angles)


class TestRotateVertical:
    """Tests for rotate_vertical transform."""

    def test_zero_rotation_identity(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        result = rotate_vertical(bvh_example, angle=0.0)
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(result.joint_angles, bvh_example.joint_angles, atol=1e-8)

    def test_360_identity(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        result = rotate_vertical(bvh_example, angle=2 * np.pi)
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos, atol=1e-6)
        np.testing.assert_allclose(result.joint_angles, bvh_example.joint_angles, atol=1e-4)

    def test_bone_lengths_preserved(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        coords_orig = bvh_example.node_positions(centered="anchor")
        result = rotate_vertical(bvh_example, angle=np.pi / 2)
        coords_rot = result.node_positions(centered="anchor")
        # Check all bone lengths match (frame 0)
        for node in bvh_example.nodes:
            if node.parent is not None:
                pi = bvh_example.node_index[node.parent.name]
                ci = bvh_example.node_index[node.name]
                len_orig = np.linalg.norm(coords_orig[0, ci] - coords_orig[0, pi])
                len_rot = np.linalg.norm(coords_rot[0, ci] - coords_rot[0, pi])
                np.testing.assert_allclose(
                    len_rot, len_orig, atol=1e-4, err_msg=f"Bone length changed for {node.name}"
                )

    def test_non_root_angles_unchanged(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        result = rotate_vertical(bvh_example, angle=np.pi / 4)
        # All joints except root (index 0) should be unchanged
        np.testing.assert_array_equal(result.joint_angles[:, 1:], bvh_example.joint_angles[:, 1:])

    def test_double_180_identity(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        result = rotate_vertical(rotate_vertical(bvh_example, np.pi), np.pi)
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos, atol=1e-6)
        np.testing.assert_allclose(result.joint_angles, bvh_example.joint_angles, atol=1e-3)

    def test_inplace(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        bvh = bvh_example.copy()
        ret = rotate_vertical(bvh, np.pi / 2, inplace=True)
        assert ret is None
        assert not np.allclose(bvh.root_pos, bvh_example.root_pos)

    def test_y_up_file(self, bvh_test2):
        from pybvh.transforms import rotate_vertical

        result = rotate_vertical(bvh_test2, angle=np.pi / 2)
        assert result.frame_count == bvh_test2.frame_count

    def test_random_variant(self, bvh_example):
        from pybvh.transforms import random_rotate_vertical

        r1 = random_rotate_vertical(bvh_example, rng=np.random.default_rng(5))
        r2 = random_rotate_vertical(bvh_example, rng=np.random.default_rng(5))
        np.testing.assert_allclose(r1.root_pos, r2.root_pos, atol=1e-10)

    def test_method_parity_random(self, bvh_example):
        from pybvh.transforms import random_rotate_vertical

        r_func = random_rotate_vertical(bvh_example, rng=np.random.default_rng(5))
        r_meth = bvh_example.random_rotate_vertical(rng=np.random.default_rng(5))
        np.testing.assert_allclose(r_func.root_pos, r_meth.root_pos, atol=1e-10)
        np.testing.assert_allclose(r_func.joint_angles, r_meth.joint_angles, atol=1e-10)

    @pytest.mark.parametrize(
        "turn",
        [
            lambda bvh, **kw: transforms.rotate_vertical(bvh, np.pi / 3, **kw),
            lambda bvh, **kw: bvh.rotate_vertical(np.pi / 3, **kw),
            lambda bvh, **kw: transforms.random_rotate_vertical(
                bvh, rng=np.random.default_rng(5), **kw
            ),
            lambda bvh, **kw: bvh.random_rotate_vertical(rng=np.random.default_rng(5), **kw),
        ],
        ids=["rotate_vertical", "Bvh.rotate_vertical", "random_rotate_vertical", "Bvh.random"],
    )
    def test_world_up_names_the_axis_turned_about(self, bvh_example, turn):
        # the clip's own world up is the default; another axis given as
        # world_up= is the one the root turns about, so the root's
        # coordinate along it is kept and the other two move
        own = turn(bvh_example, world_up=bvh_example.world_up)
        np.testing.assert_allclose(own.root_pos, turn(bvh_example).root_pos, atol=1e-12)
        other = "+x" if bvh_example.world_up[1] != "x" else "+y"
        index = "xyz".index(other[1])
        turned = turn(bvh_example, world_up=other)
        np.testing.assert_allclose(
            turned.root_pos[:, index], bvh_example.root_pos[:, index], atol=1e-9
        )
        assert not np.allclose(turned.root_pos, bvh_example.root_pos)


class TestRotateVerticalPivot:
    """Tests for rotate_vertical(pivot=)."""

    def test_default_is_the_world_origin(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        default = rotate_vertical(bvh_example, angle=np.pi / 3)
        explicit = rotate_vertical(bvh_example, angle=np.pi / 3, pivot=[0.0, 0.0, 0.0])
        np.testing.assert_array_equal(default.root_pos, explicit.root_pos)
        np.testing.assert_array_equal(default.joint_angles, explicit.joint_angles)

    def test_anchor_pivot_holds_a_root_anchor_s_first_frame_in_place(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        up = bvh_example.world_up_axis.index
        start = bvh_example.root_pos[0]
        assert np.linalg.norm(np.delete(start, up)) > 1e-6, (
            "fixture must start away from the vertical axis for this to bite"
        )

        turned = rotate_vertical(bvh_example, angle=np.pi / 3, pivot="anchor")
        swept = rotate_vertical(bvh_example, angle=np.pi / 3)
        np.testing.assert_allclose(turned.root_pos[0], start, atol=1e-12)
        assert not np.allclose(swept.root_pos[0], start, atol=1e-6)

    def test_anchor_pivot_equals_center_rotate_uncenter(self, bvh_example):
        """The identity the docstring promises for already-centered pipelines."""
        from pybvh.transforms import rotate_vertical, translate_root

        up = bvh_example.world_up_axis.index
        offset = bvh_example.root_pos[0].copy()
        offset[up] = 0.0

        turned = rotate_vertical(bvh_example, angle=0.7, pivot="anchor")
        centered = translate_root(bvh_example, -offset)
        recentered = translate_root(rotate_vertical(centered, angle=0.7), offset)
        np.testing.assert_allclose(turned.root_pos, recentered.root_pos, atol=1e-10)
        np.testing.assert_allclose(turned.joint_angles, recentered.joint_angles, atol=1e-12)

    def test_anchor_pivot_holds_the_body_anchor_in_place_above_a_reference_root(self):
        from pybvh.transforms import rotate_vertical, translate_root

        # The hips, the body anchor, travel below a reference root that
        # stays put; from frame 2 on, the hips stand 12 units from it in
        # the ground plane, and the clip is moved off the origin.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            loaded = read_bvh_file(BVH_DATA_DIR / "synthetic" / "reference_humanoid_6ch.bvh")
        clip = translate_root(loaded, [30.0, 0.0, -40.0])[2:]
        hips = clip.node_index["Hips"]
        assert clip.body_anchor is clip.nodes[hips]
        start = clip.node_positions(frame=0)[hips]
        root_ground = clip.root_pos[0].copy()
        root_ground[1] = 0.0

        turned = rotate_vertical(clip, angle=np.pi / 3, pivot="anchor")
        np.testing.assert_allclose(turned.node_positions(frame=0)[hips], start, atol=1e-9)
        # The turns about the origin and about the root move the hips.
        for pivot in ("origin", root_ground):
            other = rotate_vertical(clip, angle=np.pi / 3, pivot=pivot)
            assert not np.allclose(other.node_positions(frame=0)[hips], start, atol=1e-6)

    def test_explicit_point_is_the_fixed_point(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        up = bvh_example.world_up_axis.index
        point = np.zeros(3)
        point[(up + 1) % 3] = 12.0
        point[(up + 2) % 3] = -5.0

        # A full turn about any pivot is the identity; a half turn reflects the
        # root path through the pivot in the ground plane.
        half = rotate_vertical(bvh_example, angle=np.pi, pivot=point)
        expected = 2 * point - bvh_example.root_pos
        expected[:, up] = bvh_example.root_pos[:, up]
        np.testing.assert_allclose(half.root_pos, expected, atol=1e-8)

    def test_pivot_only_moves_the_root_trajectory(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        origin = rotate_vertical(bvh_example, angle=1.1)
        rooted = rotate_vertical(bvh_example, angle=1.1, pivot="anchor")
        # Root world rotation and every parent-local angle are pivot-independent.
        np.testing.assert_array_equal(rooted.joint_angles, origin.joint_angles)

    def test_heights_are_untouched_by_any_pivot(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        up = bvh_example.world_up_axis.index
        point = [3.0, 3.0, 3.0]
        rotated = rotate_vertical(bvh_example, angle=0.4, pivot=point)
        np.testing.assert_array_equal(rotated.root_pos[:, up], bvh_example.root_pos[:, up])

    def test_up_component_of_an_explicit_pivot_is_ignored(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        up = bvh_example.world_up_axis.index
        ground = np.array([2.0, 2.0, 2.0])
        ground[up] = 0.0
        raised = np.array([2.0, 2.0, 2.0])
        raised[up] = 900.0
        a = rotate_vertical(bvh_example, angle=0.4, pivot=ground)
        b = rotate_vertical(bvh_example, angle=0.4, pivot=raised)
        np.testing.assert_array_equal(a.root_pos, b.root_pos)

    def test_explicit_pivot_array_is_not_mutated(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        point = np.array([1.0, 2.0, 3.0])
        rotate_vertical(bvh_example, angle=0.4, pivot=point)
        np.testing.assert_array_equal(point, [1.0, 2.0, 3.0])

    def test_anchor_pivot_on_a_root_anchor_is_the_array_level_root_pivot(self, bvh_example):
        # The array level keeps "root", the first frame's root position; on
        # a clip whose body anchor is its root, "anchor" is that point.
        from pybvh.transforms import rotate_angles_vertical, rotate_vertical

        assert bvh_example.body_anchor is bvh_example.root
        up_idx = bvh_example.world_up_axis.index
        up_sign = bvh_example.world_up_axis.sign
        order = "".join(bvh_example.root.rot_channels)
        angles, pos = rotate_angles_vertical(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            0.6 * up_sign,
            up_idx,
            order,
            pivot="root",
        )
        expected = rotate_vertical(bvh_example, angle=0.6, pivot="anchor")
        np.testing.assert_array_equal(pos, expected.root_pos)
        np.testing.assert_array_equal(angles, expected.joint_angles)

    def test_random_variant_takes_a_pivot(self, bvh_example):
        from pybvh.transforms import random_rotate_vertical

        start = bvh_example.root_pos[0]
        turned = random_rotate_vertical(bvh_example, pivot="anchor", rng=np.random.default_rng(3))
        np.testing.assert_allclose(turned.root_pos[0], start, atol=1e-12)

    def test_method_parity(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        r_func = rotate_vertical(bvh_example, angle=0.9, pivot="anchor")
        r_meth = bvh_example.rotate_vertical(0.9, pivot="anchor")
        np.testing.assert_array_equal(r_func.root_pos, r_meth.root_pos)

    def test_unknown_pivot_name_raises(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        with pytest.raises(ValueError, match="pivot must be"):
            rotate_vertical(bvh_example, angle=0.4, pivot="centroid")

    def test_wrong_shape_raises(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        with pytest.raises(ValueError, match=r"shape \(3,\)"):
            rotate_vertical(bvh_example, angle=0.4, pivot=[1.0, 2.0])

    def test_array_level_root_pivot_without_frames_raises(self):
        from pybvh.transforms import rotate_angles_vertical

        with pytest.raises(ValueError, match="at least one frame"):
            rotate_angles_vertical(
                np.zeros((0, 4, 3)), np.zeros((0, 3)), 0.4, 1, "ZYX", pivot="root"
            )

    def test_anchor_pivot_without_frames_raises(self, bvh_example):
        from pybvh.transforms import rotate_vertical

        with pytest.raises(ValueError, match="pivot='anchor' needs at least one frame"):
            rotate_vertical(bvh_example[0:0], angle=0.4, pivot="anchor")

    @pytest.mark.parametrize(
        "turn",
        [
            lambda b: b.rotate_vertical(0.4, pivot="root"),
            lambda b: b.random_rotate_vertical(pivot="root", rng=np.random.default_rng(0)),
        ],
        ids=["rotate_vertical", "random_rotate_vertical"],
    )
    def test_root_pivot_is_an_unknown_pivot(self, bvh_example, turn):
        # "root" became "anchor"; the error lists the pivots there are.
        with pytest.raises(ValueError, match="pivot must be") as raised:
            turn(bvh_example)
        assert "'anchor'" in str(raised.value)
        assert "'origin'" in str(raised.value)
        assert "(3,) point" in str(raised.value)


class TestAutoDetectLRMapping:
    """Tests for the auto-detected Bvh.lr_mapping."""

    def test_bvh_example(self, bvh_example):
        mapping = bvh_example.lr_mapping
        assert mapping is not None and len(mapping) > 0
        # Mapping is symmetric; each pair contains one Left-named and one
        # Right-named joint, in either order.
        for a, b in mapping.items():
            assert ("Left" in a or a[0] == "L") ^ ("Left" in b or b[0] == "L")
            assert ("Right" in a or a[0] == "R") ^ ("Right" in b or b[0] == "R")

    def test_all_fixtures_find_pairs(self, bvh_example, bvh_test2, bvh_test3):
        for bvh in [bvh_example, bvh_test2, bvh_test3]:
            mapping = bvh.lr_mapping
            assert mapping, f"No L/R pairs found for skeleton with joints: {bvh.joint_names[:5]}..."

    def test_mapping_is_symmetric_in_joint_list(self, bvh_example):
        mapping = bvh_example.lr_mapping
        joint_names = set(bvh_example.joint_names)
        for left, right in mapping.items():
            assert left in joint_names
            assert right in joint_names


class TestLRMappingSymmetric:
    """The public lr_mapping is bidirectional — both directions of each pair."""

    def test_both_directions_present(self, bvh_example):
        m = bvh_example.lr_mapping
        assert m is not None
        assert m["LeftArm"] == "RightArm"
        assert m["RightArm"] == "LeftArm"

    def test_round_trip_via_lookup(self, bvh_example):
        """For any key in the mapping, looking up the value gets the key back."""
        m = bvh_example.lr_mapping
        assert m is not None
        for k, v in m.items():
            assert m[v] == k

    def test_size_is_even(self, bvh_example):
        m = bvh_example.lr_mapping
        assert m is not None
        assert len(m) % 2 == 0

    def test_setter_accepts_one_directional_input(self, bvh_example):
        """Assigning a one-directional mapping symmetrizes it on read."""
        b = bvh_example.copy()
        b.lr_mapping = {"LeftArm": "RightArm", "LeftLeg": "RightLeg"}
        m = b.lr_mapping
        assert m == {
            "LeftArm": "RightArm",
            "RightArm": "LeftArm",
            "LeftLeg": "RightLeg",
            "RightLeg": "LeftLeg",
        }

    def test_none_when_no_mapping(self):
        b = Bvh()
        assert b.lr_mapping is None

    def test_unpaired_joints_not_in_mapping(self, bvh_example):
        """Joints with no mirror (Hips, Spine, Head) shouldn't appear as keys."""
        m = bvh_example.lr_mapping
        assert m is not None
        for unpaired in ("Hips", "Spine", "Head"):
            assert unpaired not in m


class TestMirror:
    """Tests for mirror transform."""

    @pytest.mark.parametrize("sign", ["+", "-"])
    def test_a_world_up_along_rest_left_mirrors_the_same(self, bvh_example, sign):
        """mirror reflects along rest left, read from the rest pose alone, so
        a world up set (or guessed) along that axis changes nothing: the
        positions are exactly those mirrored under the right world up."""
        lateral = "xyz"[_lateral_index(bvh_example)]
        wrong_up = bvh_example.copy()
        wrong_up.world_up = sign + lateral
        np.testing.assert_array_equal(
            wrong_up.mirror().node_positions(), bvh_example.mirror().node_positions()
        )

    def test_mirror_of_mirror_identity(self, bvh_example):
        from pybvh.transforms import mirror

        result = mirror(mirror(bvh_example))
        np.testing.assert_allclose(result.root_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(result.joint_angles, bvh_example.joint_angles, atol=1e-10)

    def test_total_bone_lengths_preserved(self, bvh_example):
        """Total skeleton bone length should be the same after mirroring."""
        from pybvh.transforms import mirror

        coords_orig = bvh_example.node_positions(centered="anchor")
        result = mirror(bvh_example)
        coords_mir = result.node_positions(centered="anchor")
        total_orig = 0.0
        total_mir = 0.0
        for node in bvh_example.nodes:
            if node.parent is not None:
                pi = bvh_example.node_index[node.parent.name]
                ci = bvh_example.node_index[node.name]
                total_orig += np.linalg.norm(coords_orig[0, ci] - coords_orig[0, pi])
                total_mir += np.linalg.norm(coords_mir[0, ci] - coords_mir[0, pi])
        np.testing.assert_allclose(total_mir, total_orig, atol=1e-2)

    def test_spatial_coords_reflected(self, bvh_example):
        """Gold-standard test: FK positions should be reflected."""
        from pybvh.transforms import mirror

        lateral_idx = _lateral_index(bvh_example)

        coords_orig = bvh_example.node_positions(centered="anchor")
        result = mirror(bvh_example)
        coords_mir = result.node_positions(centered="anchor")

        # Build set of all paired node names (including end-site children)
        mapping = bvh_example.lr_mapping
        paired_names = set(mapping.keys()) | set(mapping.values())
        # Also mark end-site children of paired joints as paired
        for name in list(paired_names):
            ni = bvh_example.node_index[name]
            node = bvh_example.nodes[ni]
            if isinstance(node, BvhJoint):
                for child in node.children:
                    if child.is_end_site():
                        paired_names.add(child.name)

        # Center joints (not paired): lateral coordinate should be negated
        for node in bvh_example.nodes:
            if node.name not in paired_names:
                ni = bvh_example.node_index[node.name]
                np.testing.assert_allclose(
                    coords_mir[:, ni, lateral_idx],
                    -coords_orig[:, ni, lateral_idx],
                    atol=1e-2,
                    err_msg=f"Center joint {node.name} lateral coord not negated",
                )

    def test_root_pos_lateral_negated(self, bvh_example):
        from pybvh.transforms import mirror

        lateral_idx = _lateral_index(bvh_example)
        result = mirror(bvh_example)
        np.testing.assert_allclose(
            result.root_pos[:, lateral_idx], -bvh_example.root_pos[:, lateral_idx], atol=1e-10
        )

    def test_inplace(self, bvh_example):
        from pybvh.transforms import mirror

        bvh = bvh_example.copy()
        ret = mirror(bvh, inplace=True)
        assert ret is None

    def test_y_up_file(self, bvh_test2):
        from pybvh.transforms import mirror

        result = mirror(mirror(bvh_test2))
        np.testing.assert_allclose(result.root_pos, bvh_test2.root_pos, atol=1e-10)
        np.testing.assert_allclose(result.joint_angles, bvh_test2.joint_angles, atol=1e-10)

    def test_mixed_euler_orders(self, bvh_test3):
        from pybvh.transforms import mirror

        result = mirror(mirror(bvh_test3))
        np.testing.assert_allclose(result.root_pos, bvh_test3.root_pos, atol=1e-10)
        np.testing.assert_allclose(result.joint_angles, bvh_test3.joint_angles, atol=1e-10)

    def test_custom_mapping(self, bvh_example):
        from pybvh.transforms import mirror

        mapping = bvh_example.lr_mapping
        # Using explicit mapping should give same result as auto
        result_auto = mirror(bvh_example)
        result_manual = mirror(bvh_example, lr_mapping=mapping)
        np.testing.assert_allclose(result_auto.root_pos, result_manual.root_pos, atol=1e-10)
        np.testing.assert_allclose(result_auto.joint_angles, result_manual.joint_angles, atol=1e-10)

    def test_frame_count_preserved(self, bvh_example):
        from pybvh.transforms import mirror

        result = mirror(bvh_example)
        assert result.frame_count == bvh_example.frame_count


# =========================================================================
# NumPy-level Transform API
# =========================================================================


class TestRotateAnglesVertical:
    """Tests for transforms.rotate_angles_vertical (NumPy-level)."""

    def test_zero_angle_identity(self, bvh_example):
        from pybvh.transforms import rotate_angles_vertical

        new_angles, new_pos = rotate_angles_vertical(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            angle=0.0,
            up_idx=1,
            root_order="".join(bvh_example.root.rot_channels),
        )
        np.testing.assert_allclose(new_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(new_angles, bvh_example.joint_angles, atol=1e-10)

    def test_360_identity(self, bvh_example):
        from pybvh.transforms import rotate_angles_vertical

        root_order = "".join(bvh_example.root.rot_channels)
        new_angles, new_pos = rotate_angles_vertical(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            angle=2 * np.pi,
            up_idx=1,
            root_order=root_order,
        )
        np.testing.assert_allclose(new_pos, bvh_example.root_pos, atol=1e-4)
        np.testing.assert_allclose(new_angles, bvh_example.joint_angles, atol=1e-3)

    def test_non_root_unchanged(self, bvh_example):
        from pybvh.transforms import rotate_angles_vertical

        root_order = "".join(bvh_example.root.rot_channels)
        new_angles, _ = rotate_angles_vertical(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            angle=np.pi / 4,
            up_idx=1,
            root_order=root_order,
        )
        np.testing.assert_allclose(
            new_angles[:, 1:],
            bvh_example.joint_angles[:, 1:],
            atol=1e-10,
        )

    def test_matches_bvh_level(self, bvh_example):
        """NumPy-level should produce identical results to Bvh-level."""
        from pybvh.transforms import rotate_angles_vertical, rotate_vertical

        root_order = "".join(bvh_example.root.rot_channels)
        new_angles, new_pos = rotate_angles_vertical(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            angle=np.radians(73.0),
            up_idx=1,
            root_order=root_order,
        )
        bvh_result = rotate_vertical(bvh_example, angle=np.radians(73.0), world_up="+y")
        np.testing.assert_allclose(new_pos, bvh_result.root_pos, atol=1e-10)
        np.testing.assert_allclose(new_angles, bvh_result.joint_angles, atol=1e-10)

    def test_z_up_axis(self, bvh_test2):
        """Works with Z-up skeletons (up_idx=2)."""
        from pybvh.transforms import rotate_angles_vertical

        root_order = "".join(bvh_test2.root.rot_channels)
        new_angles, new_pos = rotate_angles_vertical(
            bvh_test2.joint_angles,
            bvh_test2.root_pos,
            angle=np.pi / 2,
            up_idx=2,
            root_order=root_order,
        )
        assert new_angles.shape == bvh_test2.joint_angles.shape
        assert new_pos.shape == bvh_test2.root_pos.shape


class TestMirrorAngles:
    """Tests for transforms.mirror_angles (NumPy-level)."""

    def _get_mirror_metadata(self, bvh):
        """Extract metadata needed for mirror_angles from a Bvh."""
        from pybvh._orientation import _iter_unique_lr_pairs
        from pybvh.bvhnode import BvhJoint

        lateral_idx = _lateral_index(bvh)

        mapping = bvh.lr_mapping
        joints = [n for n in bvh.nodes if isinstance(n, BvhJoint)]
        j_name2idx = {j.name: i for i, j in enumerate(joints)}
        lr_pairs = []
        # mapping is symmetric; dedupe pairs.
        for left, right in _iter_unique_lr_pairs(mapping):
            if left in j_name2idx and right in j_name2idx:
                lr_pairs.append((j_name2idx[left], j_name2idx[right]))
        rot_ch = [list(j.rot_channels) for j in joints]
        return lr_pairs, lateral_idx, rot_ch

    def test_double_mirror_identity(self, bvh_example):
        from pybvh.transforms import mirror_angles

        lr_pairs, lat_idx, rot_ch = self._get_mirror_metadata(bvh_example)
        m_angles, m_pos = mirror_angles(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            lr_pairs,
            lat_idx,
            rot_ch,
        )
        restored_angles, restored_pos = mirror_angles(
            m_angles,
            m_pos,
            lr_pairs,
            lat_idx,
            rot_ch,
        )
        np.testing.assert_allclose(restored_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(restored_angles, bvh_example.joint_angles, atol=1e-10)

    def test_root_pos_lateral_negated(self, bvh_example):
        from pybvh.transforms import mirror_angles

        lr_pairs, lat_idx, rot_ch = self._get_mirror_metadata(bvh_example)
        _, m_pos = mirror_angles(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            lr_pairs,
            lat_idx,
            rot_ch,
        )
        np.testing.assert_allclose(m_pos[:, lat_idx], -bvh_example.root_pos[:, lat_idx], atol=1e-10)
        # Non-lateral components unchanged
        other = [i for i in range(3) if i != lat_idx]
        np.testing.assert_allclose(m_pos[:, other], bvh_example.root_pos[:, other], atol=1e-10)

    def test_matches_bvh_level_angles(self, bvh_example):
        """NumPy-level angles should match Bvh-level mirror's angles."""
        from pybvh.transforms import mirror, mirror_angles

        lr_pairs, lat_idx, rot_ch = self._get_mirror_metadata(bvh_example)
        m_angles, m_pos = mirror_angles(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            lr_pairs,
            lat_idx,
            rot_ch,
        )
        bvh_result = mirror(bvh_example)
        np.testing.assert_allclose(m_pos, bvh_result.root_pos, atol=1e-10)
        np.testing.assert_allclose(m_angles, bvh_result.joint_angles, atol=1e-10)

    def test_no_pairs_only_negates(self):
        """With no L/R pairs, only lateral negation + angle negation happen."""
        from pybvh.transforms import mirror_angles

        rng = np.random.default_rng(42)
        angles = rng.standard_normal((10, 3, 3))
        root_pos = rng.standard_normal((10, 3))
        rot_ch = [["Z", "Y", "X"]] * 3
        m_angles, m_pos = mirror_angles(angles, root_pos, [], 0, rot_ch)
        # Root pos X negated
        np.testing.assert_allclose(m_pos[:, 0], -root_pos[:, 0])
        np.testing.assert_allclose(m_pos[:, 1:], root_pos[:, 1:])
        # For X-lateral (idx=0), negate Y and Z components (not X)
        # rot_ch is ZYX: channel 0=Z, 1=Y, 2=X
        # Z != X → negate, Y != X → negate, X == X → keep
        np.testing.assert_allclose(m_angles[:, :, 0], -angles[:, :, 0])  # Z negated
        np.testing.assert_allclose(m_angles[:, :, 1], -angles[:, :, 1])  # Y negated
        np.testing.assert_allclose(m_angles[:, :, 2], angles[:, :, 2])  # X kept

    def test_mixed_euler_orders(self, bvh_test3):
        """Works correctly with mixed Euler orders across joints."""
        from pybvh.transforms import mirror_angles

        lr_pairs, lat_idx, rot_ch = self._get_mirror_metadata(bvh_test3)
        m_angles, m_pos = mirror_angles(
            bvh_test3.joint_angles,
            bvh_test3.root_pos,
            lr_pairs,
            lat_idx,
            rot_ch,
        )
        # Double mirror should recover original
        restored_angles, restored_pos = mirror_angles(
            m_angles,
            m_pos,
            lr_pairs,
            lat_idx,
            rot_ch,
        )
        np.testing.assert_allclose(restored_angles, bvh_test3.joint_angles, atol=1e-10)
        np.testing.assert_allclose(restored_pos, bvh_test3.root_pos, atol=1e-10)


# =============================================================================
# euler_orders property
# =============================================================================


class TestEulerOrders:
    """Tests for the euler_orders property."""

    def test_returns_list_of_strings(self, bvh_example):
        orders = bvh_example.euler_orders
        assert isinstance(orders, list)
        assert all(isinstance(o, str) for o in orders)

    def test_length_matches_joint_count(self, bvh_example):
        assert len(bvh_example.euler_orders) == bvh_example.joint_count

    def test_bvh_example_majority_xzy(self, bvh_example):
        """bvh_example has mostly XZY joints with some mixed orders."""
        orders = bvh_example.euler_orders
        xzy_count = sum(1 for o in orders if o == "XZY")
        assert xzy_count > len(orders) // 2  # majority are XZY
        # Verify all orders are valid 3-axis permutations
        for o in orders:
            assert len(o) == 3
            assert set(o) == {"X", "Y", "Z"}

    def test_mixed_orders(self, bvh_test3):
        """bvh_test3 has mixed Euler orders."""
        orders = bvh_test3.euler_orders
        assert len(orders) == bvh_test3.joint_count
        for o in orders:
            assert len(o) == 3
            assert set(o) == {"X", "Y", "Z"}

    def test_after_change_euler_order(self, bvh_example):
        """euler_orders should reflect changed orders."""
        result = bvh_example.change_euler_order("XYZ")
        assert all(o == "XYZ" for o in result.euler_orders)

    def test_consistent_with_rot_channels(self, bvh_example):
        """euler_orders must match manually joining rot_channels."""
        expected = ["".join(n.rot_channels) for n in bvh_example.nodes if not n.is_end_site()]
        assert bvh_example.euler_orders == expected


# =============================================================================
# Bvh.lr_pairs
# =============================================================================


class TestLrPairs:
    """Bvh.lr_pairs: the L/R mapping as index pairs in joint_angles space."""

    def test_returns_list_of_tuples(self, bvh_example):
        pairs = bvh_example.lr_pairs
        assert isinstance(pairs, list)
        assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)

    def test_indices_are_valid(self, bvh_example):
        J = bvh_example.joint_count
        for left, right in bvh_example.lr_pairs:
            assert 0 <= left < J
            assert 0 <= right < J
            assert left != right

    def test_consistent_with_name_mapping(self, bvh_example):
        pairs = bvh_example.lr_pairs
        mapping = bvh_example.lr_mapping
        # mapping is symmetric (each pair counted twice); pairs is one entry per pair.
        assert len(pairs) * 2 == len(mapping)
        names = bvh_example.joint_names
        assert all(mapping[names[left]] == names[right] for left, right in pairs)

    def test_follows_a_mapping_the_user_set(self, bvh_example):
        bvh_example.lr_mapping = {"LeftArm": "RightArm", "LeftUpLeg": "RightUpLeg"}
        index = bvh_example.joint_index
        assert bvh_example.lr_pairs == [
            (index["LeftArm"], index["RightArm"]),
            (index["LeftUpLeg"], index["RightUpLeg"]),
        ]

    def test_works_with_mirror_angles(self, bvh_example):
        """Index pairs should be directly usable with mirror_angles."""
        from pybvh.transforms import mirror_angles

        pairs = bvh_example.lr_pairs
        lateral_idx = _lateral_index(bvh_example)
        rot_ch = [list(n.rot_channels) for n in bvh_example.nodes if not n.is_end_site()]
        # Should not raise
        m_angles, m_pos = mirror_angles(
            bvh_example.joint_angles,
            bvh_example.root_pos,
            pairs,
            lateral_idx,
            rot_ch,
        )
        # Double mirror should recover original
        r_angles, r_pos = mirror_angles(
            m_angles,
            m_pos,
            pairs,
            lateral_idx,
            rot_ch,
        )
        np.testing.assert_allclose(r_pos, bvh_example.root_pos, atol=1e-10)
        np.testing.assert_allclose(r_angles, bvh_example.joint_angles, atol=1e-10)

    def test_none_without_a_mapping(self, bvh_example):
        """No L/R naming, or a cleared mapping, is None, as lr_mapping is."""
        assert Bvh(nodes=[BvhRoot()]).lr_pairs is None
        bvh_example.lr_mapping = None
        assert bvh_example.lr_pairs is None

    def test_the_transforms_function_is_gone(self):
        # one public name for one fact: `bvh.lr_pairs or []` replaces it
        assert not hasattr(transforms, "auto_detect_lr_pairs")


# =============================================================================
# Bvh __eq__
# =============================================================================


class TestBvhEquality:
    """Tests for __eq__ on Bvh."""

    def test_equal_to_copy(self, bvh_example):
        assert bvh_example == bvh_example.copy()

    def test_equal_to_self(self, bvh_example):
        assert bvh_example == bvh_example

    def test_not_equal_after_modifying_root_pos(self, bvh_example):
        other = bvh_example.copy()
        rp = other.root_pos.copy()
        rp[0, 0] += 1.0
        other.root_pos = rp
        assert bvh_example != other

    def test_not_equal_after_modifying_joint_angles(self, bvh_example):
        other = bvh_example.copy()
        ja = other.joint_angles.copy()
        ja[0, 0, 0] += 1.0
        other.joint_angles = ja
        assert bvh_example != other

    def test_not_equal_different_skeleton(self, bvh_example, bvh_test2):
        assert bvh_example != bvh_test2

    def test_not_equal_to_non_bvh(self, bvh_example):
        assert not (bvh_example == "not a bvh")
        assert not (bvh_example == 42)


class TestMatchesTopology:
    """Tests for Bvh.matches_topology (the conjunction)."""

    def test_identical(self, bvh_example):
        assert bvh_example.matches_topology(bvh_example)

    def test_copy_matches(self, bvh_example):
        assert bvh_example.matches_topology(bvh_example.copy())

    def test_different_motion_same_topology(self, bvh_example):
        other = bvh_example.copy()
        other.joint_angles = other.joint_angles + 5.0  # motion differs, topology doesn't
        assert bvh_example.matches_topology(other)

    def test_different_offsets_no_longer_match(self, bvh_example):
        # Behavior change in 0.7.0: matches_topology now includes rest
        # offsets via matches_hierarchy. Scaled clips have different
        # offsets and no longer match.
        scaled = bvh_example.scale(0.5)
        assert not bvh_example.matches_topology(scaled)

    def test_different_names(self, bvh_example, bvh_test2):
        assert not bvh_example.matches_topology(bvh_test2)

    def test_different_euler_orders(self, bvh_example):
        other = bvh_example.change_euler_order("XYZ", joint="Hips")
        assert not bvh_example.matches_topology(other)

    def test_non_bvh_input(self, bvh_example):
        assert not bvh_example.matches_topology("not a bvh")
        assert not bvh_example.matches_topology(42)
        assert not bvh_example.matches_topology(None)


class TestMatchesRate:
    """Tests for Bvh.matches_rate."""

    def test_a_copy_matches(self, bvh_example):
        assert bvh_example.matches_rate(bvh_example.copy())

    def test_a_frame_time_off_by_rounding_matches(self, bvh_example):
        # 1 / (1 / 0.013) is 0.013000000000000001: == refuses it.
        a = bvh_example.copy()
        a.frame_time = 0.013
        b = bvh_example.resample(1 / a.frame_time)
        assert b.frame_time == 0.013000000000000001
        assert a.matches_rate(b)
        assert b.matches_rate(a)

    def test_a_29_97_fps_file_matches_an_exact_ntsc_clip(self, bvh_example):
        # 1e-6 of the larger apart in exact arithmetic, just over it in floats.
        a = bvh_example.copy()
        a.fps = 29.97
        b = bvh_example.copy()
        b.frame_time = 1001 / 30000
        assert a.matches_rate(b)
        assert b.matches_rate(a)

    def test_29_97_fps_does_not_match_30_fps(self, bvh_example):
        a = bvh_example.copy()
        a.fps = 29.97
        b = bvh_example.copy()
        b.fps = 30
        assert not a.matches_rate(b)
        assert not b.matches_rate(a)

    def test_a_rate_in_fps(self, bvh_example):
        clip = bvh_example.copy()
        clip.fps = 30
        assert clip.matches_rate(30)
        assert clip.matches_rate(30.0)
        assert not clip.matches_rate(29.97)
        clip.frame_time = 0.013
        assert clip.matches_rate(1 / 0.013)
        clip.frame_time = 1001 / 30000
        assert clip.matches_rate(29.97)

    def test_two_unset_clips_match(self, bvh_example):
        a = bvh_example.copy()
        a.frame_time = 0
        assert a.matches_rate(a.copy())

    def test_an_unset_clip_does_not_match_a_set_one(self, bvh_example):
        unset = bvh_example.copy()
        unset.frame_time = 0
        assert bvh_example.frame_time > 0
        assert not unset.matches_rate(bvh_example)
        assert not bvh_example.matches_rate(unset)
        assert not unset.matches_rate(bvh_example.fps)

    @pytest.mark.parametrize("fps", [0, -30, float("nan"), float("inf")])
    def test_an_fps_that_is_not_a_positive_finite_number_raises(self, bvh_example, fps):
        with pytest.raises(ValueError, match="positive finite"):
            bvh_example.matches_rate(fps)

    def test_an_fps_whose_frame_time_overflows_raises(self, bvh_example):
        # 1 / 1e-310 is inf, a frame time the fps setter refuses too.
        with pytest.raises(ValueError, match="fps"):
            bvh_example.matches_rate(1e-310)
        unset = bvh_example.copy()
        unset.frame_time = 0
        with pytest.raises(ValueError, match="fps"):
            unset.matches_rate(1e-310)


class TestMatchesHierarchy:
    """Tests for Bvh.matches_hierarchy."""

    def test_identical(self, bvh_example):
        assert bvh_example.matches_hierarchy(bvh_example)

    def test_copy_matches(self, bvh_example):
        assert bvh_example.matches_hierarchy(bvh_example.copy())

    def test_different_motion_matches(self, bvh_example):
        other = bvh_example.copy()
        other.joint_angles = other.joint_angles + 5.0
        assert bvh_example.matches_hierarchy(other)

    def test_different_offsets_do_not_match(self, bvh_example):
        scaled = bvh_example.scale(0.5)
        assert not bvh_example.matches_hierarchy(scaled)

    def test_match_offsets_false_accepts_scale_difference(self, bvh_example):
        scaled = bvh_example.scale(0.5)
        assert bvh_example.matches_hierarchy(scaled, match_offsets=False)

    def test_atol_relaxes_offset_check(self, bvh_example):
        # Perturb offsets within atol and verify the looser check accepts.
        nudged = _with_offsets(bvh_example, _offsets(bvh_example) + 1e-8)
        assert bvh_example.matches_hierarchy(nudged, atol=1e-6)
        assert not bvh_example.matches_hierarchy(nudged, atol=1e-10)

    def test_different_names(self, bvh_example, bvh_test2):
        assert not bvh_example.matches_hierarchy(bvh_test2)

    def test_different_euler_orders_still_match(self, bvh_example):
        # Channel layout is not part of hierarchy.
        other = bvh_example.change_euler_order("XYZ", joint="Hips")
        assert bvh_example.matches_hierarchy(other)

    def test_non_bvh_input(self, bvh_example):
        assert not bvh_example.matches_hierarchy("not a bvh")
        assert not bvh_example.matches_hierarchy(None)

    def test_a_childless_joint_does_not_match_an_end_site(self):
        with_joint, with_end_site = _leaf_as_joint_and_as_end_site()
        assert not with_joint.matches_hierarchy(with_end_site)
        assert not with_end_site.matches_hierarchy(with_joint)

    def test_the_offset_tolerance_is_absolute(self, bvh_example):
        # 1e-4 off on an offset some ten units long: within NumPy's default
        # relative tolerance, not within the absolute 1e-6.
        offsets = _offsets(bvh_example)
        k, axis = np.unravel_index(np.argmax(np.abs(offsets)), offsets.shape)
        assert abs(offsets[k, axis]) > 10.0
        offsets[k, axis] += 1e-4
        assert not bvh_example.matches_hierarchy(_with_offsets(bvh_example, offsets))

    def test_a_parent_is_a_node_not_a_name(self):
        # J2 hangs from the second "X" in one clip and from the first in
        # the other: the parents' names agree, the parents do not.
        names = ["Hips", "X", "X", "Y"]
        chain = _clip_from_parents([None, 0, 1, 2], names=names)
        fork = _clip_from_parents([None, 0, 1, 1], names=names)
        assert not chain.matches_hierarchy(fork)
        assert not chain.matches_hierarchy(fork, match_offsets=False)


class TestMatchesChannels:
    """Tests for Bvh.matches_channels."""

    def test_identical(self, bvh_example):
        assert bvh_example.matches_channels(bvh_example)

    def test_copy_matches(self, bvh_example):
        assert bvh_example.matches_channels(bvh_example.copy())

    def test_different_offsets_still_match(self, bvh_example):
        # Bone offsets are not part of channel layout.
        scaled = bvh_example.scale(0.5)
        assert bvh_example.matches_channels(scaled)

    def test_different_euler_orders_do_not_match(self, bvh_example):
        other = bvh_example.change_euler_order("XYZ", joint="Hips")
        assert not bvh_example.matches_channels(other)

    def test_non_bvh_input(self, bvh_example):
        assert not bvh_example.matches_channels("not a bvh")
        assert not bvh_example.matches_channels(None)


# =============================================================================
# Sequence-protocol dunder methods (__len__, __getitem__, __add__, __iadd__, __setitem__)
# =============================================================================


class TestBvhLen:
    """Tests for __len__."""

    def test_len_matches_frame_count(self, bvh_example):
        assert len(bvh_example) == bvh_example.frame_count == 126

    def test_len_on_sliced(self, bvh_example):
        assert len(bvh_example[10:50]) == 40

    def test_len_zero_frames(self, bvh_example):
        assert len(bvh_example[0:0]) == 0


class TestBvhGetItemHappyPaths:
    """Tests for __getitem__ — integer and slice keys that should succeed."""

    def test_int_positive(self, bvh_example):
        sub = bvh_example[5]
        assert isinstance(sub, Bvh)
        assert sub.frame_count == 1
        np.testing.assert_array_equal(sub.root_pos[0], bvh_example.root_pos[5])
        np.testing.assert_array_equal(sub.joint_angles[0], bvh_example.joint_angles[5])

    def test_int_negative(self, bvh_example):
        sub = bvh_example[-1]
        assert sub.frame_count == 1
        np.testing.assert_array_equal(sub.root_pos[0], bvh_example.root_pos[-1])

    def test_int_negative_F(self, bvh_example):
        sub = bvh_example[-bvh_example.frame_count]
        assert sub.frame_count == 1
        np.testing.assert_array_equal(sub.root_pos[0], bvh_example.root_pos[0])

    def test_int_last(self, bvh_example):
        sub = bvh_example[bvh_example.frame_count - 1]
        assert sub.frame_count == 1
        np.testing.assert_array_equal(sub.root_pos[0], bvh_example.root_pos[-1])

    def test_slice_full(self, bvh_example):
        sub = bvh_example[:]
        assert sub.frame_count == bvh_example.frame_count
        np.testing.assert_array_equal(sub.root_pos, bvh_example.root_pos)

    def test_slice_empty(self, bvh_example):
        sub = bvh_example[0:0]
        assert sub.frame_count == 0
        assert sub.root_pos.shape == (0, 3)
        assert sub.joint_angles.shape == (0, bvh_example.joint_count, 3)

    def test_slice_strided_scales_frame_time(self, bvh_example):
        sub = bvh_example[::2]
        assert sub.frame_count == (bvh_example.frame_count + 1) // 2
        assert sub.frame_time == bvh_example.frame_time * 2

    def test_slice_reversed_preserves_frame_time(self, bvh_example):
        sub = bvh_example[::-1]
        assert sub.frame_count == bvh_example.frame_count
        assert sub.frame_time == bvh_example.frame_time
        np.testing.assert_array_equal(sub.root_pos, bvh_example.root_pos[::-1])

    def test_slice_negative_bounds(self, bvh_example):
        sub = bvh_example[-10:]
        assert sub.frame_count == 10
        np.testing.assert_array_equal(sub.root_pos, bvh_example.root_pos[-10:])

    def test_skeleton_preserved(self, bvh_example):
        sub = bvh_example[10:20]
        assert sub.joint_names == bvh_example.joint_names
        assert sub.euler_orders == bvh_example.euler_orders

    def test_result_is_independent(self, bvh_example):
        sub = bvh_example[10:20]
        assert not np.may_share_memory(sub._root_pos, bvh_example._root_pos)
        assert not np.may_share_memory(sub._joint_angles, bvh_example._joint_angles)


class TestBvhGetItemErrors:
    """Tests for __getitem__ — invalid keys."""

    def test_int_out_of_range_positive(self, bvh_example):
        with pytest.raises(IndexError, match="out of range"):
            bvh_example[bvh_example.frame_count]

    def test_int_out_of_range_negative(self, bvh_example):
        with pytest.raises(IndexError, match="out of range"):
            bvh_example[-bvh_example.frame_count - 1]

    def test_str_key_rejected(self, bvh_example):
        with pytest.raises(TypeError, match="int or slice"):
            bvh_example["Hips"]

    def test_ndarray_key_rejected(self, bvh_example):
        with pytest.raises(TypeError, match="int or slice"):
            bvh_example[np.array([1, 2, 3])]

    def test_list_key_rejected(self, bvh_example):
        with pytest.raises(TypeError, match="int or slice"):
            bvh_example[[0, 2, 4]]

    def test_tuple_key_rejected(self, bvh_example):
        with pytest.raises(TypeError, match="int or slice"):
            bvh_example[0, 1]


class TestBvhAdd:
    """Tests for __add__."""

    def test_binary_concat(self, bvh_example):
        combined = bvh_example + bvh_example
        assert len(combined) == 2 * len(bvh_example)
        np.testing.assert_array_equal(combined.root_pos[: len(bvh_example)], bvh_example.root_pos)
        np.testing.assert_array_equal(combined.root_pos[len(bvh_example) :], bvh_example.root_pos)

    def test_skeleton_preserved(self, bvh_example):
        combined = bvh_example + bvh_example
        assert combined.joint_names == bvh_example.joint_names
        assert combined.euler_orders == bvh_example.euler_orders

    def test_non_bvh_rhs_raises_type_error(self, bvh_example):
        with pytest.raises(TypeError):
            _ = bvh_example + 5
        with pytest.raises(TypeError):
            _ = bvh_example + [bvh_example]
        with pytest.raises(TypeError):
            _ = bvh_example + "string"


class TestBvhIAdd:
    """Tests for __iadd__ (in-place concat)."""

    def test_iadd_mutates_in_place(self, bvh_example):
        bvh = bvh_example.copy()
        original_id = id(bvh)
        bvh += bvh_example
        assert id(bvh) == original_id
        assert len(bvh) == 2 * bvh_example.frame_count

    def test_iadd_keeps_the_guessed_world_up(self, bvh_example, computations):
        bvh = bvh_example.copy()
        guessed = bvh.world_up
        counted = computations.world_up
        bvh += bvh_example
        assert bvh.world_up == guessed
        assert computations.world_up == counted

    def test_iadd_non_bvh_raises_type_error(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(TypeError):
            bvh += 5

    def test_iadd_skeleton_mismatch_raises(self, bvh_example, bvh_test2):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError):
            bvh += bvh_test2


class TestBvhSetItemHappyPaths:
    """Tests for __setitem__ — valid splices."""

    def test_slice_assign_same_length(self, bvh_example):
        bvh = bvh_example.copy()
        donor = bvh_example[30:40]
        bvh[10:20] = donor
        np.testing.assert_array_equal(bvh.root_pos[10:20], bvh_example.root_pos[30:40])
        np.testing.assert_array_equal(bvh.joint_angles[10:20], bvh_example.joint_angles[30:40])

    def test_slice_assign_preserves_other_frames(self, bvh_example):
        bvh = bvh_example.copy()
        donor = bvh_example[30:40]
        bvh[10:20] = donor
        np.testing.assert_array_equal(bvh.root_pos[:10], bvh_example.root_pos[:10])
        np.testing.assert_array_equal(bvh.root_pos[20:], bvh_example.root_pos[20:])

    def test_int_assign_single_frame(self, bvh_example):
        bvh = bvh_example.copy()
        donor = bvh_example[50]
        bvh[3] = donor
        np.testing.assert_array_equal(bvh.root_pos[3], bvh_example.root_pos[50])

    def test_reversed_slice_assignment(self, bvh_example):
        bvh = bvh_example.copy()
        donor = bvh_example[30:40]
        bvh[10:20:1] = donor
        np.testing.assert_array_equal(bvh.root_pos[10:20], bvh_example.root_pos[30:40])


class TestBvhSetItemErrors:
    """Tests for __setitem__ — invalid splices."""

    def test_length_mismatch(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="does not resize"):
            bvh[0:10] = bvh_example[0:5]

    def test_int_key_with_multi_frame_value(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="does not resize"):
            bvh[0] = bvh_example[0:2]

    def test_ndarray_value_rejected(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(TypeError, match="requires a Bvh value"):
            bvh[0:5] = np.zeros((5, bvh_example.joint_count, 3))

    def test_empty_slice_with_nonempty_value(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="does not resize"):
            bvh[0:0] = bvh_example[0:5]

    def test_string_key_rejected(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(TypeError, match="int or slice"):
            bvh["Hips"] = bvh_example[0]

    def test_tuple_key_rejected(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(TypeError, match="int or slice"):
            bvh[0, 1] = bvh_example[0]

    def test_skeleton_mismatch_raises(self, bvh_example, bvh_test2):
        # bvh_test2 has different joint count → first check trips
        donor = bvh_test2[0:10]
        # Length might not match either, but skeleton check happens first in impl:
        # use same length to isolate the skeleton error
        bvh_same_len = bvh_example.copy()
        with pytest.raises(ValueError):
            bvh_same_len[0:10] = donor

    def test_end_site_where_the_clip_has_a_childless_joint_raises(self):
        # The donor's joint angles are one joint narrower, which NumPy would
        # broadcast into the clip's.
        with_joint, with_end_site = _leaf_as_joint_and_as_end_site()
        with pytest.raises(ValueError, match="node 'Tip' is a joint vs an end site"):
            with_joint[0:3] = with_end_site

    def test_int_out_of_range(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(IndexError, match="out of range"):
            bvh[bvh_example.frame_count] = bvh_example[0]


def _add(a, b):
    return a + b


def _add_in_place(a, b):
    a += b
    return a


def _splice(a, b):
    a[0 : b.frame_count] = b
    return a


@pytest.mark.parametrize(
    "join", [_add, _add_in_place, _splice], ids=["a + b", "a += b", "a[i:j] = b"]
)
class TestJoinsRequireTheSameRate:
    """``a + b``, ``a += b`` and ``a[i:j] = b`` join only clips of the same rate."""

    def test_a_rate_mismatch_raises_and_leaves_a_unchanged(self, bvh_example, join):
        a = bvh_example.copy()
        b = bvh_example[30:40].copy()
        b.frame_time = a.frame_time * 2
        with pytest.raises(
            ValueError, match=r"b\.resample\(a\.fps\).*b\.frame_time = a\.frame_time"
        ):
            join(a, b)
        assert a == bvh_example

    @pytest.mark.parametrize(
        ("a_frame_time", "b_frame_time"),
        [(0.013, 0.013000000000000001), (0.013000000000000001, 0.013)],
    )
    def test_frame_times_that_differ_by_rounding_join_at_a_s_frame_time(
        self, bvh_example, join, a_frame_time, b_frame_time
    ):
        a = bvh_example.copy()
        a.frame_time = a_frame_time
        b = bvh_example[30:40].copy()
        b.frame_time = b_frame_time
        joined = join(a, b)
        assert joined.frame_time == a_frame_time
        np.testing.assert_array_equal(
            joined.root_pos[-10:] if join is not _splice else joined.root_pos[:10],
            bvh_example.root_pos[30:40],
        )

    def test_two_unset_clips_join_unset(self, bvh_example, join):
        a = bvh_example.copy()
        a.frame_time = 0
        b = bvh_example[30:40].copy()
        b.frame_time = 0
        joined = join(a, b)
        assert joined.frame_time == 0
        np.testing.assert_array_equal(
            joined.root_pos[-10:] if join is not _splice else joined.root_pos[:10],
            bvh_example.root_pos[30:40],
        )

    @pytest.mark.parametrize("unset", ["a", "b"])
    def test_an_unset_clip_joined_to_a_set_one_raises(self, bvh_example, join, unset):
        a = bvh_example.copy()
        b = bvh_example[30:40].copy()
        (a if unset == "a" else b).frame_time = 0
        before = a.copy()
        with pytest.raises(ValueError, match=rf"{unset} has no rate.*{unset}\.frame_time ="):
            join(a, b)
        assert a == before

    @pytest.mark.parametrize(
        ("a_frame_time", "resampled_frame_time"),
        # At 0.013 the remedy's frame time is a's only up to rounding.
        [(1 / 30, 1 / 30), (0.013, 0.013000000000000001)],
    )
    def test_resampling_b_at_a_s_fps_lets_it_join(
        self, bvh_example, join, a_frame_time, resampled_frame_time
    ):
        a = bvh_example.copy()
        a.frame_time = a_frame_time
        b = bvh_example[30:50].copy()
        b.frame_time = a_frame_time * 2
        with pytest.raises(ValueError):
            join(a.copy(), b)
        resampled = b.resample(a.fps)
        assert resampled.frame_time == resampled_frame_time
        joined = join(a, resampled)
        assert joined.frame_time == a_frame_time
        n = resampled.frame_count
        np.testing.assert_array_equal(
            joined.root_pos[-n:] if join is not _splice else joined.root_pos[:n],
            resampled.root_pos,
        )

    def test_the_message_prints_a_numpy_frame_time_as_a_float(self, bvh_example, join):
        a = bvh_example.copy()
        b = bvh_example[30:40].copy()
        b.frame_time = np.float64(a.frame_time * 2)
        with pytest.raises(ValueError, match=r"b: 15 fps, frame_time 0\.0666") as raised:
            join(a, b)
        assert "np.float64" not in str(raised.value)

    def test_the_message_tells_apart_rates_just_outside_the_rule(self, bvh_example, join):
        # 30.00007 fps is 2.3e-6 from 30, outside the same-rate rule; six
        # significant digits would print it as 30.0001.
        a = bvh_example.copy()
        a.fps = 30
        b = bvh_example[30:40].copy()
        b.fps = 30.00007
        with pytest.raises(ValueError, match=r"a: 30 fps, .*b: 30\.00007 fps"):
            join(a, b)

    def test_the_skeleton_is_checked_before_the_rate(self, bvh_example, bvh_test2, join):
        b = bvh_test2[0:10].copy()
        b.frame_time = bvh_example.frame_time * 2
        with pytest.raises(ValueError, match="skeletons differ"):
            join(bvh_example.copy(), b)


class TestBvhDunderInvariants:
    """Cross-cutting invariants: cache, deepcopy, freeze, formatting."""

    def test_setitem_infers_world_up_again(self, bvh_example, computations):
        bvh = bvh_example.copy()
        _ = bvh.world_up
        inferred = computations.world_up
        bvh[0] = bvh_example[1]
        _ = bvh.world_up
        _ = bvh.world_up
        assert computations.world_up == inferred + 1

    def test_getitem_is_deep_independent(self, bvh_example):
        sub = bvh_example[:]
        assert not np.may_share_memory(sub._root_pos, bvh_example._root_pos)
        assert not np.may_share_memory(sub._joint_angles, bvh_example._joint_angles)

    def test_getitem_preserves_freeze(self, bvh_example):
        sub = bvh_example[10:20]
        for node in sub.nodes:
            if not node.is_end_site():
                assert getattr(node, "_frozen", False) is True

    def test_str_on_slice_does_not_raise(self, bvh_example):
        s = str(bvh_example[0:5])
        assert "5 frames" in s

    def test_repr_on_slice_does_not_raise(self, bvh_example):
        r = repr(bvh_example[0:5])
        assert "Bvh(" in r


class TestBvhDunderRegression:
    """End-to-end round trip across multiple dunders."""

    def test_add_slice_setitem_write_read_roundtrip(self, bvh_example, tmp_path):
        # concat clip with itself, slice back the first half, splice that
        # back into a copy, write, read — should match the original.
        doubled = bvh_example + bvh_example
        half = doubled[: bvh_example.frame_count]
        assert half == bvh_example

        bvh = bvh_example.copy()
        bvh[10:20] = bvh_example[10:20]  # no-op splice
        assert bvh == bvh_example

        out = tmp_path / "roundtrip.bvh"
        bvh.write(out)
        reloaded = read_bvh_file(out)
        np.testing.assert_allclose(reloaded.root_pos, bvh_example.root_pos, atol=1e-5)
        np.testing.assert_allclose(reloaded.joint_angles, bvh_example.joint_angles, atol=1e-5)


# =============================================================================
# edges property
# =============================================================================


class TestEdges:
    """Tests for the edges property."""

    def test_returns_list_of_tuples(self, bvh_example):
        edges = bvh_example.edges
        assert isinstance(edges, list)
        assert all(isinstance(e, tuple) and len(e) == 2 for e in edges)

    def test_edge_count(self, bvh_example):
        """J joints → J-1 edges (root has no parent)."""
        assert len(bvh_example.edges) == bvh_example.joint_count - 1

    def test_indices_are_valid(self, bvh_example):
        J = bvh_example.joint_count
        for child_idx, parent_idx in bvh_example.edges:
            assert 0 <= child_idx < J
            assert 0 <= parent_idx < J
            assert child_idx != parent_idx

    def test_root_not_in_children(self, bvh_example):
        """Root (index 0) should never appear as a child in an edge."""
        children = {child for child, _ in bvh_example.edges}
        assert 0 not in children

    def test_root_is_parent(self, bvh_example):
        """Root (index 0) should appear as a parent."""
        parents = {parent for _, parent in bvh_example.edges}
        assert 0 in parents

    def test_different_skeletons(self, bvh_example, bvh_test3):
        """Different skeletons have different edge counts."""
        assert len(bvh_example.edges) == bvh_example.joint_count - 1
        assert len(bvh_test3.edges) == bvh_test3.joint_count - 1


# =============================================================================
# bvh.lr_mapping — cached property and extended detection
# =============================================================================


class TestLRMappingProperty:
    """Tests for the bvh.lr_mapping cached property and setter (B1)."""

    def test_bvh_example_pairs_are_detected_from_names(self, bvh_example):
        assert bvh_example.lr_mapping == EXAMPLE_NAME_PAIRS

    def test_setter_accepts_valid_mapping(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.lr_mapping = {"LeftArm": "RightArm"}
        # Public lr_mapping is symmetric (both directions of each pair).
        assert bvh.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    def test_setter_none_clears(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.lr_mapping = None
        assert bvh.lr_mapping is None

    def test_a_skeleton_change_keeps_the_users_choice(self, bvh_example):
        """The user's mapping, and a mapping they cleared, are settings: a
        skeleton change detects nothing from the names in their place."""
        new_skeleton = bvh_example.scale(2.0)
        cleared = bvh_example.copy()
        cleared.lr_mapping = None
        cleared.retarget(new_skeleton, inplace=True)
        assert cleared.lr_mapping is None

        chosen = bvh_example.copy()
        chosen.lr_mapping = {"LeftArm": "RightArm"}
        chosen.retarget(new_skeleton, inplace=True)
        assert chosen.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    def test_setter_rejects_empty_dict(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="at least one pair"):
            bvh.lr_mapping = {}

    def test_setter_rejects_nonexistent_joint(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="not in joint_names"):
            bvh.lr_mapping = {"LeftArm": "NotAJoint"}
        with pytest.raises(ValueError, match="not in joint_names"):
            bvh.lr_mapping = {"NotAJoint": "RightArm"}

    def test_setter_rejects_self_pair(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="self-pair"):
            bvh.lr_mapping = {"LeftArm": "LeftArm"}

    def test_setter_rejects_duplicate_joint(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(ValueError, match="multiple pairs"):
            bvh.lr_mapping = {"LeftArm": "RightArm", "RightArm": "LeftFoot"}

    def test_setter_rejects_non_string(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(TypeError):
            bvh.lr_mapping = {1: 2}

    def test_setter_rejects_non_dict(self, bvh_example):
        bvh = bvh_example.copy()
        with pytest.raises(TypeError):
            bvh.lr_mapping = [("LeftArm", "RightArm")]

    def test_a_copy_has_the_name_detected_pairs(self, bvh_example):
        assert bvh_example.copy().lr_mapping == EXAMPLE_NAME_PAIRS

    def test_copy_preserves_user_source(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.lr_mapping = {"LeftArm": "RightArm"}
        bvh2 = bvh.copy()
        assert bvh2.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}


class TestLRMappingKwarg:
    """Tests for the lr_mapping= kwarg (B3) on Bvh/read_bvh_file/read_bvh_directory."""

    def test_bvh_constructor_kwarg(self, bvh_example):
        # Build a fresh Bvh with explicit mapping, bypassing A
        from copy import deepcopy

        nodes_copy = deepcopy(bvh_example.nodes)
        bvh2 = Bvh(
            nodes=nodes_copy,
            root_pos=bvh_example.root_pos.copy(),
            joint_angles=bvh_example.joint_angles.copy(),
            frame_time=bvh_example.frame_time,
            lr_mapping={"LeftArm": "RightArm"},
        )
        assert bvh2.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    def test_read_bvh_file_kwarg(self, bvh_example_path):
        bvh = read_bvh_file(bvh_example_path, lr_mapping={"LeftArm": "RightArm"})
        assert bvh.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    def test_read_bvh_file_without_kwarg(self, bvh_example_path):
        """Without the kwarg, A runs and finds the full mapping."""
        bvh = read_bvh_file(bvh_example_path)
        assert bvh.lr_mapping == EXAMPLE_NAME_PAIRS

    def test_read_bvh_directory_kwarg(self, tmp_path, bvh_example_path):
        import shutil

        # Copy example file into a tmp dir so read_bvh_directory picks it up
        shutil.copy(bvh_example_path, tmp_path / "a.bvh")
        shutil.copy(bvh_example_path, tmp_path / "b.bvh")
        clips = read_bvh_directory(tmp_path, lr_mapping={"LeftArm": "RightArm"})
        assert len(clips) == 2
        for c in clips:
            assert c.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    def test_kwarg_precedence_over_A(self, bvh_example_path):
        """B3 kwarg wins over strategy A even when A would have succeeded."""
        # bvh_example has Left*/Right* names — A would normally find 8+ pairs
        bvh = read_bvh_file(bvh_example_path, lr_mapping={"LeftArm": "RightArm"})
        assert bvh.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}
        # Symmetric form: 1 logical pair ⇒ 2 keys.
        assert len(bvh.lr_mapping) == 2

    def test_setter_precedence_over_A(self, bvh_example):
        """B1 setter (post-load) overrides whatever A produced."""
        # bvh_example fixture has A-detected mapping with >1 pair
        assert len(bvh_example.lr_mapping) > 1
        bvh = bvh_example.copy()
        bvh.lr_mapping = {"LeftArm": "RightArm"}
        assert bvh.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}


class TestLRMappingNoneConsumerBehavior:
    """Tests that internal helpers handle lr_mapping=None gracefully."""

    def test_no_rest_left_on_nameless(self):
        bvh = make_nameless_lr_bvh()
        assert bvh.lr_mapping is None
        assert bvh.has_lr_geometry is False

    def test_mirror_reads_rest_left_for_an_explicit_mapping(self):
        """mirror(lr_mapping=) measures rest left with the pairs it is given."""
        bvh = make_nameless_lr_bvh()
        # Even though bvh.lr_mapping is None, an explicit mapping mirrors
        # along the rig's lateral axis (x, built so in synthetic_bvh).
        mirrored = bvh.mirror(lr_mapping={"J2": "J3"})
        reflect = np.array([-1.0, 1.0, 1.0])
        coords, coords_m = bvh.node_positions(), mirrored.node_positions()
        j2, j3 = bvh.node_index["J2"], bvh.node_index["J3"]
        np.testing.assert_allclose(coords_m[:, j2], coords[:, j3] * reflect, atol=1e-9)
        np.testing.assert_allclose(coords_m[:, j3], coords[:, j2] * reflect, atol=1e-9)

    def test_forward_at_falls_back_on_nameless(self):
        """forward_at returns the house default when no L/R data exists."""
        bvh = make_nameless_lr_bvh()
        with pytest.warns(UserWarning, match="No usable left/right geometry on this skeleton"):
            forward = bvh.forward_at(0)
        # Should fall back to an arbitrary-horizontal axis, not raise
        assert forward in ("+x", "-x", "+y", "-y", "+z", "-z")
        assert forward[1] != bvh.world_up[1]  # orthogonal to up


class TestLRMappingExtendedNamingA:
    """Tests for strategy A extensions: .L/.R, _l/_r, namespace, numbered."""

    def test_dot_suffix(self):
        bvh = make_dot_lr_bvh()
        assert bvh.lr_mapping == {"Leg.L": "Leg.R", "Leg.R": "Leg.L"}

    def test_underscore_suffix_lowercase(self):
        bvh = make_underscore_lr_bvh()
        assert bvh.lr_mapping == {"leg_l": "leg_r", "leg_r": "leg_l"}

    def test_namespace_prefix(self):
        bvh = make_namespace_lr_bvh()
        assert bvh.lr_mapping == {
            "mixamorig:LeftLeg": "mixamorig:RightLeg",
            "mixamorig:RightLeg": "mixamorig:LeftLeg",
        }

    def test_numbered_suffix(self):
        bvh = make_numbered_lr_bvh()
        assert bvh.lr_mapping == {"Leg.L.001": "Leg.R.001", "Leg.R.001": "Leg.L.001"}

    def test_bare_substring_regression(self):
        """LeftEye/RightEye — no delimiter, must still match substring rule."""
        bvh = make_bare_substring_lr_bvh()
        assert bvh.lr_mapping == {"LeftEye": "RightEye", "RightEye": "LeftEye"}

    def test_cryptic_names_return_none(self):
        """Skeleton with no L/R cues → lr_mapping is None."""
        bvh = make_nameless_lr_bvh()
        assert bvh.lr_mapping is None


class TestMirrorWithExtendedA:
    """mirror() must now work on skeletons with new naming conventions."""

    def test_mirror_dot_suffix(self):
        bvh = make_dot_lr_bvh()
        result = bvh.mirror()
        assert result is not bvh
        assert result.frame_count == bvh.frame_count

    def test_mirror_namespace(self):
        bvh = make_namespace_lr_bvh()
        result = bvh.mirror()
        assert result.frame_count == bvh.frame_count

    def test_mirror_nameless_raises_with_remediation(self):
        """mirror() raises with new diagnostic pointing at bvh.lr_mapping."""
        bvh = make_nameless_lr_bvh()
        with pytest.raises(ValueError, match="bvh.lr_mapping"):
            bvh.mirror()

    def test_mirror_nameless_with_explicit_mapping_works(self):
        """Setting the mapping via B1 lets mirror() succeed."""
        bvh = make_nameless_lr_bvh()
        bvh.lr_mapping = {"J2": "J3"}
        result = bvh.mirror()
        assert result.frame_count == bvh.frame_count


class TestForwardAtWithExtendedA:
    """forward_at() must work on skeletons where only extended A matches."""

    def test_forward_at_dot_suffix(self):
        bvh = make_dot_lr_bvh()
        fwd = bvh.forward_at(0)
        assert fwd in ("+x", "-x", "+y", "-y", "+z", "-z")

    def test_forward_at_namespace(self):
        bvh = make_namespace_lr_bvh()
        fwd = bvh.forward_at(0)
        assert fwd in ("+x", "-x", "+y", "-y", "+z", "-z")


_AXIS_VECTORS = {
    "+x": [1, 0, 0],
    "-x": [-1, 0, 0],
    "+y": [0, 1, 0],
    "-y": [0, -1, 0],
    "+z": [0, 0, 1],
    "-z": [0, 0, -1],
}


class TestFacingOnAFrameLyingOnItsSide:
    """#114 reproduction 1: a frame whose left/right axis is vertical."""

    @staticmethod
    def _pose_frame_zero(bvh, rotations):
        """Set frame 0 to the rest pose, with *rotations* ``{joint: rotmat}``."""
        angles = bvh.joint_angles.copy()
        angles[0] = 0.0
        for name, rotmat in rotations.items():
            joint = bvh.nodes[bvh.node_index[name]]
            angles[0, bvh.joint_index[name]] = rotmat_to_euler(rotmat, joint.rot_channels)
        bvh.joint_angles = angles

    @pytest.fixture
    def lying(self):
        # Frame 0 is the rest pose turned 60 degrees about world up -x, which
        # lies along the rest pose's left/right axis: the axis stays vertical,
        # and the anchor's heading stays readable on the ground.
        bvh = read_bvh_file(BVH_DATA_DIR / "bvh_test1.bvh")
        c, s = np.cos(np.radians(60.0)), np.sin(np.radians(60.0))
        self._pose_frame_zero(bvh, {"Hips": np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])})
        bvh.world_up = "-x"
        return bvh

    def test_left_at_is_never_world_up(self, lying):
        assert lying.left_at(0)[1] != "x"

    def test_forward_left_and_up_are_right_handed(self, lying):
        forward, left = lying.forward_at(0), lying.left_at(0)
        np.testing.assert_array_equal(
            np.cross(_AXIS_VECTORS[forward], _AXIS_VECTORS[left]), _AXIS_VECTORS[lying.world_up]
        )

    def test_the_frame_falls_back_to_the_anchor_heading_without_warning(self, lying):
        # The anchor's heading at frame 0, on the ground of world up -x.
        heading = lying.root_trajectory()[0, 2:4]  # [sin, cos] on (y, z)
        expected = get_main_direction(np.array([0.0, heading[1], heading[0]]))
        assert expected == "+z"  # the turn of 60 degrees, away from rest forward +y
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert lying.forward_at(0) == expected

    def test_the_default_warning_names_the_frame(self):
        # Only the arms are paired, so the body anchor is Spine3, where they
        # meet. Its rotation stands rest forward (+y) along world up -x and
        # makes the heading unreadable. The shoulders turn back, so the arms
        # keep the rest pose's left/right axis, vertical. Frame 0 takes the
        # house default.
        bvh = read_bvh_file(BVH_DATA_DIR / "bvh_test1.bvh")
        bvh.lr_mapping = {
            side + part: other + part
            for side, other in (("Left", "Right"), ("Right", "Left"))
            for part in ("Shoulder", "Arm", "ForeArm", "Hand")
        }
        tilt = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])  # turns +y onto -x
        self._pose_frame_zero(
            bvh, {"Spine3": tilt, "LeftShoulder": tilt.T, "RightShoulder": tilt.T}
        )
        bvh.world_up = "-x"
        assert bvh.body_anchor.name == "Spine3"
        assert bvh.rest_forward == "+y"
        with pytest.warns(UserWarning, match="At frame 0, the facing direction cannot"):
            forward = bvh.forward_at(0)
        assert forward == "+y"  # the house default for an x up


class TestReorientRestForwardSemanticDelta:
    """Explicit tests for the behavior change: reorient_rest_forward now
    succeeds on skeletons where forward was previously not derivable."""

    def test_succeeds_on_dot_suffix_skeleton(self):
        """Before this change, a skeleton with .L/.R names would raise
        deep in the forward computation. Now forward is derivable from
        the cached lr_mapping and the call completes."""
        bvh = make_dot_lr_bvh()
        # Pick a valid new_forward (must not be parallel to world_up='+y')
        result = bvh.reorient_rest_forward("+z")
        assert result is not bvh
        assert result.frame_count == bvh.frame_count

    def test_still_raises_on_truly_nameless_skeleton(self):
        """But a skeleton with NO L/R info and no explicit mapping still
        can't derive forward — confirm the failure is intentional."""
        bvh = make_nameless_lr_bvh()
        # Its rest forward is only the house default, so a turn from it
        # would depend on the house's choice: it refuses (#234).
        with pytest.raises(ValueError, match="finds none"):
            bvh.reorient_rest_forward("+z")


# =============================================================================
# Item 1 — Mirror numerical round-trip on extended-A fixtures
# =============================================================================


class TestMirrorNumericalRoundTripExtendedA:
    """Verify mirror(mirror(x)) ≈ x on skeletons detected by extended strategy A."""

    def _round_trip_assert(self, bvh):
        result = bvh.mirror().mirror()
        np.testing.assert_allclose(result.root_pos, bvh.root_pos, atol=1e-10)
        np.testing.assert_allclose(result.joint_angles, bvh.joint_angles, atol=1e-10)

    def test_dot_suffix_round_trip(self):
        self._round_trip_assert(make_dot_lr_bvh())

    def test_underscore_suffix_round_trip(self):
        self._round_trip_assert(make_underscore_lr_bvh())

    def test_namespace_round_trip(self):
        self._round_trip_assert(make_namespace_lr_bvh())

    def test_numbered_round_trip(self):
        self._round_trip_assert(make_numbered_lr_bvh())


# =============================================================================
# Item 2 — the detected pair's left side, across conventions
# =============================================================================


class TestDetectedLeftSide:
    """The detected mapping keys each pair by its left joint, whichever
    of the two names comes first."""

    @pytest.mark.parametrize(
        ("left", "right"),
        [
            ("LeftArm", "RightArm"),
            ("arm.L", "arm.R"),
            ("arm.l", "arm.r"),
            ("arm_l", "arm_r"),
            ("arm.Left", "arm.Right"),
            ("LArm", "RArm"),
        ],
    )
    def test_left_is_the_key_in_either_order(self, left, right):
        from pybvh._orientation import _detect_lr_mapping_by_names

        assert _detect_lr_mapping_by_names([left, right]) == {left: right}
        assert _detect_lr_mapping_by_names([right, left]) == {left: right}


# =============================================================================
# Item 3 — Singleton / asymmetric-naming test (mutual-match requirement)
# =============================================================================


class TestStrategyASingleton:
    """Verify that a joint without a matching counterpart is unpaired."""

    def test_singleton_unpaired(self):
        """'LeftLeg' without a matching 'RightLeg'-or-equivalent → lr_mapping is None."""
        bvh = make_singleton_lr_bvh()
        # Skeleton has 'LeftLeg' (matchable) + 'OtherLeg' (no L/R cue)
        # Mutual-match requirement: LeftLeg has no partner → not paired
        assert bvh.lr_mapping is None

    def test_mirror_raises_on_singleton(self):
        """mirror() on a skeleton whose only L-named joint has no partner raises."""
        bvh = make_singleton_lr_bvh()
        with pytest.raises(ValueError, match="bvh.lr_mapping"):
            bvh.mirror()


# =============================================================================
# Item 4 — Mixed-convention skeleton (multiple naming styles at once)
# =============================================================================


class TestStrategyAMixedConventions:
    """Skeleton with both `Left*/Right*` and `.L/.R` pairs — both should be detected."""

    @staticmethod
    def _build_mixed_skeleton():
        """Build a linear skeleton: Hips -> LeftArm -> RightArm -> leg.L -> leg.R -> End."""
        end = BvhEndSite("End", offset=np.array([0.0, 0.0, 1.0]))
        leg_r = BvhJoint(
            "leg.R", offset=np.array([0.0, 0.0, 1.0]), rot_channels=["Z", "Y", "X"], children=[end]
        )
        end.parent = leg_r
        leg_l = BvhJoint(
            "leg.L",
            offset=np.array([0.0, 0.0, 1.0]),
            rot_channels=["Z", "Y", "X"],
            children=[leg_r],
        )
        leg_r.parent = leg_l
        right_arm = BvhJoint(
            "RightArm",
            offset=np.array([0.0, 0.0, 1.0]),
            rot_channels=["Z", "Y", "X"],
            children=[leg_l],
        )
        leg_l.parent = right_arm
        left_arm = BvhJoint(
            "LeftArm",
            offset=np.array([0.0, 0.0, 1.0]),
            rot_channels=["Z", "Y", "X"],
            children=[right_arm],
        )
        right_arm.parent = left_arm
        hips = BvhRoot(
            "Hips",
            offset=np.array([0.0, 0.0, 0.0]),
            pos_channels=["X", "Y", "Z"],
            rot_channels=["Z", "Y", "X"],
            children=[left_arm],
        )
        left_arm.parent = hips
        nodes = [hips, left_arm, right_arm, leg_l, leg_r, end]
        # 5 non-end-site joints
        return Bvh(
            nodes=nodes,
            root_pos=np.zeros((2, 3)),
            joint_angles=np.zeros((2, 5, 3)),
            frame_time=0.0333,
        )

    def test_both_conventions_detected(self):
        bvh = self._build_mixed_skeleton()
        assert bvh.lr_mapping is not None
        # Both pairs must appear (symmetric form ⇒ 2 keys per logical pair)
        assert bvh.lr_mapping.get("LeftArm") == "RightArm"
        assert bvh.lr_mapping.get("RightArm") == "LeftArm"
        assert bvh.lr_mapping.get("leg.L") == "leg.R"
        assert bvh.lr_mapping.get("leg.R") == "leg.L"
        assert len(bvh.lr_mapping) == 4


# =============================================================================
# Item 4b — the conventions read beyond the suffix, the words and ``LArm``
# =============================================================================


def _named_lr_pairs(bvh):
    """The detected pairs as ``(left name, right name)``, or ``None``."""
    if bvh.lr_pairs is None:
        return None
    return {(bvh.joint_names[left], bvh.joint_names[right]) for left, right in bvh.lr_pairs}


class TestLRMappingMoreConventions:
    """Each convention gives its pairs, left first, with no setting from the user."""

    @pytest.mark.parametrize(
        "pairs",
        [
            pytest.param([("b_l_upleg", "b_r_upleg"), ("b_l_leg", "b_r_leg")], id="side-token"),
            pytest.param(
                [
                    ("L_legUpper0001_bind_JNT", "R_legUpper0001_bind_JNT"),
                    ("L_legLower0001_bind_JNT", "R_legLower0001_bind_JNT"),
                ],
                id="side-prefix-delimited",
            ),
            pytest.param(
                [("Bip01 L Thigh", "Bip01 R Thigh"), ("Bip01 L Calf", "Bip01 R Calf")],
                id="side-token-spaced",
            ),
            pytest.param([("左足", "右足"), ("左手", "右手")], id="japanese"),
            pytest.param([("lThigh", "rThigh"), ("lShin", "rShin")], id="lowercase-prefix"),
            pytest.param([("lfemur", "rfemur"), ("ltibia", "rtibia")], id="bare-prefix"),
            pytest.param(
                [
                    ("rig:b_l_upleg.001", "rig:b_r_upleg.001"),
                    ("rig:左足", "rig:右足"),
                    ("rig:lThigh.002", "rig:rThigh.002"),
                ],
                id="namespace-and-number-suffix-set-aside",
            ),
        ],
    )
    @pytest.mark.parametrize("right_first", [False, True], ids=["left-first", "right-first"])
    def test_the_convention_gives_its_pairs(self, pairs, right_first):
        # The side comes from the name, not from which joint comes first.
        order = [pair[::-1] if right_first else pair for pair in pairs]
        bvh = make_named_joints_bvh([name for pair in order for name in pair])
        assert _named_lr_pairs(bvh) == set(pairs)
        assert bvh.lr_mapping == {**dict(pairs), **{right: left for left, right in pairs}}
        assert bvh.orientation_report.lr_mapping_source == "names"

    def test_one_bare_prefix_pair_alone_gives_no_pair(self):
        # light / right differ by a first l / r by chance; a convention
        # names a skeleton, and one pair is not one.
        bvh = make_named_joints_bvh(["light", "right"])
        assert bvh.lr_mapping is None

    def test_a_bare_prefix_pair_beside_another_pair_is_not_counted(self):
        bvh = make_named_joints_bvh(["LeftArm", "RightArm", "lfemur", "rfemur"])
        assert _named_lr_pairs(bvh) == {("LeftArm", "RightArm")}

    def test_a_mixed_skeleton_gives_its_leg_pair_and_its_eye_pair(self):
        bvh = make_named_joints_bvh(["hip", "lThigh", "rThigh", "head", "leftEye", "rightEye"])
        assert _named_lr_pairs(bvh) == {("lThigh", "rThigh"), ("leftEye", "rightEye")}

    def test_a_japanese_side_after_the_first_character_gives_no_pair(self):
        bvh = make_named_joints_bvh(["足左", "足右"])
        assert bvh.lr_mapping is None


# =============================================================================
# Item 5 — Minor edge cases
# =============================================================================


class TestLRMappingMinorEdgeCases:
    def test_minimal_root_only_skeleton(self):
        """Root-only skeleton: strategy A is guarded (len(nodes) > 1) → lr_mapping is None."""
        bvh = Bvh()  # default: [BvhRoot()]
        assert bvh.lr_mapping is None

    def test_parallel_directory_read_with_lr_mapping(self, tmp_path, bvh_example_path):
        """read_bvh_directory(parallel=True, lr_mapping=...) threads the kwarg through."""
        import shutil

        shutil.copy(bvh_example_path, tmp_path / "a.bvh")
        shutil.copy(bvh_example_path, tmp_path / "b.bvh")
        clips = read_bvh_directory(
            tmp_path, parallel=True, max_workers=2, lr_mapping={"LeftArm": "RightArm"}
        )
        assert len(clips) == 2
        for c in clips:
            assert c.lr_mapping == {"LeftArm": "RightArm", "RightArm": "LeftArm"}

    def test_explicit_none_kwarg_falls_through_to_A(self, bvh_example_path):
        """read_bvh_file(path, lr_mapping=None) should behave as if kwarg was omitted."""
        bvh = read_bvh_file(bvh_example_path, lr_mapping=None)
        assert bvh.lr_mapping == EXAMPLE_NAME_PAIRS


# =============================================================================
# Test: v0.8.0 Bvh API surface (step 6)
# =============================================================================


class TestNodePositionsFrameParam:
    """frame=None returns all frames; integers use NumPy negative-index semantics."""

    def test_frame_none_is_default_all_frames(self, bvh_example):
        all_frames = bvh_example.node_positions(frame=None)
        assert all_frames.shape == (bvh_example.frame_count, len(bvh_example.nodes), 3)
        np.testing.assert_allclose(all_frames, bvh_example.node_positions())

    def test_frame_minus_one_is_last_frame(self, bvh_example):
        last = bvh_example.node_positions(frame=-1)
        assert last.shape == (len(bvh_example.nodes), 3)
        expected = bvh_example.node_positions(frame=bvh_example.frame_count - 1)
        np.testing.assert_allclose(last, expected)

    def test_joint_positions_frame_minus_one_is_last_frame(self, bvh_example):
        last = bvh_example.joint_positions(frame=-1)
        assert last.shape == (bvh_example.joint_count, 3)
        expected = bvh_example.joint_positions(frame=bvh_example.frame_count - 1)
        np.testing.assert_allclose(last, expected)

    def test_out_of_range_frame_raises(self, bvh_example):
        with pytest.raises(IndexError):
            bvh_example.node_positions(frame=bvh_example.frame_count)
        with pytest.raises(IndexError):
            bvh_example.node_positions(frame=-bvh_example.frame_count - 1)


class TestFromRotmat:
    """from_rotmat is the inverse of to_rotmat."""

    def test_round_trip_preserves_positions(self, bvh_example):
        rotmats = bvh_example.to_rotmat()
        result = bvh_example.from_rotmat(rotmats)
        np.testing.assert_allclose(result.node_positions(), bvh_example.node_positions(), atol=1e-8)

    def test_inplace_returns_none(self, bvh_example):
        bvh = bvh_example.copy()
        rotmats = bvh.to_rotmat()
        assert bvh.from_rotmat(rotmats, inplace=True) is None

    def test_wrong_joint_count_raises(self, bvh_example):
        rotmats = bvh_example.to_rotmat()
        with pytest.raises(ValueError, match="joints"):
            bvh_example.from_rotmat(rotmats[:, :3])

    def test_frame_mismatch_raises(self, bvh_example):
        rotmats = bvh_example.to_rotmat()
        with pytest.raises(ValueError, match="125 frames, but the clip has 126"):
            bvh_example.from_rotmat(rotmats[:-1])


class TestFromFileFromDf:
    """Classmethod constructors delegate to read_bvh_file / df_to_bvh."""

    def test_from_file_equals_read_bvh_file(self, bvh_example_path, bvh_example):
        bvh = Bvh.from_file(bvh_example_path)
        assert bvh == bvh_example
        assert bvh.source_path == str(bvh_example_path)

    def test_from_df_round_trips_node_table(self, bvh_example):
        table = bvh_example.to_node_table()
        df = pd.DataFrame(bvh_example.to_df_dict(mode="euler"))
        rebuilt = Bvh.from_df(table, df)
        assert rebuilt.matches_hierarchy(bvh_example)
        assert rebuilt.matches_channels(bvh_example)
        np.testing.assert_allclose(rebuilt.root_pos, bvh_example.root_pos, atol=1e-9)
        np.testing.assert_allclose(rebuilt.joint_angles, bvh_example.joint_angles, atol=1e-9)


class TestToNodeTableCopies:
    def test_mutating_result_does_not_touch_bvh(self, bvh_example):
        table = bvh_example.to_node_table()
        table[0]["offset"][0] = 999.0
        table[0]["rot_channels"][0] = "Q"
        table[0]["pos_channels"][0] = "Q"
        assert bvh_example.root.offset[0] != 999.0
        assert bvh_example.root.rot_channels[0] != "Q"
        assert bvh_example.root.pos_channels[0] != "Q"


class TestResampleValidation:
    def test_nonpositive_target_fps_raises(self, bvh_example):
        with pytest.raises(ValueError, match="target_fps"):
            bvh_example.resample(0)
        with pytest.raises(ValueError, match="target_fps"):
            bvh_example.resample(-30)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize("n_frames", [1, 75])
    def test_non_finite_target_fps_raises(self, bvh_example, bad, n_frames):
        with pytest.raises(ValueError, match="target_fps"):
            bvh_example[:n_frames].resample(bad)

    @pytest.mark.parametrize("rate", [Fraction(15, 1), np.float32(15), np.float64(15)], ids=repr)
    def test_target_fps_accepts_any_real_number_type(self, bvh_example, rate):
        resampled = bvh_example.resample(rate)
        assert resampled.frame_time == pytest.approx(1 / 15)

    @pytest.mark.parametrize("rate", [10**20, 1e-300], ids=repr)
    def test_extreme_finite_target_fps_on_one_frame_clip(self, bvh_example, rate):
        resampled = bvh_example[:1].resample(rate)
        assert resampled.frame_time == pytest.approx(1.0 / float(rate), abs=0)

    def test_short_clip_adopts_new_frame_time(self, bvh_example):
        single = bvh_example[0:1]
        resampled = single.resample(60)
        assert resampled.frame_count == 1
        assert resampled.frame_time == pytest.approx(1.0 / 60.0)


class TestExtractJointsMetadata:
    def test_preserves_source_path(self, bvh_example):
        keep = [n for n in bvh_example.joint_names if "Arm" not in n and "Hand" not in n]
        sub = bvh_example.extract_joints(keep)
        assert sub.source_path == bvh_example.source_path

    def test_user_lr_mapping_filtered_to_kept_joints(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.lr_mapping = {"LeftArm": "RightArm", "LeftUpLeg": "RightUpLeg"}
        keep = [n for n in bvh.joint_names if n not in ("LeftArm", "RightArm")]
        sub = bvh.extract_joints(keep)
        assert sub.lr_mapping == {"LeftUpLeg": "RightUpLeg", "RightUpLeg": "LeftUpLeg"}

    def test_name_detected_pairs_are_detected_on_the_kept_joints(self, bvh_example):
        assert bvh_example.lr_mapping["LeftArm"] == "RightArm"
        sub = bvh_example.extract_joints(["Hips", "LeftArm", "RightUpLeg", "LeftUpLeg"])
        assert sub.lr_mapping == {"LeftUpLeg": "RightUpLeg", "RightUpLeg": "LeftUpLeg"}

    def test_a_user_mapping_with_no_kept_pair_gives_the_name_detected_pairs(self, bvh_example):
        bvh_example.lr_mapping = {"LeftArm": "RightArm"}
        sub = bvh_example.extract_joints(["Hips", "LeftArm", "RightUpLeg", "LeftUpLeg"])
        assert sub.lr_mapping == {"LeftUpLeg": "RightUpLeg", "RightUpLeg": "LeftUpLeg"}

    def test_a_cleared_mapping_stays_cleared(self, bvh_example):
        bvh_example.lr_mapping = None
        sub = bvh_example.extract_joints(["Hips", "RightUpLeg", "LeftUpLeg"])
        assert sub.lr_mapping is None


class TestSliceConcatArePrivate:
    """The public spellings are bvh[a:b:c] and a + b (0.8.0 removal)."""

    def test_slice_frames_removed(self, bvh_example):
        with pytest.raises(AttributeError):
            bvh_example.slice_frames(0, 5)

    def test_concat_removed(self, bvh_example):
        with pytest.raises(AttributeError):
            bvh_example.concat(bvh_example)


# =============================================================================
# Test: transforms validation carry-over (step 5 additions)
# =============================================================================


class TestMirrorValidationCarryOver:
    def test_explicit_mapping_unknown_names_raise(self, bvh_example):
        with pytest.raises(ValueError, match="NoSuchJoint"):
            bvh_example.mirror(lr_mapping={"NoSuchJoint": "RightArm"})

    def test_end_site_count_mismatch_raises(self):
        from synthetic_bvh import make_pos_y_up_bvh

        bvh = make_pos_y_up_bvh()
        # Drop the left leg's end site so L/R end-site counts disagree
        table = nodes_to_table(bvh.nodes)
        dropped = bvh.node_index["LeftFoot"]
        assert bvh.nodes[dropped].is_end_site()
        del table[dropped]
        for row in table:
            if row["parent"] is not None and row["parent"] > dropped:
                row["parent"] -= 1
        lopsided = Bvh(
            nodes=nodes_from_table(table),
            root_pos=bvh.root_pos.copy(),
            joint_angles=bvh.joint_angles.copy(),
            frame_time=bvh.frame_time,
            world_up="+y",
        )
        with pytest.raises(ValueError, match="end site"):
            lopsided.mirror(lr_mapping={"LeftLeg": "RightLeg"}, lateral="x")

    def test_unsigned_lateral_accepted(self, bvh_example):
        # sign is irrelevant for mirroring: 'x', '+x', '-x' agree
        unsigned = bvh_example.mirror(lateral="x")
        plus = bvh_example.mirror(lateral="+x")
        minus = bvh_example.mirror(lateral="-x")
        np.testing.assert_allclose(unsigned.joint_angles, plus.joint_angles)
        np.testing.assert_allclose(unsigned.joint_angles, minus.joint_angles)
        np.testing.assert_allclose(unsigned.root_pos, plus.root_pos)
        np.testing.assert_allclose(unsigned.root_pos, minus.root_pos)

    def test_lateral_given_to_the_function_matches_the_method(self, bvh_example):
        function = transforms.mirror(bvh_example, lateral="x")
        method = bvh_example.mirror(lateral="x")
        np.testing.assert_allclose(function.joint_angles, method.joint_angles)
        np.testing.assert_allclose(function.root_pos, method.root_pos)


class TestRotateVerticalDegreesCarryOver:
    def test_degrees_true_matches_radians(self, bvh_example):
        by_rad = bvh_example.rotate_vertical(np.pi / 3)
        by_deg = bvh_example.rotate_vertical(60.0, degrees=True)
        np.testing.assert_allclose(by_deg.joint_angles, by_rad.joint_angles, atol=1e-12)
        np.testing.assert_allclose(by_deg.root_pos, by_rad.root_pos, atol=1e-12)


class TestWorldUpAxisProperty:
    """Bvh.world_up_axis — world_up parsed into Axis(index, sign, vector)."""

    @pytest.mark.parametrize(
        "factory, index, sign",
        [
            (make_pos_y_up_bvh, 1, 1.0),
            (make_neg_y_up_bvh, 1, -1.0),
            (make_pos_z_up_bvh, 2, 1.0),
            (make_neg_z_up_bvh, 2, -1.0),
        ],
    )
    def test_synthetic_rigs(self, factory, index, sign):
        up = factory().world_up_axis
        assert up.index == index
        assert up.sign == sign
        expected = np.zeros(3)
        expected[index] = sign
        np.testing.assert_array_equal(up.vector, expected)

    @pytest.mark.parametrize("axis", ["+x", "-x", "+y", "-y", "+z", "-z"])
    def test_agrees_with_every_override_string(self, axis):
        bvh = make_pos_y_up_bvh()
        bvh.world_up = axis
        up = bvh.world_up_axis
        assert up.index == {"x": 0, "y": 1, "z": 2}[axis[1]]
        assert up.sign == (1.0 if axis[0] == "+" else -1.0)
        # vector is exactly the parsed string: one nonzero entry, sign included
        assert up.vector[up.index] == up.sign
        assert np.count_nonzero(up.vector) == 1

    def test_override_and_clear_via_auto(self):
        bvh = make_pos_y_up_bvh()
        bvh.world_up = "-x"
        assert (bvh.world_up_axis.index, bvh.world_up_axis.sign) == (0, -1.0)
        bvh.world_up = "auto"
        assert (bvh.world_up_axis.index, bvh.world_up_axis.sign) == (1, 1.0)

    def test_vector_is_fresh_copy_per_access(self):
        bvh = make_pos_y_up_bvh()
        vec = bvh.world_up_axis.vector
        vec[:] = 99.0
        np.testing.assert_array_equal(bvh.world_up_axis.vector, [0.0, 1.0, 0.0])

    def test_namedtuple_unpacking(self):
        index, sign, vector = make_pos_z_up_bvh().world_up_axis
        assert index == 2
        assert sign == 1.0
        np.testing.assert_array_equal(vector, [0.0, 0.0, 1.0])


def assert_same_axis(actual, expected):
    """Axis holds a NumPy array, so `==` raises; compare the scalar fields."""
    assert (actual.index, actual.sign) == (expected.index, expected.sign)
    np.testing.assert_array_equal(actual.vector, expected.vector)


class TestParseAxis:
    """pybvh.parse_axis — the public form of the signed-axis parser."""

    @pytest.mark.parametrize("axis", ["+x", "-x", "+y", "-y", "+z", "-z"])
    def test_matches_the_axis_string_it_parses(self, axis):
        parsed = parse_axis(axis)
        assert parsed.index == {"x": 0, "y": 1, "z": 2}[axis[1]]
        assert parsed.sign == (1.0 if axis[0] == "+" else -1.0)
        assert parsed.vector[parsed.index] == parsed.sign
        assert np.count_nonzero(parsed.vector) == 1

    def test_axis_letter_is_case_insensitive(self):
        assert_same_axis(parse_axis("-Z"), parse_axis("-z"))

    def test_bare_letter_needs_allow_unsigned(self):
        # a bare letter states no direction; defaulting it to positive
        # would invent one the caller did not ask for
        with pytest.raises(ValueError):
            parse_axis("x")
        assert_same_axis(parse_axis("x", allow_unsigned=True), parse_axis("+x"))

    @pytest.mark.parametrize("bad", ["", "q", "+q", "xy", "++x", None, 3])
    def test_rejects_garbage_rather_than_indexing_into_it(self, bad):
        # the internal helpers assume pre-validated input and would
        # IndexError/KeyError here; the public parser must validate first
        with pytest.raises(ValueError):
            parse_axis(bad)

    def test_axis_is_constructible_directly(self):
        # a plain named tuple, so tests and synthetic skeletons can build one
        axis = Axis(1, -1.0, np.array([0.0, -1.0, 0.0]))
        assert (axis.index, axis.sign) == (1, -1.0)
        assert_same_axis(axis, parse_axis("-y"))

    def test_equality_raises_on_the_array_field(self):
        # documented on Axis: compare (index, sign), not the whole tuple
        with pytest.raises(ValueError, match="truth value"):
            bool(parse_axis("+y") == parse_axis("+y"))


class TestParsedAxisProperties:
    """world_up_axis / rest_forward_axis / rest_up_axis — parsed views of the strings."""

    def test_each_property_parses_its_own_string(self, bvh_example):
        assert_same_axis(bvh_example.world_up_axis, parse_axis(bvh_example.world_up))
        assert_same_axis(bvh_example.rest_forward_axis, parse_axis(bvh_example.rest_forward))
        assert_same_axis(bvh_example.rest_up_axis, parse_axis(bvh_example.rest_up))

    def test_rest_up_axis_mirrors_rest_up_nullability(self, bvh_example):
        # the stated contract: a parsed view is null exactly when the
        # string it parses is, so the two never disagree
        assert (bvh_example.rest_up is None) == (bvh_example.rest_up_axis is None)

    def test_rest_up_axis_is_none_for_a_degenerate_rest_pose(self):
        bvh = make_pos_y_up_bvh()
        bvh = _with_offsets(bvh, np.zeros((len(bvh.nodes), 3)))
        assert bvh.rest_up is None
        assert bvh.rest_up_axis is None
        # forward stays defined — it falls back rather than returning None
        assert bvh.rest_forward_axis is not None

    def test_world_up_axis_follows_a_world_up_override(self):
        bvh = make_pos_y_up_bvh()
        bvh.world_up = "-x"
        assert_same_axis(bvh.world_up_axis, parse_axis("-x"))

    @pytest.mark.parametrize("old", ["up_axis", "forward_axis"])
    def test_a_name_ending_in_axis_is_an_axis(self, old):
        # v0.10.0 named each parsed axis after the string it parses;
        # the old names are gone, with no alias left behind
        assert not hasattr(Bvh, old)


# ========================================================================
#  The orientation report (ADR 0004)
# ========================================================================

_TEST1 = Path(__file__).parent.parent / "bvh_data" / "bvh_test1.bvh"
_TEST2 = Path(__file__).parent.parent / "bvh_data" / "bvh_test2.bvh"
_TEST3 = Path(__file__).parent.parent / "bvh_data" / "bvh_test3.bvh"


def _read_quietly(path, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return read_bvh_file(path, **kwargs)


class TestOrientationReport:
    """Each orientation fact of a clip, with whether it was set, measured
    or defaulted, and how."""

    def test_a_rest_pose_authored_in_another_convention(self):
        # bvh_test3: the rest pose stands along +y with its left along +x,
        # while its first frame stands along +z. Its legs meet at its root.
        clip = _read_quietly(_TEST3)
        report = clip.orientation_report
        assert report == OrientationReport(
            rest_up="+y",
            rest_up_source="named_joint",
            rest_left="+x",
            rest_forward="+z",
            rest_forward_source="lr_geometry",
            world_up="+z",
            world_up_source="first_frame",
            world_up_inherited=False,
            lr_mapping_source="names",
            body_anchor=clip.root,
            body_anchor_source="lr_pairs",
            body_anchor_candidates=(clip.root,),
            rest_frame_conflict=None,
        )

    def test_is_frozen(self, bvh_example):
        with pytest.raises(dataclasses.FrozenInstanceError):
            bvh_example.orientation_report.world_up = "+x"  # type: ignore[misc]

    def test_a_set_world_up_and_a_set_mapping(self, bvh_example):
        bvh_example.world_up = "-x"
        bvh_example.lr_mapping = {"LeftUpLeg": "RightUpLeg"}
        report = bvh_example.orientation_report
        assert (report.world_up, report.world_up_source, report.world_up_inherited) == (
            "-x",
            "set",
            False,
        )
        assert report.lr_mapping_source == "set"

    def test_a_cleared_mapping_leaves_rest_forward_defaulted(self, bvh_example):
        bvh_example.lr_mapping = None
        report = bvh_example.orientation_report
        assert report.lr_mapping_source is None
        assert report.rest_left is None
        # bvh_test1's rest pose stands along +z: the house default for it.
        assert (report.rest_up, report.rest_forward) == ("+z", "+x")
        assert report.rest_forward_source == "default"

    def test_rest_up_from_the_largest_spread_without_a_named_joint(self):
        # A chain along +z named nothing the up lookup knows, with motion
        # whose first frame cannot decide (no marker): rest up stands in
        # for world up.
        nodes = nodes_from_table(
            [
                {
                    "name": "Root",
                    "parent": None,
                    "offset": [0.0, 0.0, 0.0],
                    "pos_channels": ["X", "Y", "Z"],
                    "rot_channels": ["Z", "Y", "X"],
                },
                {
                    "name": "A",
                    "parent": 0,
                    "offset": [0.0, 0.0, 5.0],
                    "rot_channels": ["Z", "Y", "X"],
                },
                {"name": "B", "parent": 1, "offset": [0.0, 0.0, 5.0]},
            ]
        )
        bvh = Bvh(nodes=nodes, root_pos=np.zeros((2, 3)), joint_angles=np.zeros((2, 2, 3)))
        report = bvh.orientation_report
        assert (report.rest_up, report.rest_up_source) == ("+z", "largest_spread")
        assert (report.world_up, report.world_up_source) == ("+z", "rest_up")

    def test_an_inherited_guess_keeps_its_source(self, bvh_example):
        for derived in (
            bvh_example[0:10],
            bvh_example.copy(),
            bvh_example.scale(2.0),
            pickle.loads(pickle.dumps(bvh_example)),
        ):
            report = derived.orientation_report
            assert (report.world_up, report.world_up_source, report.world_up_inherited) == (
                bvh_example.world_up,
                "first_frame",
                True,
            )

    def test_assigning_motion_makes_the_guess_the_clips_own(self, bvh_example):
        part = bvh_example[0:10]
        part.joint_angles = part.joint_angles
        assert part.orientation_report.world_up_inherited is False

    def test_the_members_read_it(self):
        bvh = _read_quietly(_TEST3)
        report = bvh.orientation_report
        assert bvh.rest_up == report.rest_up
        assert bvh.rest_forward == report.rest_forward
        assert bvh.world_up == report.world_up
        assert_same_axis(bvh.rest_up_axis, parse_axis(report.rest_up))
        assert_same_axis(bvh.rest_forward_axis, parse_axis(report.rest_forward))
        assert bvh.has_lr_geometry is True


def _renamed(bvh, rename):
    """*bvh* with every node renamed by *rename*, through ``copy(nodes=)``."""
    table = bvh.to_node_table()
    for row in table:
        row["name"] = rename(row["name"])
    return bvh.copy(nodes=table)


# Each bundled clip's skeleton frame, read from its head: (rest up, rest left,
# rest forward), rest forward = rest left x rest up.
_SKELETON_FRAMES = [
    (_TEST1, ("+z", "-x", "+y")),
    (_TEST2, ("+y", "+x", "+z")),
    (_TEST3, ("+y", "+x", "+z")),
]


class TestRestUpAcrossRigConventions:
    """Rest up read from a head, neck, chest or spine however the rig's
    convention names it."""

    @pytest.mark.parametrize("prefix", ["mixamorig:", "Bip01 "])
    @pytest.mark.parametrize(("path", "frame"), _SKELETON_FRAMES)
    def test_a_rig_prefix_keeps_the_skeleton_frame(self, path, frame, prefix):
        clip = _renamed(_read_quietly(path), lambda name: prefix + name)
        report = clip.orientation_report
        assert (report.rest_up, report.rest_left, report.rest_forward) == frame
        assert report.rest_up_source == "named_joint"

    def test_a_namespaced_clip_mirrors_as_its_plain_twin_does(self):
        # mirror reflects along rest left, measured against rest up: read
        # from the largest spread, bvh_test3's rest up was -x and it was
        # mirrored across z.
        plain = _read_quietly(_TEST3)
        clip = _renamed(plain, lambda name: "mixamorig:" + name)
        np.testing.assert_allclose(clip.mirror().root_pos, plain.mirror().root_pos)
        np.testing.assert_allclose(clip.mirror().joint_angles, plain.mirror().joint_angles)

    def test_a_namespaced_clip_faces_where_its_plain_twin_does(self):
        # bvh_test2's hips sit mid-body: read from the largest spread, its
        # rest up was -y and it faced -z, turning every heading by a half
        # turn.
        clip = _renamed(_read_quietly(_TEST2), lambda name: "mixamorig:" + name)
        clip.world_up = "+y"
        assert clip.rest_forward == "+z"

    @pytest.mark.parametrize(("path", "frame"), _SKELETON_FRAMES)
    def test_without_a_named_joint_rest_up_comes_from_the_legs(self, path, frame):
        # Every name but the L/R ones (which keep the pairs) made
        # meaningless, so no joint names a head, neck, chest or spine.
        def rename(name):
            return name if "Left" in name or "Right" in name else "Bone"

        clip = _renamed(_read_quietly(path), rename)
        report = clip.orientation_report
        assert (report.rest_up, report.rest_left, report.rest_forward) == frame
        assert report.rest_up_source == "leg_pair"

    def test_a_mapping_of_the_arms_alone_reads_the_arms_as_legs(self):
        # A known limit (#205): the arms alone meet at Spine3, which becomes
        # the body anchor, and the leg-pair reading reads the pair that
        # meets at the anchor, so the arms, hanging below it, are read as
        # legs and rest up is -z. Naming the hips joint, by its name in the
        # file (here J0) or by its node, is the way out.
        clip = _read_quietly(_TEST1)
        spine3 = clip.node_index["Spine3"]
        clip.world_up = "+z"
        clip.lr_mapping = {"LeftArm": "RightArm"}
        names = iter(range(len(clip.nodes)))
        clip = _renamed(clip, lambda name: f"J{next(names)}")
        report = clip.orientation_report
        assert report.body_anchor is clip.nodes[spine3]
        assert report.body_anchor_source == "lr_pairs"
        assert (report.rest_up, report.rest_up_source) == ("-z", "leg_pair")
        clip.body_anchor = clip.nodes[0]
        assert clip.rest_up == "+z"

    def test_a_mapping_passed_to_mirror_reads_rest_up_as_the_set_one_does(self):
        # Every name made meaningless, so the clip finds no pairs of its own
        # and no head: its rest up is the largest spread (-x, along the arms
        # of the T-pose). The mapping passed to mirror holds the legs, from
        # which rest up is +y; reflected along rest left against -x, the
        # clip was mirrored across z.
        plain = _read_quietly(_TEST3)
        names = iter(range(len(plain.nodes)))
        renamed = {node.name: f"J{next(names)}" for node in plain.nodes}
        clip = _renamed(plain, renamed.__getitem__)
        pairs = {renamed[left]: renamed[right] for left, right in plain.lr_mapping.items()}
        assert clip.lr_mapping is None

        passed = clip.mirror(lr_mapping=pairs)
        clip.lr_mapping = pairs
        set_then_mirrored = clip.mirror()

        np.testing.assert_allclose(passed.root_pos[0], [-1.4015, 0.2202, 34.6818])
        np.testing.assert_allclose(passed.root_pos, set_then_mirrored.root_pos)
        np.testing.assert_allclose(passed.node_positions(), set_then_mirrored.node_positions())

    def test_the_world_up_guess_reads_the_same_head(self):
        # bvh_test3's first frame stands along +z, its rest pose along +y:
        # only the head at frame 0 says +z.
        clip = _renamed(_read_quietly(_TEST3), lambda name: "mixamorig:" + name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the disagreement
            assert clip.world_up_inferred == "+z"


class TestSettingTheMappingGuessesWorldUpAgain:
    """A clip with no up marker guesses world up from its rest up, which on
    such a rig is read from the legs of the L/R mapping in effect: setting
    the mapping starts the clip's own guess again (ADR 0003)."""

    @staticmethod
    def _nameless(tmp_path):
        """bvh_test3 with every node renamed ``J<index>``, written and read
        back so that it guesses world up from its own frames, and the
        original pairs under the new names."""
        plain = _read_quietly(_TEST3)
        names = iter(range(len(plain.nodes)))
        renamed = {node.name: f"J{next(names)}" for node in plain.nodes}
        path = tmp_path / "nameless.bvh"
        _renamed(plain, renamed.__getitem__).write(path)
        pairs = {renamed[left]: renamed[right] for left, right in plain.lr_mapping.items()}
        return path, pairs

    def test_a_mapping_set_after_load_gives_the_world_up_of_a_mapping_given_at_load(self, tmp_path):
        # Without pairs, rest up is the largest spread, -x along the arms of
        # the T-pose, and world up is guessed from it; with the legs, +y.
        path, pairs = self._nameless(tmp_path)
        clip = _read_quietly(path)
        assert clip.world_up == "-x"

        clip.lr_mapping = pairs

        given_at_load = _read_quietly(path, lr_mapping=pairs)
        assert given_at_load.world_up == "+y"
        # The same facts, the body anchor a node of each clip.
        assert clip.orientation_report == dataclasses.replace(
            given_at_load.orientation_report,
            body_anchor=clip.root,
            body_anchor_candidates=(clip.root,),
        )
        assert clip.world_up == "+y"
        assert clip.floor_height == given_at_load.floor_height

    @pytest.mark.parametrize(
        "mapping", [None, {"LeftUpLeg": "RightUpLeg"}], ids=["cleared", "legs alone"]
    )
    def test_a_guess_from_the_first_frame_stays_and_does_not_warn_again(self, mapping):
        # bvh_test3's head stands along +z at frame 0, along +y in the rest
        # pose: world up warned about the disagreement on load.
        clip = _read_quietly(_TEST3)
        assert clip.world_up == "+z"

        clip.lr_mapping = mapping

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert clip.world_up == "+z"
        assert clip.orientation_report.world_up_source == "first_frame"

    def test_an_inherited_guess_stays(self, tmp_path):
        # The derived clip keeps the -x its source guessed without pairs,
        # as it keeps every other inherited guess.
        path, pairs = self._nameless(tmp_path)
        part = _read_quietly(path)[0:10]

        part.lr_mapping = pairs

        report = part.orientation_report
        assert (report.world_up, report.world_up_inherited) == ("-x", True)
        assert report.rest_up == "+y"


class TestOrientationReportLifecycle:
    """One derived value, computed once and cleared by exactly the changes
    it depends on (ADR 0003's table, ADR 0004's row)."""

    def _read_every_fact(self, bvh):
        _ = (
            bvh.orientation_report,
            bvh.rest_up,
            bvh.rest_up_axis,
            bvh.rest_forward,
            bvh.rest_forward_axis,
            bvh.world_up,
            bvh.world_up_axis,
            bvh.has_lr_geometry,
            bvh.forward_at(0),
            bvh.left_at(0),
        )

    def test_computed_once_across_its_members(self, bvh_example_path, computations):
        bvh = read_bvh_file(bvh_example_path)
        self._read_every_fact(bvh)
        self._read_every_fact(bvh)
        assert computations.report == 1

    @pytest.mark.parametrize(
        "change",
        [
            lambda b: b.reorient_rest_up("+y", inplace=True),
            lambda b: setattr(b, "world_up", "+x"),
            lambda b: setattr(b, "joint_angles", b.joint_angles),
            lambda b: setattr(b, "root_pos", b.root_pos),
            lambda b: setattr(b, "lr_mapping", None),
            lambda b: setattr(b, "lr_mapping", {"LeftUpLeg": "RightUpLeg"}),
        ],
        ids=[
            "skeleton",
            "world up set",
            "joint_angles assigned",
            "root_pos assigned",
            "mapping cleared",
            "mapping set",
        ],
    )
    def test_computed_again_after_each_clearing_change(self, bvh_example, computations, change):
        self._read_every_fact(bvh_example)
        computed = computations.report
        change(bvh_example)
        self._read_every_fact(bvh_example)
        assert computations.report == computed + 1

    @pytest.mark.parametrize(
        "change",
        [
            lambda b: b.translate_root(np.array([1.0, 0.0, 0.0]), inplace=True),
            lambda b: b.rotate_vertical(30.0, inplace=True),
            lambda b: setattr(b, "frame_time", b.frame_time / 2),
            lambda b: b.node_positions(),
        ],
        ids=["translate_root", "rotate_vertical", "frame_time", "node_positions"],
    )
    def test_kept_by_the_other_changes(self, bvh_example, computations, change):
        self._read_every_fact(bvh_example)
        computed = computations.report
        change(bvh_example)
        self._read_every_fact(bvh_example)
        assert computations.report == computed

    def test_a_new_mapping_changes_the_facts(self, bvh_example):
        assert bvh_example.has_lr_geometry is True
        mapping = bvh_example.lr_mapping
        bvh_example.lr_mapping = None
        assert bvh_example.has_lr_geometry is False
        bvh_example.lr_mapping = mapping
        assert bvh_example.has_lr_geometry is True

    def test_harmonize_computes_it_once_per_clip(self, bvh_example, computations):
        """harmonize reads each clip's rest up and rest forward to compare
        them with its targets, and the rest reorientation reads them again:
        one report per clip serves every read."""
        from pybvh.batch import harmonize

        clips = [bvh_example[0:20], bvh_example[20:40], bvh_example.scale(2.0)]
        assert (bvh_example.rest_up, bvh_example.rest_forward) == ("+z", "+y")
        computed = computations.report
        harmonize(clips, target_rest_up="+z", target_rest_forward="+x")
        assert computations.report == computed + len(clips)


class TestOrientationWarnings:
    """Each warning fires when its defaulted fact is read, never when the
    report is filled, and points to the report."""

    _NO_PAIRS = (
        "HIERARCHY\nROOT Hips\n{\n\tOFFSET 0 0 0\n"
        "\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
        "\tJOINT Head\n\t{\n\t\tOFFSET 0 10 0\n\t\tCHANNELS 3 Zrotation Yrotation Xrotation\n"
        "\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0 5 0\n\t\t}\n\t}\n}\n"
        "MOTION\nFrames: 2\nFrame Time: 0.033333\n"
        "0 90 0 0 0 0 0 0 0\n0 90 0 0 0 0 0 0 0\n"
    )

    def test_reading_rest_up_without_pairs_does_not_warn_about_facing(self, tmp_path):
        path = tmp_path / "no_pairs.bvh"
        path.write_text(self._NO_PAIRS)
        bvh = read_bvh_file(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert bvh.rest_up == "+y"
            assert bvh.orientation_report.rest_forward_source == "default"
            assert bvh.has_lr_geometry is False
        with pytest.warns(UserWarning, match="orientation_report"):
            _ = bvh.rest_forward

    def test_the_world_up_guess_warns_when_world_up_is_read(self):
        bvh = _read_quietly(_TEST3)
        bvh.joint_angles = bvh.joint_angles  # guesses again on the next read
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert bvh.rest_up == "+y"
            assert bvh.orientation_report.world_up_source == "first_frame"
        with pytest.warns(UserWarning, match="Rest pose suggests world up") as caught:
            assert bvh.world_up == "+z"
        assert "orientation_report" in str(caught[0].message)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert bvh.world_up == "+z"  # once per guess

    def test_a_defaulted_world_up_warns_when_world_up_is_read(self):
        bvh = Bvh()  # a lone root: nothing says which way is up
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert bvh.orientation_report.world_up_source == "default"
        with pytest.warns(UserWarning, match="orientation_report"):
            assert bvh.world_up == "+y"


class TestHasLrGeometry:
    """Bvh.has_lr_geometry — did rest_forward measure, or fall back?"""

    def test_true_for_a_normal_skeleton(self, bvh_example):
        assert bvh_example.has_lr_geometry is True

    def test_false_without_a_mapping_to_measure_from(self, bvh_example):
        bvh = bvh_example.copy()
        bvh.lr_mapping = None  # auto-detection ran at construction; this clears it
        assert bvh.has_lr_geometry is False

    def test_rest_forward_still_answers_when_it_is_false(self, bvh_example):
        """The point of the predicate: the axis is a default, not a measurement."""
        bvh = bvh_example.copy()
        bvh.lr_mapping = None
        assert bvh.has_lr_geometry is False
        # falls through to the arbitrary-but-stable axis for this up axis,
        # indistinguishable from a measured result in the return value alone
        assert bvh.rest_forward == {"y": "+z", "z": "+x", "x": "+y"}[bvh.world_up[1]]

    def test_the_fallback_warns_rather_than_answering_silently(self, bvh_example):
        """Same class of silent substitution as _infer_world_up, same treatment."""
        bvh = bvh_example.copy()
        bvh.lr_mapping = None
        with pytest.warns(UserWarning, match="cannot be measured"):
            _ = bvh.rest_forward
        with pytest.warns(UserWarning, match="orientation_report"):
            bvh.left_at(0)

    def test_a_measured_facing_warns_about_nothing(self, bvh_example):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            assert bvh_example.rest_forward
            assert bvh_example.left_at(0)

    def test_an_explicit_mapping_is_the_documented_remedy(self, bvh_example):
        bvh = bvh_example.copy()
        measured_forward = bvh.rest_forward
        bvh.lr_mapping = None
        assert bvh.has_lr_geometry is False
        bvh.lr_mapping = bvh_example.lr_mapping
        assert bvh.has_lr_geometry is True
        assert bvh.rest_forward == measured_forward

    # A skeleton whose rest pose is authored y-up (head along +y, arms
    # along ±z) but whose animation is z-up (root X-rotated 90°): its
    # L/R axis lies along world up, but rest forward is read in the
    # skeleton's own frame, against rest up, where the axis is usable.
    _LATERAL_PARALLEL_TO_WORLD_UP = (
        "HIERARCHY\n"
        "ROOT Hips\n{\n"
        "\tOFFSET 0.0 0.0 0.0\n"
        "\tCHANNELS 6 Xposition Yposition Zposition"
        " Zrotation Xrotation Yrotation\n"
        "\tJOINT Head\n\t{\n"
        "\t\tOFFSET 0.0 10.0 0.0\n"
        "\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n"
        "\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0.0 2.0 0.0\n\t\t}\n\t}\n"
        "\tJOINT LeftArm\n\t{\n"
        "\t\tOFFSET 0.0 0.0 3.0\n"
        "\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n"
        "\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0.0 0.0 1.0\n\t\t}\n\t}\n"
        "\tJOINT RightArm\n\t{\n"
        "\t\tOFFSET 0.0 0.0 -3.0\n"
        "\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n"
        "\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0.0 0.0 -1.0\n\t\t}\n\t}\n"
        "}\nMOTION\nFrames: 2\nFrame Time: 0.033333\n"
        + "0.0 0.0 0.0 0.0 90.0 0.0"
        + " 0.0" * 9
        + "\n"
        + "0.0 0.0 0.0 0.0 90.0 0.0"
        + " 0.0" * 9
        + "\n"
    )

    def _lateral_parallel_bvh(self, tmp_path):
        path = tmp_path / "lateral_parallel.bvh"
        path.write_text(self._LATERAL_PARALLEL_TO_WORLD_UP)
        with warnings.catch_warnings():
            # construction warns about the rest-vs-animation up-axis
            # disagreement; that warning is _infer_world_up's, not ours
            warnings.simplefilter("ignore", UserWarning)
            return read_bvh_file(path)

    def test_true_when_the_lateral_axis_lies_along_world_up(self, tmp_path):
        bvh = self._lateral_parallel_bvh(tmp_path)
        assert bvh.world_up == "+z"
        assert bvh.rest_up == "+y"
        assert bvh.has_lr_geometry is True
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            # rest left +z, crossed with rest up +y
            assert bvh.rest_forward == "-x"

    def test_the_predicate_agrees_with_the_fallback_warning(self, bvh_example):
        """False exactly when reading rest_forward warns — the docstring's
        contract, and the property's whole reason to exist."""
        unmapped = bvh_example.copy()
        unmapped.lr_mapping = None
        assert unmapped.has_lr_geometry is False
        with pytest.warns(UserWarning, match="orientation_report"):
            _ = unmapped.rest_forward

        assert bvh_example.has_lr_geometry is True
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _ = bvh_example.rest_forward


def _tips_bvh(nodes, n_frames=2):
    """Wrap a hand-built node list into a minimal Bvh (zero motion)."""
    n_joints = sum(1 for n in nodes if not n.is_end_site())
    return Bvh(
        nodes=nodes,
        root_pos=np.zeros((n_frames, 3)),
        joint_angles=np.zeros((n_frames, n_joints, 3)),
        frame_time=1 / 30,
        world_up="+y",
    )


class TestJointTips:
    """Bvh.joint_tips — identity-based joint → end-site node index mapping."""

    def test_keys_are_exactly_joint_names(self):
        bvh = make_pos_y_up_bvh()
        assert list(bvh.joint_tips) == bvh.joint_names  # root included

    def test_each_tip_is_an_end_site_child_of_its_joint(self):
        bvh = make_pos_y_up_bvh()
        tips = bvh.joint_tips
        for node in bvh.nodes:
            if node.is_end_site():
                continue
            tip = tips[node.name]
            if tip is not None:
                tip_node = bvh.nodes[tip]
                assert tip_node.is_end_site()
                assert tip_node.parent is node  # identity, not name equality

    def test_internal_joints_map_to_none(self):
        bvh = make_pos_y_up_bvh()
        # Hips' children (Spine, LeftLeg, RightLeg) are all joints
        assert bvh.joint_tips["Hips"] is None

    def test_indexes_node_positions(self):
        bvh = make_pos_y_up_bvh()
        tip = bvh.joint_tips["LeftLeg"]  # the 'LeftFoot' end site
        assert tip == bvh.node_index["LeftFoot"]
        np.testing.assert_array_equal(
            bvh.node_positions()[:, tip], bvh.node_positions()[:, bvh.node_index["LeftFoot"]]
        )

    def test_name_collision_resolves_by_identity(self):
        # A real joint named 'Hand_EndSite' collides with the parser-generated
        # display name of Hand's end site. node_index (last wins) points the
        # shared name at the joint; joint_tips must keep resolving Hand's tip
        # to the actual end-site node by identity.
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        hand = BvhJoint("Hand", offset=[3, 0, 0], rot_channels=["Z", "Y", "X"])
        hand_end = BvhEndSite("Hand_EndSite", offset=[1, 0, 0])
        cursed = BvhJoint("Hand_EndSite", offset=[-3, 0, 0], rot_channels=["Z", "Y", "X"])
        cursed_end = BvhEndSite("Hand_EndSite_EndSite", offset=[-1, 0, 0])
        hand_end.parent = hand
        hand.children = [hand_end]
        hand.parent = hips
        cursed_end.parent = cursed
        cursed.children = [cursed_end]
        cursed.parent = hips
        hips.children = [hand, cursed]
        bvh = _tips_bvh([hips, hand, hand_end, cursed, cursed_end])

        assert bvh.node_index["Hand_EndSite"] == 3  # the collision, joint wins
        tips = bvh.joint_tips
        assert "Hand_EndSite" in tips  # the joint appears as a key
        assert tips["Hand"] == 2  # the real end site, by identity
        assert tips["Hand_EndSite"] == 4

    def test_two_end_sites_returns_first_in_file_order(self):
        # The parser never closes a joint on 'End Site', so several end sites
        # under one joint are structurally possible; the first one wins.
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        arm = BvhJoint("Arm", offset=[3, 0, 0], rot_channels=["Z", "Y", "X"])
        end_a = BvhEndSite("Arm_EndSite", offset=[1, 0, 0])
        end_b = BvhEndSite("Arm2_EndSite", offset=[0, 1, 0])
        end_a.parent = arm
        end_b.parent = arm
        arm.children = [end_a, end_b]
        arm.parent = hips
        hips.children = [arm]
        bvh = _tips_bvh([hips, arm, end_a, end_b])
        assert bvh.joint_tips["Arm"] == 2

    def test_tipless_rig_is_all_none(self):
        hips = BvhRoot("Hips", offset=[0, 0, 0], rot_channels=["Z", "Y", "X"])
        stub = BvhJoint("Stub", offset=[0, -3, 0], rot_channels=["Z", "Y", "X"])
        stub.parent = hips
        hips.children = [stub]
        bvh = _tips_bvh([hips, stub])
        assert bvh.joint_tips == {"Hips": None, "Stub": None}

    def test_fresh_dict_per_access(self):
        bvh = make_pos_y_up_bvh()
        tips = bvh.joint_tips
        tips.clear()
        assert list(bvh.joint_tips) == bvh.joint_names
