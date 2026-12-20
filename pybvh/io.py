"""BVH file I/O — reading and writing ``.bvh`` motion capture files.

Public functions:

- :func:`read_bvh_file` — parse a ``.bvh`` file into a :class:`~pybvh.bvh.Bvh`
- :func:`write_bvh_file` — write a :class:`~pybvh.bvh.Bvh` to a ``.bvh`` file
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TextIO

import numpy as np
import numpy.typing as npt

from .bvh import Bvh, _euler_blocks, _static_root_pos
from .bvhnode import BvhNode, _is_joint, _pos_channels
from .node_tree import nodes_from_table
from .tools import _require_rate, _validate_bvh_path, _validate_frame_time

if TYPE_CHECKING:
    from .bvhnode import BvhJoint

# ----------------------------------------------------------------
#  Reading
# ----------------------------------------------------------------


def read_bvh_file(
    filepath: str | Path,
    world_up: str = "auto",
    warn_on_world_up_disagreement: bool = True,
    lr_mapping: dict[str, str] | None = None,
    body_anchor: str | None = None,
    rest_up: str | None = "auto",
    rest_forward: str | None = "auto",
) -> Bvh:
    """Parse a BVH motion capture file and return a Bvh object.

    Parameters
    ----------
    filepath : str or Path
        Path to the BVH file.
    world_up : str, optional
        World vertical axis.  ``"auto"`` (default) auto-detects from
        animation data.  Pass a signed axis string like ``"+y"`` to skip
        auto-detection and suppress the disagreement warning.
    warn_on_world_up_disagreement : bool, optional
        If True (default) and ``world_up="auto"``, emit a
        ``UserWarning`` when the rest-pose and first-frame inferences
        disagree. The returned clip keeps the setting for its lifetime.
        Load does not spend it. ``world_up`` is inferred again when you
        assign the motion (``root_pos``, ``joint_angles`` or frames).
        Each of those inferences follows the setting, and so does
        :attr:`Bvh.world_up_inferred`. Clips that a :class:`Bvh`
        operation derives from this one (slices, ``copy()``, transformed
        copies, ``extract_joints``, ``resample``) inherit the setting,
        along with the world up itself. A concatenation ``a + b``
        follows ``a``, as it does for ``frame_time``. A clip rebuilt
        from its data (:func:`~pybvh.df_to_bvh`, :meth:`Bvh.from_df`) is
        a new clip, like one read from a file. It starts from the
        default. The alternative is a one-shot suppression of the
        load-time inference only. It would warn again on the first
        motion assignment of a clip that you asked to keep quiet.
    lr_mapping : dict or None, optional
        Explicit left/right joint pair mapping
        (``{"arm.L": "arm.R", ...}``). If you give one, the name-based
        auto-detection is skipped for this file. Use it for skeletons
        whose naming conventions the heuristic cannot parse.
    body_anchor : str or None, optional
        The name of the joint the body's measures start from, set on the
        clip as :attr:`Bvh.body_anchor` is set, before the world up is
        guessed. ``None`` (default) leaves the anchor to the rule that
        :attr:`Bvh.body_anchor` describes. Give it when you know better
        than the rule, such as on a rig whose chest and hips meet the
        L/R pairs at the same depth. The clip and every clip derived from
        it keep it (see :attr:`Bvh.body_anchor`).
    rest_up : str or None, optional
        The skeleton's own up, a signed axis string such as ``"+z"``,
        stated on the clip as :attr:`Bvh.rest_up` is set, before the
        world up is guessed: ``orientation_report.rest_up_source`` is
        then ``"set"``, and a world up guessed from rest up is guessed
        from it. ``"auto"`` (default) or ``None`` reads it from the rest
        pose. Give it when pybvh's reading is wrong, as the axis of
        largest spread can be on a skeleton with no head, neck, chest or
        spine joint and no legs (a hand alone, a prop).
    rest_forward : str or None, optional
        The direction the rest pose faces, a signed axis string such as
        ``"+z"``, stated on the clip as :attr:`Bvh.rest_forward` is set:
        ``orientation_report.rest_forward_source`` is then ``"set"``.
        ``"auto"`` (default) or ``None`` reads it from the rest pose. Give
        it for a skeleton with no left and right joints (a hand alone, a
        prop), whose rest forward pybvh cannot measure; on a body whose
        joint names pybvh does not recognise, name a pair in
        ``lr_mapping`` instead.

    Returns
    -------
    bvh : Bvh
        A Bvh object containing the skeleton hierarchy, root positions,
        joint angles, and frame time.

    Raises
    ------
    ValueError
        If the file is malformed, for example if its ``Frame Time`` is
        missing, zero, negative, NaN or infinite, or if a joint declares
        other channels than 3 rotation channels, or 3 position + 3
        rotation channels (the error names the joint). The root declares
        3 position + 3 rotation channels, or none (``CHANNELS 0``). Also
        if the file holds several hierarchies (``ROOT`` blocks): a
        ``Bvh`` is one hierarchy, and the error gives their count. Also
        if ``body_anchor`` names no joint, an end site, or more than one
        joint (the error of :meth:`Bvh.index`), or if ``rest_up`` or
        ``rest_forward`` is not a signed axis string, or if both are given
        along one axis.

    Notes
    -----
    BVH files store joint angles in degrees. pybvh holds them in
    radians, on :attr:`Bvh.joint_angles`. This function converts them on
    read. :func:`write_bvh_file` converts them back on write.

    A root that declares ``CHANNELS 0`` (Blender's exporter writes one,
    ``ROOT __0``, above an armature with several root bones) is a static
    root (:meth:`~pybvh.bvhnode.BvhRoot.is_static`). It stays at its
    ``OFFSET`` with no rotation: :attr:`Bvh.root_pos` holds its offset in
    every frame, and its row of :attr:`Bvh.joint_angles` is zero.
    :func:`write_bvh_file` writes it back as ``CHANNELS 0``.

    The name of a ``ROOT`` or ``JOINT`` is the rest of its line, with
    the whitespace at both ends removed. Inner whitespace is kept as
    written: ``JOINT Bip01 L Thigh`` (a 3ds Max Biped name) reads as
    ``"Bip01 L Thigh"``, and :func:`write_bvh_file` writes it back the
    same. A ``{`` as the line's last word opens the block and is not
    part of the name: ``ROOT Hips {`` reads as ``"Hips"``. The BVH
    format has no quoting, and other readers differ on such a name:
    bvh-python keeps the first word only, and Blender's importer joins
    the words with underscores (``Bip01_L_Thigh``). So a file with
    these names can read differently elsewhere. pybvh does not warn
    about it.

    The reader normalizes three things, rather than preserving them
    verbatim. So a round-trip is lossless in *motion*, but not
    byte-for-byte:

    - **Frame time is recovered** when the file's value is the frame
      time of a round rate, truncated or rounded by its exporter.
      Exporters often print ``Frame Time`` at 6 decimals: ``0.033333``
      for 30 fps, which is 30.0003 fps. A resample and back then drifts.
      The reader looks for the rate with the fewest decimals, from 0 to
      3, whose frame time gives exactly the file's text when it is
      rounded or truncated to the decimals that the file prints. When
      exactly one rate with that many decimals fits, ``bvh.frame_time``
      is ``1 / rate``. When several fit, or none with up to 3 decimals,
      it is the value as read. ``0.033333`` and ``0.033`` read as
      ``1 / 30``. ``0.004166`` reads as ``1 / 240``, and ``0.033367`` as
      ``1 / 29.97``. ``0.017`` (every whole rate from 56 to 60 fps fits)
      and ``0.008341`` (119.88 and 119.89 fps) are kept as read. A 29.97
      fps file becomes ``1 / 29.97``, which is 1.000001e-6 relative from
      NTSC's exact ``1001 / 30000``. When you need that value, set
      ``bvh.frame_time = 1001 / 30000`` after reading. The rule recovers
      lost digits, not round numbers. So a text of 17 significant digits
      or more, which names one float exactly, is kept as read:
      ``0.033366700033366700`` reads as itself, one float from
      ``1 / 29.97``. The text alone cannot tell a short frame time from
      a truncated one. So :func:`write_bvh_file` writes all 17
      significant digits (its Notes say why). A clip whose
      ``frame_time`` is ``0.033`` is written ``0.033000000000000002``,
      and it reads back as ``0.033``. None of the other BVH readers
      surveyed recovers a rate. Those that use the value take the text
      as printed. One (fairmotion) rounds the rate to a whole number.
      Where the rule recovers a rate, the printed value differs from
      pybvh's by less than one unit of its last decimal (``0.033333``
      against ``1 / 30``). Where the rule keeps the text, the two agree.
      The rounded rate differs from pybvh's wherever pybvh's is not
      whole (``0.033367`` gives 30 fps, ``0.017`` 59 fps). In a file at
      6 decimals, it also differs on some whole rates above 720 fps
      (``0.001386`` gives 722 fps, where pybvh reads 721).
    - **Channels are reordered** to position-first, with the position
      channels in X, Y, Z order, the order of a :attr:`Bvh.root_pos`
      row, on the root and on every translating joint (a joint whose
      ``CHANNELS`` line declares 3 position + 3 rotation channels; its
      values are :attr:`Bvh.joint_translations`). A file that declares
      rotations before positions, or ``Zposition Yposition Xposition``,
      parses correctly, and the node's ``pos_channels`` is ``('X', 'Y',
      'Z')``: the declared order is not kept. Position channels
      interleaved with rotation channels are read as translate first,
      then rotate. :func:`write_bvh_file` writes the canonical order, so
      a write changes such a declaration once, and the output is the
      same from then on. The rotation channels keep their declared
      order, which is the node's Euler order.
    - **Offsets and motion values are written at 6 decimal places**, so
      re-reading a written file quantizes at ~1e-6 in the file's own
      units. The frame time is written at 17 significant digits, which
      reads back as the same float.

    Values that pybvh infers or that you set (``world_up``,
    ``lr_mapping``, ``body_anchor``, ``rest_up``, ``rest_forward``) have nowhere to
    live in the BVH format. They are lost on write. Re-apply them after
    reading.
    """
    return _bvh_from_parsed(
        _extract_bvh_file_info(filepath),
        filepath,
        world_up=world_up,
        warn_on_world_up_disagreement=warn_on_world_up_disagreement,
        lr_mapping=lr_mapping,
        body_anchor=body_anchor,
        rest_up=rest_up,
        rest_forward=rest_forward,
    )


class _ParsedBvh(NamedTuple):
    """What :func:`_extract_bvh_file_info` reads from a BVH file."""

    nodes: list[BvhNode]
    # Each joint's channel block in node order, as pybvh stores it
    # (_frame_columns); angles in degrees.
    frames: npt.NDArray[np.float64]
    frame_time: float


class _FrameColumns(NamedTuple):
    """Where each motion value sits in a frame line, as pybvh writes it.

    Each joint's channel block, in node order: its position channels
    (``X Y Z``) if it has any, then its rotation channels in its Euler
    order. The reader puts a file's columns in this order, so both
    directions read the same layout. A static root (``CHANNELS 0``) has
    no block: its ``root_pos`` is its offset and its row of
    ``joint_angles`` is zero, in every frame.
    """

    root_pos: npt.NDArray[np.intp]  # (3,), or (0,) on a static root
    joint_translations: npt.NDArray[np.intp]  # (P, 3), in node order
    joint_angles: npt.NDArray[np.intp]  # (R, 3): the rotating joints, in node order
    rotating_joints: npt.NDArray[np.intp]  # (R,): their rows of joint_angles
    width: int  # the values per frame


def _frame_columns(nodes: Sequence[BvhNode]) -> _FrameColumns:
    """The column of each motion value in a frame line of ``nodes``' file.

    A frame line holds the blocks of ``to_df_dict``'s euler layout
    (:func:`~pybvh.bvh._euler_blocks`), three columns each, in order.
    """
    root_pos: list[int] = []
    translations: list[list[int]] = []
    angles: list[list[int]] = []
    rotating: list[int] = []
    blocks = _euler_blocks(nodes)
    for index, block in enumerate(blocks):
        columns = list(range(3 * index, 3 * index + 3))
        if block.array == "root_pos":
            root_pos = columns
        elif block.array == "joint_translations":
            translations.append(columns)
        else:
            rotating.append(block.row)
            angles.append(columns)
    return _FrameColumns(
        np.array(root_pos, dtype=np.intp),
        np.array(translations, dtype=np.intp).reshape(-1, 3),
        np.array(angles, dtype=np.intp).reshape(-1, 3),
        np.array(rotating, dtype=np.intp),
        3 * len(blocks),
    )


def _bvh_from_parsed(
    parsed: _ParsedBvh,
    filepath: str | Path,
    world_up: str = "auto",
    warn_on_world_up_disagreement: bool = True,
    lr_mapping: dict[str, str] | None = None,
    body_anchor: str | None = None,
    rest_up: str | None = "auto",
    rest_forward: str | None = "auto",
) -> Bvh:
    """The :class:`Bvh` of a parsed file: :func:`read_bvh_file`'s second
    step, after :func:`_extract_bvh_file_info`.

    Kept apart because this step can warn (the world up axis is inferred
    here) and the parse cannot: :func:`~pybvh.batch.read_bvh_directory`
    parses on worker threads and runs this step on the caller's, the
    only thread whose stack holds the caller's line for the warning.
    """
    node_list, frame_array, frame_time = parsed
    columns = _frame_columns(node_list)
    frame_array = frame_array.astype(np.float64)
    frame_count = len(frame_array)
    if columns.root_pos.size:
        root_pos = frame_array[:, columns.root_pos]
    else:
        root_pos = _static_root_pos(node_list[0].offset, frame_count)
    joint_translations = frame_array[:, columns.joint_translations]
    # A static root's row stays zero. BVH stores angles in degrees; pybvh
    # holds them in radians.
    joint_count = sum(1 for node in node_list if _is_joint(node))
    joint_angles = np.zeros((frame_count, joint_count, 3))
    joint_angles[:, columns.rotating_joints] = np.deg2rad(frame_array[:, columns.joint_angles])
    return Bvh(
        nodes=node_list,
        root_pos=root_pos,
        joint_angles=joint_angles,
        joint_translations=joint_translations,
        frame_time=frame_time,
        world_up=world_up,
        lr_mapping=lr_mapping,
        body_anchor=body_anchor,
        rest_up=rest_up,
        rest_forward=rest_forward,
        source_path=str(filepath),
        warn_on_world_up_disagreement=warn_on_world_up_disagreement,
    )


#: The most decimals a recovered rate has: enough for 23.976 and 119.88 fps.
_RECOVERED_RATE_MAX_DECIMALS = 3

#: The significant digits that name one float64 exactly, whatever its value.
_FLOAT64_EXACT_DIGITS = 17


def _frame_time_from_text(text: str) -> float:
    """The frame time a ``Frame Time`` text means: the recovered rate's, or the text's value.

    A writer that rounded *text* to its last printed decimal started
    from a frame time in ``[x - u/2, x + u/2)``, and one that truncated
    from ``[x, x + u)``, where ``x`` is the printed value and ``u`` one
    unit of its last decimal. When :func:`_rate_with_fewest_decimals`
    finds one rate whose frame time lies in their union, the result is
    ``1 / rate``; otherwise it is ``x``. A text of
    :data:`_FLOAT64_EXACT_DIGITS` significant digits or more lost none of
    its float's digits, so it is ``x`` too. :func:`read_bvh_file` states
    the rule for the user.
    """
    printed = Fraction(text)
    # The caller has refused a text whose float is negative or not finite,
    # so the value is 0 or positive, or negative but too small for a float
    # (-1e-400 reads as -0.0). Either is the unset frame time, which the
    # caller refuses after this call, and has no rate.
    if printed <= 0 or _significant_digits(text) >= _FLOAT64_EXACT_DIGITS:
        return float(printed)
    unit = _unit_of_last_decimal(text)
    rate = _rate_with_fewest_decimals(printed - unit / 2, printed + unit)
    if rate is None:
        return float(printed)
    # 1 / float(rate), not float(1 / rate): the frame time ``bvh.fps = 29.97``
    # sets, so a recovered clip and one given its rate in code are equal.
    return 1 / float(rate)


def _significant_digits(text: str) -> int:
    """The significant digits *text* prints, trailing zeros included: ``0.0830`` gives 3."""
    mantissa, _, _ = text.lower().partition("e")
    return len(mantissa.lstrip("+-").replace(".", "").lstrip("0"))


def _unit_of_last_decimal(text: str) -> Fraction:
    """One unit of the last decimal *text* prints: ``0.0083`` gives 1/10000, ``8.3e-3`` too."""
    mantissa, _, exponent = text.lower().partition("e")
    _, _, decimals = mantissa.partition(".")
    return Fraction(10) ** (int(exponent or 0) - len(decimals))


def _rate_with_fewest_decimals(low: Fraction, high: Fraction) -> Fraction | None:
    """The rate with the fewest decimals whose frame time lies in ``[low, high)``.

    Rates with 0 decimals are tried first, then 1, up to
    :data:`_RECOVERED_RATE_MAX_DECIMALS`. The search stops at the first
    count of decimals at which a rate fits: the rate when it is the only
    one, ``None`` when several fit. ``None`` too when none fits. *low*
    must be positive.
    """
    for decimals in range(_RECOVERED_RATE_MAX_DECIMALS + 1):
        step = Fraction(1, 10**decimals)
        # The rate k * step fits when low <= 1 / (k * step) < high, that is
        # when 1 / (high * step) < k <= 1 / (low * step): a count of whole
        # numbers, so no candidate is enumerated.
        largest_k = math.floor(1 / (low * step))
        fitting = largest_k - math.floor(1 / (high * step))
        if fitting == 1:
            return largest_k * step
        if fitting > 1:
            return None
    return None


def _count_roots_left(lines: Iterable[str]) -> int:
    """The ``ROOT`` lines left in *lines*, up to ``MOTION`` or their end.

    Reads *lines* on, so the caller stops reading the file after it.
    """
    roots = 0
    for raw_line in lines:
        words = raw_line.split()
        if not words:
            continue
        if words[0] == "MOTION":
            break
        roots += words[0] == "ROOT"
    return roots


def _extract_bvh_file_info(filepath: str | Path) -> _ParsedBvh:
    """Extract node hierarchy, frame data, and frame time from a BVH file.

    The hierarchy is read token by token into node-table rows (see :func:`~pybvh.nodes_to_table`), one per ROOT, JOINT or End Site in file order, and the tree is built once by :func:`~pybvh.nodes_from_table`, which wires ``parent`` and ``children`` and checks the tree. Syntax errors (a second ROOT, a JOINT or End Site outside the ROOT block, an unmatched ``}``, an unreadable block) are raised here, with the line and the file.

    The returned frame array is normalized to pybvh's internal column layout (:func:`_frame_columns`): each joint's channel block in node order, its position columns first, in X, Y, Z order, then its rotation columns. A block that declares rotation channels before position channels, interleaves them, or lists its position channels in another order, is reordered on read (see :func:`_stored_channel_order`); :func:`write_bvh_file` always writes ``Xposition Yposition Zposition`` first.
    """
    table: list[dict[str, Any]] = []
    # Brace stack of the open ROOT/JOINT blocks, as row indices: a row is
    # pushed when its block opens and popped on the matching '}', so the
    # parent of a new node is always the innermost open block (stack top).
    open_rows: list[int] = []
    # line number if we need to report a problem in the file
    line_number: int = 0
    frame_count: int = 0
    frame_time: float = 0.0
    # The file's column of each stored column: each joint's channel block,
    # in the order pybvh stores it (see _stored_channel_order).
    file_columns: list[int] = []

    filepath = _validate_bvh_path(filepath)

    with open(filepath) as f:
        # ---------- first, read the hierarchy (first part of the file)
        for raw_line in f:
            line_number += 1
            line = raw_line.split()
            if not line:
                continue
            token = line[0]

            if token in ("ROOT", "JOINT"):
                # The name is the rest of the line (read_bvh_file's Notes).
                # A '{' as the line's last word opens the block, as it did
                # when the name was the first word: _read_node_block then
                # finds no '{' line, which it allows.
                name = raw_line.strip()[len(token) :].strip()
                if line[-1] == "{":
                    name = name[:-1].rstrip()
                if not name:
                    raise ValueError(
                        f"{token} without a name at line {line_number} in file {filepath}"
                    )
                if token == "ROOT" and table:
                    hierarchies = 2 + _count_roots_left(f)
                    raise ValueError(
                        f"Second ROOT '{name}' at line {line_number} in file "
                        f"{filepath}: the file holds {hierarchies} hierarchies "
                        f"(ROOT blocks), and a Bvh holds one"
                    )
                if token == "JOINT" and not open_rows:
                    raise ValueError(
                        f"JOINT '{name}' outside any ROOT block at line "
                        f"{line_number} in file {filepath}"
                    )
                node_type = "root" if token == "ROOT" else "joint"
                try:
                    offset, channels, line_number = _read_node_block(node_type, f, line_number)
                    cols = _stored_channel_order(channels)
                except Exception as e:
                    raise ValueError(
                        f"Could not read the offset or channels of the {node_type} "
                        f"{name}, at line {line_number} in file {filepath}: {e}"
                    ) from e

                row: dict[str, Any] = {
                    "name": name,
                    "parent": open_rows[-1] if token == "JOINT" else None,
                    "offset": offset,
                }
                stored = [channels[i] for i in cols]
                pos_channels = [ax for kind, ax in stored if kind == "pos"]
                # A joint without position channels has no key: it only rotates.
                if token == "ROOT" or pos_channels:
                    row["pos_channels"] = pos_channels
                row["rot_channels"] = [ax for kind, ax in stored if kind == "rot"]
                block_start = len(file_columns)
                file_columns.extend(block_start + i for i in cols)
                open_rows.append(len(table))
                table.append(row)

            elif token == "End":
                if not open_rows:
                    raise ValueError(
                        f"End Site outside any ROOT block at line {line_number} in file {filepath}"
                    )
                try:
                    offset, line_number = _read_end_site_block(line[2:], f, line_number)
                except Exception as e:
                    raise ValueError(
                        f"Could not read the offset of the End Site "
                        f"at line {line_number} in file {filepath}: {e}"
                    ) from e
                # No name: the builder gives an end site its display name,
                # the parent's name + '_EndSite', numbered from the second
                # end site of one joint. A name after 'End Site' in the file
                # is ignored, as the writer prints none. End-site blocks are fully
                # consumed by _read_end_site_block (including their closing
                # '}'), so they never go on the stack.
                table.append({"parent": open_rows[-1], "offset": offset})

            elif token == "}":
                if not open_rows:
                    raise ValueError(f"Unmatched '}}' at line {line_number} in file {filepath}")
                open_rows.pop()

            elif token == "Frames:":
                frame_count = int(line[1])

            elif token == "Frame" and len(line) > 2 and line[1] == "Time:":
                # Checked here, although the Bvh setter applies the same
                # rule, so that the error names the file and the line.
                try:
                    _validate_frame_time(float(line[2]))
                except ValueError as e:
                    raise ValueError(
                        f"Could not read the frame time at line {line_number} "
                        f"in file {filepath}: {e}"
                    ) from e
                frame_time = _frame_time_from_text(line[2])
                # --- we close the loop related to reading the hierarchy ---
                break
            # Other tokens ('HIERARCHY', 'MOTION') carry no data — skipped.

        # small test to see if we reach the end of the hierarchy with no trouble.
        if not table:
            raise ValueError(f"No ROOT declaration found in {filepath}")
        if frame_count == 0 or frame_time == 0.0:
            raise ValueError(
                f"Frame count ({frame_count}) or frame time ({frame_time}) "
                f"is missing or zero in {filepath}"
            )

        node_list = nodes_from_table(table)

        # ----------  End of the Hierarchy part. After the hierarchy comes the frames data.

        # Expected channels: the sum of the CHANNELS lines.
        num_channels = len(file_columns)

        # loadtxt warns, rather than raises, on input with no data row; the
        # first one is found here so that the parse never warns (it runs on
        # read_bvh_directory's worker threads, see _bvh_from_parsed). A data
        # row is what loadtxt reads as one: text left after a '#' comment is
        # cut off. The rest of the file is streamed to loadtxt behind it.
        first_row = next((row for row in f if row.split("#", 1)[0].strip()), None)
        if first_row is None:
            raise ValueError(f"BVH declares {frame_count} frames but file contains 0 data lines")
        frame_array = np.loadtxt(chain([first_row], f), ndmin=2)
        if frame_array.shape[0] != frame_count:
            raise ValueError(
                f"BVH declares {frame_count} frames but file contains "
                f"{frame_array.shape[0]} data lines"
            )
        if frame_array.shape[1] != num_channels:
            raise ValueError(
                f"BVH motion lines have {frame_array.shape[1]} values per "
                f"frame but the hierarchy declares {num_channels} channels"
            )

    # Put each block's columns in the order pybvh stores them: a
    # rotation-first or interleaved block, or position channels in another
    # order than X Y Z, are read as if the file declared the stored order.
    if file_columns != list(range(num_channels)):
        frame_array = frame_array[:, file_columns]

    return _ParsedBvh(node_list, frame_array, frame_time)


def _parse_channels_line(parts: list[str]) -> list[tuple[str, str]]:
    """Parse a ``CHANNELS`` line into ``(kind, axis)`` tuples in file order.

    ``kind`` is ``'pos'`` or ``'rot'``, classified by token suffix (``endswith('position')`` / ``endswith('rotation')``, case-insensitive); ``axis`` is ``'X'``/``'Y'``/``'Z'``.
    """
    try:
        declared_count = int(parts[1])
    except (IndexError, ValueError) as e:
        raise ValueError(f"malformed CHANNELS line: {' '.join(parts)!r}") from e
    tokens = parts[2:]
    if len(tokens) != declared_count:
        raise ValueError(f"CHANNELS declares {declared_count} channels but lists {len(tokens)}")
    channels: list[tuple[str, str]] = []
    for tok in tokens:
        tok_lower = tok.lower()
        if tok_lower.endswith("position"):
            kind = "pos"
        elif tok_lower.endswith("rotation"):
            kind = "rot"
        else:
            raise ValueError(
                f"unrecognized channel token {tok!r} (expected e.g. 'Xposition' or 'Yrotation')"
            )
        axis = tok[0].upper()
        if axis not in ("X", "Y", "Z"):
            raise ValueError(f"unrecognized axis in channel token {tok!r}")
        channels.append((kind, axis))
    return channels


def _stored_channel_order(channels: list[tuple[str, str]]) -> list[int]:
    """The column indices of a node's channel block, in the order pybvh stores them.

    pybvh stores a node's position channels first, in X, Y, Z order (the order of a ``root_pos`` row), then its rotation channels in their declared order, which is the node's Euler order. *channels* is the ``(kind, axis)`` list of :func:`_parse_channels_line`, in file order; the result lists, for each stored channel, the index of its column in the file. A block with no position channels keeps its order.

    Raises ``ValueError`` when the position channels are not X, Y and Z, one of each.
    """
    pos_cols = sorted(
        ((axis, i) for i, (kind, axis) in enumerate(channels) if kind == "pos"),
    )
    pos_axes = "".join(axis for axis, _ in pos_cols)
    if pos_axes not in ("", "XYZ"):
        declared = "".join(axis for kind, axis in channels if kind == "pos")
        raise ValueError(f"position channels must be X, Y and Z, one of each, got {declared!r}")
    rot_cols = [i for i, (kind, _) in enumerate(channels) if kind == "rot"]
    return [i for _, i in pos_cols] + rot_cols


def _read_end_site_block(tokens: list[str], f: TextIO, line_number: int) -> tuple[list[float], int]:
    """Read an End Site block's body through its closing ``}``, on one line or several.

    *tokens* are the tokens that follow ``End Site`` on its own line. The body is read as one stream of tokens, whatever the line breaks: ``End Site { OFFSET 0 8 0 }`` on one line, the ``{`` on the ``End Site`` line, ``OFFSET 0 8 0 }`` on one line, and the multi-line form all read the same.

    Text the multi-line form carried and the line-based reader ignored is still ignored: tokens after ``End Site`` before any ``{`` (``End Site Head_End``), and tokens after a ``{`` or a ``}`` that starts its line. The body therefore starts after the ``{`` only when that ``{`` is on the ``End Site`` line: ``{ OFFSET 0 8 0 }`` on a line of its own reads no OFFSET, as in 0.9.0 and as for a JOINT's ``{``. Text after a ``{`` on the ``End Site`` line is the body, so ``End Site { # tip`` raises, where 0.9.0 ignored the whole line after ``End Site``. A token after a ``}`` that does not start its line (``End Site { OFFSET 0 8 0 } }``) is refused: ignoring it could drop the parent joint's ``}`` and nest the next joint under the wrong parent.

    Returns ``(offset, line_number)``, *line_number* being the line of the closing ``}``.
    """
    body = tokens[tokens.index("{") :] if "{" in tokens else []
    while "}" not in body:
        raw_ln = next(f, None)
        if raw_ln is None:
            raise ValueError("end site block is not closed")
        line_number += 1
        parts = raw_ln.split()
        if parts[:1] in (["{"], ["}"]):
            # The line-based form: the rest of the line is ignored, as
            # the hierarchy reader ignores it after every other brace
            # that starts its line.
            parts = parts[:1]
        body.extend(parts)
    close = body.index("}")
    if close + 1 < len(body):
        raise ValueError(f"unexpected token {body[close + 1]!r} after the end site's '}}'")

    offset: list[float] | None = None
    i = 0
    while i < close:
        token = body[i]
        i += 1
        if token == "{":
            continue
        elif token == "OFFSET":
            values = []
            while i < close and body[i] not in ("{", "OFFSET", "CHANNELS"):
                values.append(float(body[i]))
                i += 1
            offset = values
        elif token == "CHANNELS":
            raise ValueError("end site must not declare CHANNELS")
        else:
            raise ValueError(f"unexpected token {token!r} in end site block")

    return (_checked_offset(offset, "end site"), line_number)


def _checked_offset(offset: list[float] | None, node_type: str) -> list[float]:
    """*offset*, once checked to be an ``OFFSET`` of 3 values that the block declared."""
    if offset is None:
        raise ValueError(f"{node_type} missing OFFSET line")
    if len(offset) != 3:
        raise ValueError(f"OFFSET must have 3 values, got {len(offset)}")
    return offset


def _read_node_block(
    node_type: str, f: TextIO, line_number: int
) -> tuple[list[float], list[tuple[str, str]], int]:
    """Read the lines opening a root's or a joint's block: ``{``, ``OFFSET``, and ``CHANNELS``.

    Token-driven — each line is dispatched on its leading token, and completeness is validated per node type at the end, so blank lines and line-order variations don't break parsing. The block is left open (its children follow). An End Site block is read by :func:`_read_end_site_block`.

    Returns ``(offset, channels, line_number)`` where ``channels`` is the ``(kind, axis)`` list from :func:`_parse_channels_line`.
    """
    if node_type not in ("root", "joint"):
        raise ValueError("node_type should be either root or joint")

    offset: list[float] | None = None
    channels: list[tuple[str, str]] | None = None

    for raw_ln in f:
        line_number += 1
        parts = raw_ln.split()
        if not parts:
            continue
        token = parts[0]
        if token == "{":
            continue
        elif token == "}":
            raise ValueError(f"{node_type} block closed before OFFSET/CHANNELS were read")
        elif token == "OFFSET":
            offset = [float(x) for x in parts[1:]]
        elif token == "CHANNELS":
            channels = _parse_channels_line(parts)
        else:
            raise ValueError(f"unexpected token {token!r} in {node_type} block")
        if offset is not None and channels is not None:
            break

    # ---- per-node-type validation ----
    offset = _checked_offset(offset, node_type)

    if channels is None:
        raise ValueError(f"{node_type} missing CHANNELS line")
    num_pos = sum(1 for kind, _ in channels if kind == "pos")
    num_rot = len(channels) - num_pos
    if node_type == "root":
        if (num_pos, num_rot) not in ((3, 3), (0, 0)):
            raise ValueError(
                f"root must have 3 position + 3 rotation channels, or none "
                f"(CHANNELS 0), got {num_pos} position + {num_rot} rotation"
            )
    elif (num_pos, num_rot) not in ((0, 3), (3, 3)):
        raise ValueError(
            f"joint must have 3 rotation channels, or 3 position + 3 rotation "
            f"channels, got {num_pos} position + {num_rot} rotation"
        )

    return (offset, channels, line_number)


# ----------------------------------------------------------------
#  Writing
# ----------------------------------------------------------------


def write_bvh_file(
    bvh: Bvh, filepath: str | Path, verbose: bool = False, overwrite: bool = True
) -> None:
    """Write a Bvh object to a ``.bvh`` file.

    Parameters
    ----------
    bvh : Bvh
        The motion data to write.
    filepath : str or Path
        Destination file path.  Must have a ``.bvh`` extension.
    verbose : bool, optional
        If True, print a one-line confirmation to stdout on success.
        Default ``False``, so that preprocessing loops that write many
        files do not flood the terminal by default.
    overwrite : bool, optional
        If True (default), replace an existing file at ``filepath``.
        Pass ``False`` to refuse instead: the call then raises
        ``FileExistsError``. That is worth doing when the destination is
        hand-authored data rather than a regenerable output.

    Raises
    ------
    ValueError
        If the file extension is not ``.bvh``, or if ``bvh.frame_time``
        is 0 (unset). A file must state its frame time, and
        :func:`read_bvh_file` refuses ``Frame Time: 0``. Also if the
        clip's motion arrays disagree on frame count (the setters do not
        check it); the file is then left as it was.
    FileNotFoundError
        If the parent directory does not exist.
    FileExistsError
        If ``filepath`` exists and ``overwrite=False``.

    Notes
    -----
    pybvh stores joint angles in radians, but the BVH format requires
    degrees. This function converts them on write.

    Offsets and motion values are written with 6 decimal places. That is
    the de facto BVH convention (and what most DCC tools emit). So
    motion data re-read from a written file is quantized at ~1e-6, in
    the skeleton's length unit and in degrees.

    ``Frame Time`` is the exception. It is written at 17 significant
    digits, with trailing zeros kept (``f"{frame_time:#.17g}"``:
    ``0.033333333333333333`` for 30 fps, ``0.12000000000000000`` for
    0.12 s). So the file holds the clip's frame time without loss. A
    truncated frame time compounds across every frame of a resample, but
    a truncated coordinate does not. The shortest text that reads back
    as the same float (Python's ``repr``) is not enough, because
    :func:`read_bvh_file` takes a ``Frame Time`` with few decimals for
    an exporter's truncated rate. So ``0.12`` would read back as
    ``1 / 8``, and ``0.033`` as ``1 / 30``. The reader keeps a text of
    17 significant digits as read. So every frame time that this
    function writes reads back as the same float.

    The BVH format carries no place for ``world_up``, ``lr_mapping``, or
    ``source_path``. Those are lost on write, and re-inferred on read.
    The root's channels, and a translating joint's, are always written
    position-first, as ``Xposition Yposition Zposition``, then the
    rotation channels in the node's Euler order, whatever order the
    source file declared. So a write reorders a node whose file declared
    its position channels in another order, after its rotations or
    interleaved with them (:func:`read_bvh_file` reads all three).
    """
    filepath = Path(filepath)
    if filepath.suffix != ".bvh":
        raise ValueError(f"{filepath.name} is not a .bvh file")
    elif not filepath.parent.exists():
        raise FileNotFoundError(f"directory does not exist: {filepath.parent}")
    # checked before the file is opened — "w" truncates on open, so a late
    # check would already have destroyed the data it is meant to protect
    elif not overwrite and filepath.exists():
        raise FileExistsError(f"{filepath} already exists; pass overwrite=True to replace it.")
    # A BVH file must state its frame time, and the reader refuses 0.
    _require_rate(bvh.frame_time, f"Writing {filepath.name}")
    # Read before the file is opened: it raises on arrays that disagree on
    # frame count, which would otherwise be broadcast across the frames.
    arrays = bvh._motion_on_skeleton()

    def offset_to_str(node: BvhNode) -> str:
        offset_str = "OFFSET"
        for num in node.offset:
            offset_str += " " + f"{num:.6f}"
        return offset_str

    def channels_to_str(node: BvhJoint) -> str:
        # The joint's block as _frame_columns lays it out: its position
        # channels, if any, then its rotation channels.
        tokens = [f"{axis}position" for axis in _pos_channels(node)]
        tokens += [f"{axis}rotation" for axis in node.rot_channels]
        return " ".join(["CHANNELS", str(len(tokens)), *tokens])

    def rec_node_to_file(node: BvhNode, file: TextIO, depth: int = 0) -> None:
        if node.is_end_site():
            print("\t" * depth + "End Site", file=file)
            print("\t" * depth + "{", file=file)
            print("\t" * (depth + 1) + offset_to_str(node), file=file)
            print("\t" * depth + "}", file=file)
        else:
            if node.parent is None:
                type_str = "ROOT"
            else:
                type_str = "JOINT"
            print("\t" * depth + type_str + " " + node.name, file=file)
            print("\t" * depth + "{", file=file)
            print("\t" * (depth + 1) + offset_to_str(node), file=file)
            print("\t" * (depth + 1) + channels_to_str(node), file=file)  # type: ignore[arg-type]
            for child in node.children:  # type: ignore[attr-defined]
                rec_node_to_file(child, file=file, depth=depth + 1)
            print("\t" * depth + "}", file=file)

    with open(filepath, "w") as f:
        f.write("HIERARCHY\n")

        rec_node_to_file(bvh.root, file=f)

        f.write("MOTION\n")
        f.write(f"Frames: {bvh.frame_count}\n")
        f.write(f"Frame Time: {float(bvh.frame_time):#.{_FLOAT64_EXACT_DIGITS}g}\n")

        F = bvh.frame_count
        if F > 0:
            columns = _frame_columns(bvh.nodes)
            motion = np.empty((F, columns.width), dtype=np.float64)
            # A static root has no column: its root_pos and its row of
            # joint_angles are not written.
            if columns.root_pos.size:
                motion[:, columns.root_pos] = arrays["root_pos"]
            motion[:, columns.joint_translations] = arrays["joint_translations"]
            # pybvh stores angles in radians; BVH format requires degrees.
            motion[:, columns.joint_angles] = np.rad2deg(
                arrays["joint_angles"][:, columns.rotating_joints]
            )
            np.savetxt(f, motion, fmt="%.6f", delimiter=" ")

    if verbose:
        print(
            f"Successfully saved the file {filepath.name} at the location\n{filepath.parent.absolute()}"
        )
