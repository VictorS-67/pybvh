"""Batch file loading and numpy export utilities for BVH datasets."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, overload

import numpy as np
import numpy.typing as npt

from ._warnings import user_stacklevel
from .bvh import Bvh
from .features import to_feature_array
from .io import _bvh_from_parsed, _extract_bvh_file_info, _ParsedBvh
from .node_tree import _channel_difference, _hierarchy_difference, _NodeTreeDifference
from .tools import _matches_fps, _require_rate, _validate_fps


@dataclass
class HarmonizeReport:
    """Per-call summary of what :func:`harmonize` did to each clip.

    All fields use JSON-native types so the report can be serialized
    directly with ``json.dumps(dataclasses.asdict(report))`` and embedded
    as audit metadata alongside a preprocessed dataset.

    Attributes
    ----------
    kept_indices : list of int
        Indices (into the input ``clips`` list) of clips that survived
        the topology gate.
    kept_sources : list of str or None
        ``source_path`` of each kept clip, aligned with ``kept_indices``.
    dropped_indices : list of int
        Indices of clips that were dropped by the topology gate.
    dropped_sources : list of str or None
        ``source_path`` of each dropped clip, aligned with ``dropped_indices``.
    drop_reasons : list of str
        One human-readable reason per dropped clip, aligned with
        ``dropped_indices``.
    applied_stages : list of dict
        One dict per kept clip, aligned with ``kept_indices``. Each dict
        records which harmonization stages ran for that clip, with
        before→after where meaningful. Possible keys:
        ``"retarget"``, ``"resample"``, ``"world_up"``, ``"rest_up"``,
        ``"rest_forward"``, ``"euler_order"``. Empty dict means the clip
        passed the gate without needing any transformation.
        ``"resample"`` records an interpolation only: a clip that already
        has ``target_fps``'s rate and only takes its exact frame time has
        no ``"resample"`` key.
    """

    kept_indices: list[int] = field(default_factory=list)
    kept_sources: list[str | None] = field(default_factory=list)
    dropped_indices: list[int] = field(default_factory=list)
    dropped_sources: list[str | None] = field(default_factory=list)
    drop_reasons: list[str] = field(default_factory=list)
    applied_stages: list[dict[str, str]] = field(default_factory=list)


def _natural_sort_key(path: Path) -> tuple:
    """Sort key comparing embedded digit runs numerically, case-insensitively.

    ``(is_digit, value)`` pairs keep number/text comparisons type-safe at
    run boundaries (a digit run never compares against a text run).
    """
    return tuple(
        (True, int(token)) if token.isdigit() else (False, token.lower())
        for token in re.split(r"(\d+)", str(path))
    )


def read_bvh_directory(
    dirpath: str | Path,
    pattern: str = "*.bvh",
    sort: bool | str = True,
    parallel: bool = False,
    max_workers: int | None = None,
    world_up: str = "auto",
    warn_on_world_up_disagreement: bool = True,
    lr_mapping: dict[str, str] | None = None,
    skip_errors: bool = False,
    body_anchor: str | None = None,
    rest_up: str | None = "auto",
    rest_forward: str | None = "auto",
) -> list[Bvh]:
    """Load all BVH files from a directory.

    Parameters
    ----------
    dirpath : str or Path
        Directory to search for BVH files.
    pattern : str, optional
        Glob pattern to filter files (default ``"*.bvh"``).
    sort : bool or {"lexicographic", "natural"}, optional
        File ordering. ``True`` (default) and ``"lexicographic"`` sort
        by full path string — the same order Python's ``sorted()`` over
        paths produces, so a list built elsewhere with ``sorted()``
        (labels, split manifests) stays index-aligned; note it puts
        ``file10.bvh`` before ``file2.bvh``. ``"natural"`` compares
        embedded digit runs numerically (``file2`` before ``file10``,
        case-insensitive) — opt-in, because silently diverging from the
        ecosystem's lexicographic default would misalign such parallel
        lists. ``False`` keeps the filesystem's glob order
        (non-deterministic across platforms).
    parallel : bool, optional
        If True, read and parse the files in parallel using threads.
        Parsing is CPU-bound and GIL-limited, so this mainly helps on
        slow storage (network filesystems, cold disks); expect little
        speedup on a warm local disk. Each clip is then built on the
        calling thread, so its warnings (such as the world-up
        disagreement) name the line that called this function, as they
        do without ``parallel``.
    max_workers : int or None, optional
        Maximum number of threads when ``parallel=True``.
        None defers to the ``ThreadPoolExecutor`` default.
    world_up : str, optional
        World vertical axis applied to every loaded file.
        ``"auto"`` (default) auto-detects per file.  Pass e.g.
        ``"+y"`` to override all files uniformly.
    warn_on_world_up_disagreement : bool, optional
        Passed to :func:`read_bvh_file` for every file: ``False``
        silences the rest-pose / first-frame disagreement warning on
        each clip, for its lifetime (see there).
    lr_mapping : dict or None, optional
        Explicit left/right joint pair mapping applied to every loaded
        file. Useful when a whole dataset shares an unusual naming
        convention the auto-detect heuristic can't parse.
    skip_errors : bool, optional
        If True, files that fail to load emit a ``UserWarning`` and are
        skipped. If False (default), the first failure propagates as
        the original exception. Use True when robustness against
        occasional corrupt files matters more than strict verification.
    body_anchor : str or None, optional
        The name of the joint the body's measures start from, set on
        every loaded file (see :func:`read_bvh_file`). A file that has no
        joint of that name, or more than one, fails to load, as
        ``skip_errors`` says.
    rest_up : str or None, optional
        The skeleton's own up, a signed axis string, stated on every
        loaded file (see :func:`read_bvh_file`). ``"auto"`` (default)
        reads it from each file's rest pose.
    rest_forward : str or None, optional
        The direction the rest pose faces, a signed axis string, stated on
        every loaded file (see :func:`read_bvh_file`). ``"auto"``
        (default) reads it from each file's rest pose.

    Returns
    -------
    list of Bvh
        One Bvh object per successfully loaded file. Shorter than the
        set of matched files when ``skip_errors=True`` and some failed.

    Raises
    ------
    FileNotFoundError
        If ``dirpath`` does not exist.
    """
    if isinstance(sort, str) and sort not in ("lexicographic", "natural"):
        raise ValueError(f"sort must be a bool, 'lexicographic' or 'natural', got {sort!r}")

    dirpath = Path(dirpath)
    if not dirpath.is_dir():
        raise FileNotFoundError(f"Directory not found: {dirpath}")

    files = list(dirpath.glob(pattern))
    if sort == "natural":
        files.sort(key=_natural_sort_key)
    elif sort:
        files.sort()

    if not files:
        return []

    # Only the parse runs on worker threads. Building the Bvh infers its
    # world up axis, which can warn, and a warning raised on a worker
    # thread cannot name the caller's line: that thread's stack holds none
    # of the caller's frames. Built here, on the caller's thread, every
    # warning of every file names the call to this function. The parses
    # are taken one at a time, in file order, and each is dropped once its
    # clip is built, so a large directory never holds every parse at once
    # and the first failing file is the one raised or skipped first.
    with ExitStack() as stack:
        if parallel:
            from concurrent.futures import ThreadPoolExecutor

            pool = stack.enter_context(ThreadPoolExecutor(max_workers=max_workers))
            parsed_files: Iterator[_ParsedBvh | Exception] = pool.map(_parse_or_error, files)
            # Closing the map's generator (typeshed types it as a plain
            # Iterator) cancels the parses no worker has started. Registered
            # after the pool, it runs before the pool's shutdown, which would
            # otherwise wait for every queued parse before a failure reaches
            # the caller.
            stack.callback(parsed_files.close)  # type: ignore[attr-defined]
        else:
            parsed_files = map(_parse_or_error, files)

        clips = []
        for path, parsed in zip(files, parsed_files, strict=True):
            try:
                if isinstance(parsed, Exception):
                    raise parsed
                clips.append(
                    _bvh_from_parsed(
                        parsed,
                        path,
                        world_up=world_up,
                        warn_on_world_up_disagreement=warn_on_world_up_disagreement,
                        lr_mapping=lr_mapping,
                        body_anchor=body_anchor,
                        rest_up=rest_up,
                        rest_forward=rest_forward,
                    )
                )
            except Exception as error:
                if not skip_errors:
                    raise
                warnings.warn(
                    f"read_bvh_directory: skipping {path} ({type(error).__name__}: {error})",
                    stacklevel=user_stacklevel(),
                )
    return clips


def _parse_or_error(path: Path) -> _ParsedBvh | Exception:
    """The parsed contents of the BVH file *path*, or the exception
    parsing it raised, handed back to the caller's thread to raise or
    skip."""
    try:
        return _extract_bvh_file_info(path)
    except Exception as error:
        return error


@overload
def harmonize(
    clips: list[Bvh],
    *,
    reference: Bvh | None = ...,
    target_fps: float | None = ...,
    target_world_up: str | None = ...,
    target_rest_up: str | None = ...,
    target_rest_forward: str | None = ...,
    target_euler_order: str | None = ...,
    on_incompatible: Literal["drop", "raise"] = ...,
    verbose: bool = ...,
    return_report: Literal[False] = ...,
) -> list[Bvh]: ...
@overload
def harmonize(
    clips: list[Bvh],
    *,
    reference: Bvh | None = ...,
    target_fps: float | None = ...,
    target_world_up: str | None = ...,
    target_rest_up: str | None = ...,
    target_rest_forward: str | None = ...,
    target_euler_order: str | None = ...,
    on_incompatible: Literal["drop", "raise"] = ...,
    verbose: bool = ...,
    return_report: Literal[True],
) -> tuple[list[Bvh], HarmonizeReport]: ...
def harmonize(
    clips: list[Bvh],
    *,
    reference: Bvh | None = None,
    target_fps: float | None = None,
    target_world_up: str | None = None,
    target_rest_up: str | None = None,
    target_rest_forward: str | None = None,
    target_euler_order: str | None = None,
    on_incompatible: Literal["drop", "raise"] = "drop",
    verbose: bool = True,
    return_report: bool = False,
) -> list[Bvh] | tuple[list[Bvh], HarmonizeReport]:
    """Apply dataset-level harmonization to a list of clips.

    For each clip, applies in order:

    1. **Topology check vs ``reference``** (if provided). On mismatch,
       the clip is dropped or raises per ``on_incompatible``.
    2. **Bone-proportion retargeting** to ``reference`` (if provided).
    3. **Frame-rate resampling** to ``target_fps`` (if provided and the
       clip does not already have that rate by :meth:`Bvh.matches_rate`'s
       rule). A clip that has it is not interpolated; it takes the frame
       time ``1 / target_fps`` exactly.
    4. **World-up reorientation** to ``target_world_up`` (if provided
       and ``bvh.world_up != target_world_up``).  Rotates the entire
       scene — affects offsets, root_pos, and the ``world_up`` flag.
    5. **Rest-up reorientation** to ``target_rest_up`` (if provided and
       ``bvh.rest_up != target_rest_up``).  Rotates only the rest-pose
       offsets and compensates joint rotations so FK positions are
       unchanged; the world frame is untouched.
    6. **Rest-forward reorientation** to ``target_rest_forward`` (if
       provided and ``bvh.rest_forward != target_rest_forward``). A clip
       whose ``rest_forward`` is the default raises (see Raises).
       Rotates rest-pose offsets around the vertical axis so the
       skeleton's rest-pose facing matches.
    7. **Euler-order re-expression** to ``target_euler_order`` (if
       provided and any per-joint Euler order differs). Re-expresses
       each joint's stored Euler angles in the target order while
       preserving the underlying rotations.

    The ordering matters: world-up is "heaviest" (touches everything),
    rest-up modifies only rest-pose offsets (leaving world frame intact),
    and rest-forward is a further rotation of those same offsets about
    rest up, which is the target one by then. Euler-order re-expression runs last because it only
    rewrites channel layout, not geometry.

    On a clip with a static root (``CHANNELS 0``), the rest-up and
    rest-forward stages keep the FK positions too: each child of the root
    takes the compensating rotation that a root that moves takes, as
    :func:`~pybvh.transforms.reorient_rest_up` and
    :func:`~pybvh.transforms.reorient_rest_forward` describe.

    Any of the ``reference`` / ``target_*`` kwargs may be ``None`` to
    skip that stage. Passing all as ``None`` returns a shallow copy of
    ``clips`` (no-op).

    Parameters
    ----------
    clips : list of Bvh
        Input clips.
    reference : Bvh or None
        If provided, every clip must match ``reference.matches_hierarchy``
        (same joints, same parent structure — rest offsets are allowed
        to differ since retargeting will overwrite them next).
        Kept clips are then retargeted to ``reference``'s bone offsets.
    target_fps : float or None
        Target frame rate in Hz. Clips without this rate by
        :meth:`Bvh.matches_rate`'s rule are resampled via quaternion
        SLERP. The others keep their samples. Every kept clip leaves
        with the frame time ``1 / target_fps``, the one
        ``bvh.fps = target_fps`` sets, so the results join.
    target_world_up : str or None
        Signed-axis string (``'+y'``, ``'-z'``, ...). Clips whose
        ``world_up`` differs are rotated via ``reorient_world_up``.
    target_rest_up : str or None
        Signed-axis string. Clips whose ``rest_up`` differs are
        corrected via ``reorient_rest_up``. Typically used to fix files
        whose rest pose and animation disagree on the up axis.
    target_rest_forward : str or None
        Signed-axis string. Clips whose ``rest_forward`` differs are
        rotated via ``reorient_rest_forward`` so the rest pose faces a
        consistent direction across the dataset. A clip whose
        ``rest_forward`` is the default raises (see Raises); one whose
        ``rest_forward`` you stated is turned from it, and the result
        states the target. With ``reference``, state it on
        ``reference``: the retarget stage gives each clip the stated
        axes of ``reference``, and drops those of the clip.
    target_euler_order : str or None
        Three-character order like ``'XYZ'`` / ``'ZYX'``. When set,
        clips with any joint whose Euler order differs are re-expressed
        in the target order via :meth:`Bvh.change_euler_order`. A static
        root (``CHANNELS 0``) declares no rotation channel: it keeps none,
        and its order does not count as a difference. This is
        orientation-preserving: underlying rotations are unchanged; only
        the channel layout is rewritten. Numerical drift can occur
        on gimbal-lock-adjacent rotations — for bit-exact round-trips
        across the conversion, prefer rotation-invariant representations
        (``'6d'`` / ``'quat'``) downstream.
    on_incompatible : {"drop", "raise"}, optional
        Behavior on topology mismatch with ``reference``.
        ``"drop"`` (default) skips the clip; ``"raise"`` raises
        ``ValueError`` at the first mismatch.
    verbose : bool, optional
        If True (default), emit a single ``UserWarning`` at end of call
        when one or more clips were dropped, summarizing how many were
        dropped and identifying the first few. Set to False to silence
        the summary entirely.
    return_report : bool, optional
        If True, return ``(clips, report)`` where ``report`` is a
        :class:`HarmonizeReport` describing every stage applied to every
        kept clip plus per-clip drop reasons. Default ``False`` keeps
        the return type as a plain ``list[Bvh]``.

    Returns
    -------
    list of Bvh, or (list of Bvh, HarmonizeReport)
        Harmonized clips (and optional report). The list may be shorter
        than ``clips`` if any were dropped.

    Raises
    ------
    ValueError
        If ``on_incompatible`` is not one of the accepted values, if
        ``on_incompatible='raise'`` and a clip mismatches ``reference``,
        if ``target_fps`` is not a positive finite number, or if
        ``target_fps`` is given and a clip's ``frame_time`` is 0
        (unset). A stage raises as its operation raises, for instance
        the rest-up stage on a static root with a child that declares
        no position channels, or the rest-forward stage on a clip whose
        ``rest_forward`` is the default
        (``orientation_report.rest_forward_source`` is ``"default"``),
        whatever ``target_rest_forward`` is, the default axis included:
        :func:`~pybvh.transforms.reorient_rest_forward` refuses to turn
        it. ``on_incompatible`` does not apply to these errors: it
        concerns the topology against ``reference``.
    """
    if on_incompatible not in ("drop", "raise"):
        raise ValueError(f"on_incompatible must be 'drop' or 'raise', got {on_incompatible!r}")
    if target_fps is not None:
        _validate_fps(target_fps, "target_fps")

    report = HarmonizeReport()
    out: list[Bvh] = []
    for i, b in enumerate(clips):
        difference = (
            None
            if reference is None
            else _hierarchy_difference(reference.nodes, b.nodes, atol=None)
        )
        if difference is not None:
            reason = "topology mismatch with reference"
            if on_incompatible == "raise":
                raise ValueError(
                    f"Clip at index {i} has incompatible topology with reference: "
                    f"{difference.message}."
                )
            report.dropped_indices.append(i)
            report.dropped_sources.append(b.source_path)
            report.drop_reasons.append(reason)
            continue

        stages: dict[str, str] = {}
        if reference is not None:
            b = b.retarget(reference)
            stages["retarget"] = "applied"
        if target_fps is not None:
            _require_rate(b.frame_time, "harmonize()", index=i)
            if b.frame_time != 1.0 / target_fps:
                # resample keeps the samples of a clip of the same rate and
                # only relabels it; the report records an interpolation.
                interpolates = not _matches_fps(b.frame_time, target_fps, "target_fps")
                old_fps = b.fps
                b = b.resample(target_fps)
                if interpolates:
                    stages["resample"] = f"{old_fps:.4g}→{target_fps:.4g}"
        if target_world_up is not None and b.world_up != target_world_up:
            old_world_up = b.world_up
            b = b.reorient_world_up(target_world_up)
            stages["world_up"] = f"{old_world_up}→{target_world_up}"
        if target_rest_up is not None and b.rest_up != target_rest_up:
            old_rest_up = b.rest_up
            b = b.reorient_rest_up(target_rest_up)
            stages["rest_up"] = f"{old_rest_up}→{target_rest_up}"
        if target_rest_forward is not None:
            # rest_forward is read only when it is stated or measured, where
            # it does not warn; on the default, reorient_rest_forward refuses
            # the clip, the default axis included.
            old_rest_forward = (
                None if b.orientation_report.rest_forward_source == "default" else b.rest_forward
            )
            if old_rest_forward != target_rest_forward:
                b = b.reorient_rest_forward(target_rest_forward)
                stages["rest_forward"] = f"{old_rest_forward}→{target_rest_forward}"
        if target_euler_order is not None:
            converted = b._in_euler_order(target_euler_order)
            if converted is not None:
                b = converted
                stages["euler_order"] = f"→{target_euler_order}"

        report.kept_indices.append(i)
        report.kept_sources.append(b.source_path)
        report.applied_stages.append(stages)
        out.append(b)

    if verbose and report.dropped_indices:
        warnings.warn(_harmonize_summary(report, len(clips)), stacklevel=user_stacklevel())

    if return_report:
        return out, report
    return out


def _harmonize_summary(report: HarmonizeReport, total: int) -> str:
    """Build the end-of-call UserWarning text describing the drops."""
    n_drop = len(report.dropped_indices)
    preview_n = min(5, n_drop)
    preview: list[str] = []
    for k in range(preview_n):
        idx = report.dropped_indices[k]
        src = report.dropped_sources[k]
        preview.append(f"'{src}'" if src is not None else f"index {idx}")
    more = "" if n_drop <= preview_n else f", +{n_drop - preview_n} more"
    return (
        f"harmonize: dropped {n_drop}/{total} clips (topology mismatch with "
        f"reference). First divergent: {', '.join(preview)}{more}. "
        f"Pass return_report=True for the full drop list with reasons."
    )


def _clip_label(bvh: Bvh, idx: int) -> str:
    """Identify a clip by source_path when available, falling back to index."""
    if bvh.source_path is not None:
        return f"index {idx} ('{bvh.source_path}')"
    return f"index {idx}"


def _hierarchy_mismatch_message(
    difference: _NodeTreeDifference, ref: Bvh, bvh: Bvh, ref_idx: int, idx: int
) -> str:
    """The diagnostic of a ``matches_hierarchy`` failure: *difference*,
    between the two clips named."""
    message = (
        f"Skeleton hierarchy mismatch between {_clip_label(ref, ref_idx)} and "
        f"{_clip_label(bvh, idx)}: {difference.message}."
    )
    if difference.kind == "offset":
        message += " Pre-harmonize bone proportions via harmonize(clips, reference=ref)."
    return message


def _channel_mismatch_message(
    difference: _NodeTreeDifference, ref: Bvh, bvh: Bvh, ref_idx: int, idx: int, representation: str
) -> str:
    """The diagnostic of a ``matches_channels`` failure: *difference*,
    between the two clips named, with the way to harmonize them."""
    if difference.kind == "position_channels":
        return (
            f"Position-channel mismatch between {_clip_label(ref, ref_idx)} and "
            f"{_clip_label(bvh, idx)} ({difference.message}): the clips translate "
            f"different joints."
        )
    return (
        f"Rotation-channel mismatch between {_clip_label(ref, ref_idx)} and "
        f"{_clip_label(bvh, idx)} ({difference.message}). For "
        f"representation='{representation}', mismatched Euler orders corrupt "
        f"the concatenated tensor's channel layout — pre-harmonize the dataset "
        f"with harmonize(clips, target_euler_order='<ORDER>'). For "
        f"representation='6d' / 'quat' / 'rotmat', the tensor is "
        f"order-agnostic and this check is skipped."
    )


def batch_to_numpy(
    bvh_list: list[Bvh],
    representation: str = "euler",
    include_root_pos: bool = True,
    pad: bool = False,
    pad_value: float = 0.0,
    include_joint_translations: bool = False,
) -> npt.NDArray[np.float64] | list[npt.NDArray[np.float64]]:
    """Convert a list of Bvh objects to NumPy arrays.

    All Bvh objects must share the same skeleton hierarchy. For
    representations whose channel layout depends on the source Euler
    order (``'euler'``, ``'axisangle'``), all clips must additionally
    share the same per-joint Euler orders. For rotation-invariant
    representations (``'6d'``, ``'quat'``, ``'rotmat'``) the
    Euler-order check is skipped. With ``include_joint_translations=True``
    all clips must also have the same translating joints, whatever the
    representation; with it off, which joints translate is not checked,
    because no column depends on it. The roots' position channels are
    never compared: a static root (``CHANNELS 0``) has the columns of a
    root with position channels.

    Parameters
    ----------
    bvh_list : list of Bvh
        BVH objects to convert.
    representation : str, optional
        Rotation representation: ``'euler'`` (default), ``'6d'``,
        ``'quat'``, ``'axisangle'``, or ``'rotmat'``.
    include_root_pos : bool, optional
        If True (default), prepend root position (3 columns) to
        the rotation data.
    pad : bool, optional
        If True, zero-pad shorter sequences to the maximum length
        and return a single 3-D array ``(B, F_max, D)``.
        If False (default), return a list of 2-D arrays.
    pad_value : float, optional
        Value to use for padding (default ``0.0``).
    include_joint_translations : bool, optional
        If True, add the block of joint translations after the root
        position, as :func:`~pybvh.features.to_feature_array` does.
        Default False.

    Returns
    -------
    ndarray or list of ndarray
        If ``pad=True``: array of shape ``(B, F_max, D)``.
        If ``pad=False``: list of arrays, each ``(F_i, D)``.

    Raises
    ------
    ValueError
        If skeletons are incompatible or representation is unknown.
    """
    if not bvh_list:
        raise ValueError("bvh_list is empty.")

    # The Euler orders shape the rotation columns of 'euler' and 'axisangle';
    # which joints translate shapes the columns of the translation block.
    rotation_order_matters = representation in ("euler", "axisangle")

    # Validate skeleton compatibility
    ref = bvh_list[0]
    for i, bvh in enumerate(bvh_list[1:], start=1):
        difference = _hierarchy_difference(ref.nodes, bvh.nodes)
        if difference is not None:
            raise ValueError(_hierarchy_mismatch_message(difference, ref, bvh, 0, i))
        if rotation_order_matters or include_joint_translations:
            difference = _channel_difference(
                ref.nodes,
                bvh.nodes,
                position_channels=include_joint_translations,
                root_position_channels=False,
                rotation_order=rotation_order_matters,
            )
            if difference is not None:
                raise ValueError(
                    _channel_mismatch_message(difference, ref, bvh, 0, i, representation)
                )

    # Per-clip extraction delegates to the features module — one place
    # owns the flat (F, D) layout, the valid-representation set, and its
    # error message.
    arrays: list[npt.NDArray[np.float64]] = [
        to_feature_array(
            bvh,
            representation=representation,
            include_root_pos=include_root_pos,
            include_joint_translations=include_joint_translations,
        )
        for bvh in bvh_list
    ]

    if pad:
        max_len = max(a.shape[0] for a in arrays)
        dim = arrays[0].shape[1]
        result = np.full((len(arrays), max_len, dim), pad_value, dtype=np.float64)
        for i, a in enumerate(arrays):
            result[i, : a.shape[0]] = a
        return result

    return arrays
