"""Spatial augmentation transforms for BVH motion data.

**Bvh-level API** — All transforms operate on :class:`~pybvh.bvh.Bvh`
objects and follow the ``inplace=False`` convention: by default they
return a new object, leaving the original unchanged.

**NumPy-level API** — Lower-level functions (``mirror_angles``,
``rotate_angles_vertical``) accept raw arrays + minimal metadata for
users who work with pre-extracted arrays.

All angle parameters are in **radians** (pybvh's internal convention);
functions that rotate accept a ``degrees=True`` flag matching the
convention in :mod:`~pybvh.rotations`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
import numpy.typing as npt

from . import rotations
from .bvhnode import BvhJoint, _euler_order, _is_translating_joint
from .tools import (
    _AXIS_CHAR_TO_IDX,
    _axis_index_sign,
    _axis_to_vector,
    _require_rate,
    _validate_axis_string,
)

if TYPE_CHECKING:
    from .bvh import Bvh


# =========================================================================
# The joints that move with the root
# =========================================================================


@dataclass(frozen=True)
class _MovingJoints:
    """The moving joints of a clip: the joints that the operations which
    move or turn the root move or turn.

    On a clip whose root moves, the root alone. On a static root
    (``CHANNELS 0``), each child of the root in :attr:`Bvh.nodes` order,
    each a joint with position channels: the static root acts as a root
    that does not move, and stays at its offset with no rotation. Built by
    :func:`_moving_joints`, which raises for a child that cannot move.

    Attributes
    ----------
    angle_columns : ndarray of int, shape (K,)
        Each moving joint's column of ``joint_angles``.
    translation_columns : ndarray of int, shape (K,), or None
        On a static root, each moving joint's column of
        ``joint_translations``; ``None`` on a root that moves, whose
        position is ``root_pos``.
    static_offset : ndarray, shape (3,), or None
        On a static root, its offset; ``None`` on a root that moves.
    """

    angle_columns: npt.NDArray[np.intp]
    translation_columns: npt.NDArray[np.intp] | None
    static_offset: npt.NDArray[np.float64] | None

    def positions(self, bvh: Bvh) -> npt.NDArray[np.float64]:
        """The moving joints' world positions in *bvh*, shape ``(F, K, 3)``: a
        new array.

        On a root that moves, ``root_pos``; on a static root, each child's
        translation plus the static root's offset.
        """
        motion = bvh._motion_on_skeleton()
        if self.translation_columns is None:
            return motion["root_pos"][:, None, :].copy()
        assert self.static_offset is not None  # set with translation_columns
        return motion["joint_translations"][:, self.translation_columns] + self.static_offset

    def motion_at(
        self, bvh: Bvh, positions: npt.NDArray[np.float64]
    ) -> dict[str, npt.NDArray[np.float64]]:
        """The motion arrays that put the moving joints of *bvh* at the world
        *positions*, shape ``(F, K, 3)``, as keywords of ``_set_motion``.

        On a root that moves, ``root_pos``. On a static root,
        ``joint_translations``, each child's column taking its position
        less the static root's offset; the static root's ``root_pos`` and
        the other columns stay.
        """
        if self.translation_columns is None:
            return {"root_pos": positions[:, 0]}
        assert self.static_offset is not None  # set with translation_columns
        translations = bvh._motion_on_skeleton()["joint_translations"].copy()
        translations[:, self.translation_columns] = positions - self.static_offset
        return {"joint_translations": translations}


def _moving_joints(bvh: Bvh, operation: str) -> _MovingJoints:
    """The moving joints of *bvh* (see :class:`_MovingJoints`).

    Raises ``ValueError``, naming it, for a child of a static root that
    declares no position channels (a joint that declares rotation channels
    only, or an end site): it cannot move with the others. *operation* is
    the caller's name, for the message. The callers read it before they
    change anything, so an ``inplace=True`` call that raises leaves the clip
    unchanged.
    """
    topology = bvh.fk_topology
    if not bvh.root.is_static():
        return _MovingJoints(topology.joint_idx[[0]], None, None)
    position = {id(node): i for i, node in enumerate(bvh.nodes)}
    children = [position[id(child)] for child in bvh.root.children]
    for i in children:
        if topology.translation_idx[i] < 0:
            raise ValueError(
                f"{operation} acts on each child of the static root {bvh.root.name!r} "
                f"(CHANNELS 0) as on a root that moves, but {bvh.nodes[i].name!r} declares "
                f"no position channels, so it cannot move with the others."
            )
    return _MovingJoints(
        topology.joint_idx[children], topology.translation_idx[children], bvh.root.offset.copy()
    )


# =========================================================================
# 6.5  Root Translation
# =========================================================================


@overload
def translate_root(
    bvh: Bvh,
    offset: npt.ArrayLike,
    *,
    inplace: Literal[True],
) -> None: ...
@overload
def translate_root(
    bvh: Bvh,
    offset: npt.ArrayLike,
    inplace: Literal[False] = ...,
) -> Bvh: ...
def translate_root(
    bvh: Bvh,
    offset: npt.ArrayLike,
    inplace: bool = False,
) -> Bvh | None:
    """Shift the root position by a constant 3-D offset.

    On a static root (``CHANNELS 0``), every tree below the root moves
    instead: the offset is added to each child's translation (its column of
    ``joint_translations``) in every frame, as it is added to the
    ``root_pos`` of a root that moves. The static root stays at its offset
    with no rotation.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    offset : array_like of shape (3,)
        Translation vector ``(dx, dy, dz)``.
    inplace : bool, optional
        If True, modify *bvh* and return None.

    Returns
    -------
    Bvh or None

    Raises
    ------
    ValueError
        If ``offset`` is not of shape ``(3,)``, or if the root is static
        and a child of it declares no position channels (a joint that
        declares rotation channels only, or an end site): that child cannot
        move with the others. The error names it, and an ``inplace=True``
        call leaves *bvh* unchanged.
    """
    moving = _moving_joints(bvh, "translate_root")
    off = np.asarray(offset, dtype=np.float64)
    if off.shape != (3,):
        raise ValueError(f"offset must have shape (3,), got {off.shape}")

    target = bvh._edit_target(inplace)
    target._set_motion(**moving.motion_at(target, moving.positions(target) + off))  # (F,K,3)+(3,)
    if inplace:
        return None
    return target


def random_translate_root(
    bvh: Bvh,
    offset_range: tuple[float, float] = (-100.0, 100.0),
    rng: np.random.Generator | None = None,
) -> Bvh:
    """Translate root by a random offset sampled uniformly per axis.

    Draws one offset and applies it with :func:`translate_root`, so on a
    static root (``CHANNELS 0``) it moves every tree below the root by that
    offset, and raises as :func:`translate_root` raises.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    offset_range : tuple of (low, high)
        Uniform sampling range applied to each axis independently.
    rng : numpy.random.Generator or None
        Random generator for reproducibility.

    Returns
    -------
    Bvh
    """
    if rng is None:
        rng = np.random.default_rng()
    offset = rng.uniform(offset_range[0], offset_range[1], size=3)
    return translate_root(bvh, offset)  # type: ignore[return-value]


# =========================================================================
# 6.4  Joint Noise Injection
# =========================================================================

# Rotation noise and position noise are separate functions because their
# sigmas are in different units — radians and the skeleton's length unit.
# A single call taking both meant `degrees=` had to apply to one argument
# and not the other, which is the shape of a unit bug waiting to happen.


@overload
def add_rotation_noise(
    bvh: Bvh,
    sigma: float,
    *,
    rng: np.random.Generator | None = ...,
    inplace: Literal[True],
    wrap: bool = ...,
    degrees: bool = ...,
) -> None: ...
@overload
def add_rotation_noise(
    bvh: Bvh,
    sigma: float,
    rng: np.random.Generator | None = ...,
    inplace: Literal[False] = ...,
    wrap: bool = ...,
    degrees: bool = ...,
) -> Bvh: ...
def add_rotation_noise(
    bvh: Bvh,
    sigma: float,
    rng: np.random.Generator | None = None,
    inplace: bool = False,
    wrap: bool = False,
    degrees: bool = False,
) -> Bvh | None:
    """Add zero-mean Gaussian noise to joint rotation angles.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    sigma : float
        Standard deviation of the rotation noise in **radians** (or
        degrees if ``degrees=True``), added to ``joint_angles``.
        ``0`` is a no-op and draws nothing from ``rng``.
    rng : numpy.random.Generator or None
        Random generator for reproducibility.
    inplace : bool, optional
        If True, modify *bvh* and return None.
    wrap : bool, optional
        If True, wrap noised angles to ``[-π, π]``. Default False:
        BVH channels can legitimately hold values outside that range
        (accumulated rotations spanning multiple turns), and wrapping
        those would corrupt them.
    degrees : bool, optional
        If True, interpret ``sigma`` in degrees. Default False (radians).

    Returns
    -------
    Bvh or None
        A static root's row (``CHANNELS 0``) gets no noise: the root
        does not rotate.

    See Also
    --------
    add_position_noise : The root-translation counterpart.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    sigma_rad = np.radians(sigma) if degrees else sigma
    if rng is None:
        rng = np.random.default_rng()

    target = bvh._edit_target(inplace)
    if sigma_rad > 0:
        noise = rng.normal(0.0, sigma_rad, target.joint_angles.shape)
        if target.root.is_static():
            # A static root does not rotate; the writer would drop its noise.
            noise[:, 0] = 0.0
        noised = target.joint_angles + noise
        if wrap:
            noised = (noised + np.pi) % (2.0 * np.pi) - np.pi
        target._set_motion(joint_angles=noised)
    if inplace:
        return None
    return target


@overload
def add_position_noise(
    bvh: Bvh,
    sigma: float,
    *,
    rng: np.random.Generator | None = ...,
    inplace: Literal[True],
) -> None: ...
@overload
def add_position_noise(
    bvh: Bvh,
    sigma: float,
    rng: np.random.Generator | None = ...,
    inplace: Literal[False] = ...,
) -> Bvh: ...
def add_position_noise(
    bvh: Bvh,
    sigma: float,
    rng: np.random.Generator | None = None,
    inplace: bool = False,
) -> Bvh | None:
    """Add zero-mean Gaussian noise to the root translation.

    On a static root (``CHANNELS 0``), every tree below the root moves
    instead: one noise array of shape ``(F, 3)`` is drawn, as for a root
    that moves, and added to each child's translation (its column of
    ``joint_translations``). Each frame thus has one noise vector, the same
    for every child, so the trees keep their places relative to each other.
    The static root stays at its offset with no rotation.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    sigma : float
        Standard deviation of the noise added to ``root_pos`` (on a static
        root, to each child's translation), in the skeleton's length unit —
        the same unit as the bone offsets, so it scales with the file
        rather than being absolute. There is no
        ``degrees=`` here because this is a length, not an angle.
        ``0`` is a no-op and draws nothing from ``rng``.
    rng : numpy.random.Generator or None
        Random generator for reproducibility.
    inplace : bool, optional
        If True, modify *bvh* and return None.

    Returns
    -------
    Bvh or None

    Raises
    ------
    ValueError
        If ``sigma`` is negative, or if the root is static and a child of
        it declares no position channels (a joint that declares rotation
        channels only, or an end site): that child cannot move with the
        others. The error names it, and an ``inplace=True`` call leaves
        *bvh* unchanged.

    See Also
    --------
    add_rotation_noise : The joint-angle counterpart.
    """
    moving = _moving_joints(bvh, "add_position_noise")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if rng is None:
        rng = np.random.default_rng()

    target = bvh._edit_target(inplace)
    if sigma > 0:
        positions = moving.positions(target)
        # One noise vector per frame, the same for every moving joint.
        noise = rng.normal(0.0, sigma, (len(positions), 3))
        target._set_motion(**moving.motion_at(target, positions + noise[:, None, :]))
    if inplace:
        return None
    return target


# =========================================================================
# 6.3  Speed Perturbation
# =========================================================================


def perturb_speed(bvh: Bvh, factor: float) -> Bvh:
    """Change motion speed by resampling.

    A *factor* of 2.0 makes the motion twice as fast (fewer frames);
    0.5 makes it half as fast (more frames).  Uses the existing
    :meth:`Bvh.resample` which performs quaternion SLERP for rotations.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    factor : float
        Speed multiplier (must be > 0).

    Returns
    -------
    Bvh
        New Bvh with an adjusted frame count and the **original**
        ``frame_time`` — the clip's duration changes, its playback rate
        does not.

    Notes
    -----
    This resamples: the motion is re-interpolated onto a new time grid
    (see :meth:`Bvh.resample`), so joint rotations pass through SLERP
    and the frame count changes. The alternative convention — scale
    ``frame_time`` by ``1 / factor`` and leave the samples untouched —
    is lossless and changes duration too, but yields a non-standard
    frame rate rather than a resampled clip. Use that directly when you
    want playback-rate change without interpolation.
    """
    if factor <= 0:
        raise ValueError(f"factor must be > 0, got {factor}")
    _require_rate(bvh.frame_time, "perturb_speed()")
    original_fps = 1.0 / bvh.frame_time
    # Resample to fewer/more frames, then restore original frame rate.
    # factor > 1 → faster → fewer frames; factor < 1 → slower → more frames.
    result = bvh.resample(original_fps / factor)
    result.frame_time = bvh.frame_time
    return result


def random_perturb_speed(
    bvh: Bvh,
    factor_range: tuple[float, float] = (0.8, 1.2),
    rng: np.random.Generator | None = None,
) -> Bvh:
    """Apply a random speed change sampled uniformly from *factor_range*.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    factor_range : tuple of (low, high)
        Range for the speed factor.
    rng : numpy.random.Generator or None
        Random generator for reproducibility.

    Returns
    -------
    Bvh
    """
    if rng is None:
        rng = np.random.default_rng()
    factor = float(rng.uniform(factor_range[0], factor_range[1]))
    return perturb_speed(bvh, factor)


# =========================================================================
# 6.6  Frame Dropout with Interpolation
# =========================================================================


@overload
def drop_frames(
    bvh: Bvh,
    drop_rate: float,
    *,
    rng: np.random.Generator | None = ...,
    inplace: Literal[True],
) -> None: ...
@overload
def drop_frames(
    bvh: Bvh,
    drop_rate: float,
    rng: np.random.Generator | None = ...,
    inplace: Literal[False] = ...,
) -> Bvh: ...
def drop_frames(
    bvh: Bvh,
    drop_rate: float,
    rng: np.random.Generator | None = None,
    inplace: bool = False,
) -> Bvh | None:
    """Replace randomly selected frames with SLERP-interpolated values.

    Dropped frames are filled by spherical linear interpolation
    (SLERP) of the nearest kept neighbours' quaternion rotations and
    linear interpolation of root positions.  The output has the **same**
    frame count as the input, and kept frames are preserved exactly
    (bit-for-bit) — only the dropped frames are re-synthesized.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    drop_rate : float
        Fraction of frames to drop, in ``[0, 1)``.  First and last
        frames are always kept.
    rng : numpy.random.Generator or None
        Random generator for reproducibility.
    inplace : bool, optional
        If True, modify *bvh* and return None.

    Returns
    -------
    Bvh or None
    """
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
    if rng is None:
        rng = np.random.default_rng()

    F = bvh.frame_count
    if F < 2 or drop_rate == 0.0:
        if inplace:
            return None
        return bvh.copy()

    # Build keep mask — always keep first and last
    keep_mask = rng.random(F) >= drop_rate
    keep_mask[0] = True
    keep_mask[F - 1] = True
    kept_indices = np.where(keep_mask)[0]
    drop_mask = ~keep_mask

    if not drop_mask.any():
        if inplace:
            return None
        return bvh.copy()

    # For every dropped frame, find left and right kept-neighbour indices.
    # searchsorted gives the insertion point in kept_indices.
    dropped = np.where(drop_mask)[0]
    ins = np.searchsorted(kept_indices, dropped, side="right")
    left_frames = kept_indices[ins - 1]  # (D,)
    right_frames = kept_indices[ins]  # (D,)
    alpha = (dropped - left_frames) / (right_frames - left_frames)  # (D,)

    # Only the dropped rows are replaced: kept frames never round-trip
    # through quaternions, so their values are untouched bit for bit.
    old_motion = bvh._motion()
    motion = {}
    for entry in bvh._MOTION_ARRAYS:
        array = old_motion[entry.name]
        if entry.interpolation == "linear":
            weight = alpha.reshape((-1,) + (1,) * (array.ndim - 1))
            between = array[left_frames] * (1.0 - weight) + array[right_frames] * weight
        elif entry.interpolation == "euler":
            between = bvh._slerp_angles(array, left_frames, right_frames, alpha)
        else:
            raise entry.unknown_interpolation("drop_frames()")
        motion[entry.name] = array.copy()
        motion[entry.name][drop_mask] = between

    target = bvh._edit_target(inplace)
    target._set_motion(**motion)
    if inplace:
        return None
    return target


# =========================================================================
# NumPy-level API — rotate_angles_vertical
# =========================================================================


def _resolve_vertical_pivot(
    pivot: str | npt.ArrayLike,
    root_pos: npt.NDArray[np.float64],
    up_idx: int,
) -> npt.NDArray[np.float64]:
    """Resolve a ``pivot=`` argument to a ground-plane point ``(3,)``.

    The up-axis component is dropped from every form, including an
    explicit point: a vertical rotation about any point on a vertical
    line is the same rotation, so the component carries no information —
    and zeroing it keeps heights bit-identical through the
    translate-rotate-translate round trip instead of subtracting and
    re-adding an offset.
    """
    if isinstance(pivot, str):
        if pivot == "origin":
            return np.zeros(3)
        if pivot != "root":
            raise ValueError(f"pivot must be 'origin', 'root', or a (3,) point, got {pivot!r}")
        if len(root_pos) == 0:
            raise ValueError("pivot='root' needs at least one frame to read the root position from")
        point = np.array(root_pos[0], dtype=np.float64)
    else:
        point = np.array(pivot, dtype=np.float64)
        if point.shape != (3,):
            raise ValueError(f"an explicit pivot must have shape (3,), got {point.shape}")

    point[up_idx] = 0.0
    return point


def rotate_angles_vertical(
    joint_angles: npt.NDArray[np.float64],
    root_pos: npt.NDArray[np.float64],
    angle: float,
    up_idx: int,
    root_order: str,
    degrees: bool = False,
    pivot: str | npt.ArrayLike = "origin",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Rotate motion around the vertical axis (NumPy-level).

    Only modifies ``root_pos`` and the root joint's Euler angles
    (index 0 in ``joint_angles``).  Non-root joints are in parent-local
    coordinates and are unaffected.

    Parameters
    ----------
    joint_angles : ndarray of shape (F, J, 3)
        Euler angles **in radians** (pybvh's internal convention).
    root_pos : ndarray of shape (F, 3)
        Root translation per frame.
    angle : float
        Rotation angle in radians (or degrees if ``degrees=True``).
    up_idx : int
        Index of the up axis (0=X, 1=Y, 2=Z).
    root_order : str
        Euler order of the root joint, e.g. ``'ZYX'``.
    degrees : bool, optional
        If True, interpret ``angle`` in degrees. Default False (radians).
    pivot : {"origin", "root"} or array-like of shape (3,), optional
        World-space point the motion turns about. ``"origin"`` (default)
        turns about the world origin, so a motion standing away from it
        sweeps through space along an arc; ``"root"`` turns about the
        first frame's root position, i.e. turn-in-place; an explicit
        ``(3,)`` point turns about a fixed landmark. Only the two
        horizontal components are read — every point on a vertical line
        spans the same rotation axis — so ``"root"`` is equivalently the
        first-frame root projected to the ground plane. The Bvh-level
        :func:`rotate_vertical` takes ``"anchor"``, the body anchor's
        point, in place of ``"root"``.

    Returns
    -------
    (new_joint_angles, new_root_pos)
        Copies with the rotation applied. Angles in radians.

    Notes
    -----
    The pivot only translates the root trajectory: rotating about ``p``
    is the same as ``root_pos - p`` → rotate about the origin →
    ``+ p``, and the root's world rotation is identical either way. So a
    pipeline that already centers its clips on the first-frame root gets
    turn-in-place from the default ``"origin"`` and needs no ``pivot=``.

    See Also
    --------
    rotate_vertical : Bvh-level wrapper that auto-detects ``up_idx``
        and ``root_order`` from the skeleton.

    Examples
    --------
    >>> from pybvh import read_bvh_file
    >>> bvh = read_bvh_file('bvh_data/bvh_test1.bvh')
    >>> angles = bvh.joint_angles          # (F, J, 3) radians
    >>> pos = bvh.root_pos                 # (F, 3)
    >>> up = {'x': 0, 'y': 1, 'z': 2}[bvh.world_up[1]]
    >>> order = ''.join(bvh.root.rot_channels)
    >>> new_angles, new_pos = rotate_angles_vertical(
    ...     angles, pos, np.pi / 2, up, order)
    """
    angle_rad = np.radians(angle) if degrees else angle
    pivot_point = _resolve_vertical_pivot(pivot, root_pos, up_idx)
    R_vert: npt.NDArray[np.float64] = rotations._elementary_rotmat(angle_rad, "XYZ"[up_idx])

    new_root_pos = (R_vert @ (root_pos - pivot_point).T).T + pivot_point

    new_angles = joint_angles.copy()
    R_root = rotations.euler_to_rotmat(joint_angles[:, 0], root_order)
    R_new = R_vert[np.newaxis] @ R_root
    new_angles[:, 0] = rotations.rotmat_to_euler(R_new, root_order)

    return new_angles, new_root_pos


# =========================================================================
# 6.2  Vertical Rotation
# =========================================================================


def _bvh_vertical_pivot(bvh: Bvh, pivot: str | npt.ArrayLike) -> str | npt.ArrayLike:
    """Resolve the ``pivot=`` of :func:`rotate_vertical` to one that
    :func:`rotate_angles_vertical` takes.

    ``"anchor"`` becomes the body anchor's world position at frame 0; the
    kernel drops its up component, as from every point. ``"origin"`` and
    an explicit point pass through, and the kernel checks the point's
    shape. The kernel's own ``"root"`` is not a pivot of the clip.
    """
    if not isinstance(pivot, str):
        return pivot
    if pivot == "origin":
        return pivot
    if pivot != "anchor":
        raise ValueError(f"pivot must be 'origin', 'anchor', or a (3,) point, got {pivot!r}")
    if bvh.frame_count == 0:
        raise ValueError(
            "pivot='anchor' needs at least one frame to read the body anchor's position from"
        )
    return bvh._body_anchor_positions()[0]


@overload
def rotate_vertical(
    bvh: Bvh,
    angle: float,
    *,
    world_up: str | None = ...,
    degrees: bool = ...,
    pivot: str | npt.ArrayLike = ...,
    inplace: Literal[True],
) -> None: ...
@overload
def rotate_vertical(
    bvh: Bvh,
    angle: float,
    world_up: str | None = ...,
    degrees: bool = ...,
    pivot: str | npt.ArrayLike = ...,
    inplace: Literal[False] = ...,
) -> Bvh: ...
def rotate_vertical(
    bvh: Bvh,
    angle: float,
    world_up: str | None = None,
    degrees: bool = False,
    pivot: str | npt.ArrayLike = "origin",
    inplace: bool = False,
) -> Bvh | None:
    """Rotate the entire motion around the vertical (up) axis.

    Only the root joint's world-space rotation and root position are
    modified.  Child joints are in parent-local coordinates and are
    unaffected.

    On a static root (``CHANNELS 0``), every tree below the root turns
    instead, as a root that moves turns: each child of the root takes the
    vertical turn before its own rotation, and its world position (the
    static root's offset plus its translation) turns about the pivot; its
    translation takes the turned position less the static root's offset.
    The static root stays at its offset with no rotation.

    The turn needs no body, except for ``pivot="anchor"``, but the guess of
    world up reads the body: on a clip with no body, give ``world_up=`` or
    set the clip's ``world_up``.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    angle : float
        Rotation angle in radians (positive = counter-clockwise
        when viewed from above). Pass ``degrees=True`` for degrees.
    world_up : str or None
        Signed axis string (e.g. ``'+y'``).  Auto-detected if None.
    degrees : bool, optional
        If True, interpret ``angle`` in degrees. Default False (radians).
    pivot : {"origin", "anchor"} or array-like of shape (3,), optional
        World-space point the motion turns about. Default ``"origin"``,
        the world origin: a character standing away from it sweeps
        through space along an arc rather than turning where it stands.
        ``"anchor"`` is that turn-in-place — it pivots about the
        :attr:`~pybvh.Bvh.body_anchor`'s position at the first frame,
        projected to the plane perpendicular to the up axis of the turn:
        under the clip's own world up, the point that
        ``node_positions(centered="first_ground")`` subtracts; with
        another ``world_up=``, the projection along that axis. On a clip
        whose body anchor is its root, that is the first frame's root
        position. An explicit ``(3,)`` point pivots about a fixed
        landmark (a dataset capture centre, a stage mark). Only the two
        horizontal components of a point are read: every point on a
        vertical line spans the same rotation axis, so the up-axis
        component is dropped and heights come through untouched.
    inplace : bool, optional
        If True, modify *bvh* and return None.

    Returns
    -------
    Bvh or None

    Raises
    ------
    ValueError
        If the root is static (``CHANNELS 0``) and a child of it declares
        no position channels (a joint that declares rotation channels
        only, or an end site): that child cannot move with the others. The
        error names it, and an ``inplace=True`` call leaves *bvh*
        unchanged. If ``pivot="anchor"`` and the clip has no frame, or no
        body (:attr:`~pybvh.Bvh.body_anchor` is ``None``); the error of
        the latter names the candidates.

    Notes
    -----
    The pivot moves only the root trajectory (on a static root, each child's
    translations) — the root's world rotation, and every child joint's
    parent-local angles, are identical for any pivot. Equivalently,
    ``pivot="anchor"`` is *center on the first-frame body anchor in the plane
    perpendicular to the up axis of the turn → rotate about the origin →
    un-center*: a pipeline that already centers its clips gets turn-in-place
    from the default and needs no ``pivot=`` at all.


    Randomized pivots are deliberately not offered here (unlike
    ``angle``, which has :func:`random_rotate_vertical`). A random pivot
    is a rotation composed with a translation, so it is already
    expressible as ``rotate_vertical`` + :func:`translate_root`, and
    which distribution to draw from is a pipeline's decision, not a
    motion's.
    """
    moving = _moving_joints(bvh, "rotate_vertical")
    # Read on the clip given, before the copy, whose cache of positions
    # it may reuse.
    kernel_pivot = _bvh_vertical_pivot(bvh, pivot)

    # Determine up axis — use the Bvh's world_up property so manual
    # overrides are respected.
    if world_up is None:
        axis_str = bvh.world_up
    else:
        axis_str = _validate_axis_string(world_up)
    up_idx, up_sign = _axis_index_sign(axis_str)
    # After the check of world_up, before the first write.
    target = bvh._edit_target(inplace)

    # Each moving joint turns as the kernel turns a root: its own column of
    # angles, in its own Euler order, and its world position. A loop, since
    # the kernel takes one Euler order and the children of a static root
    # may each declare their own; there are as many as the root has
    # children, a handful.
    angles = target._motion_on_skeleton()["joint_angles"].copy()
    positions = moving.positions(target)
    orders = target.fk_topology.euler_orders
    for k, column in enumerate(moving.angle_columns):
        turned, positions[:, k] = rotate_angles_vertical(
            angles[:, [column]],
            positions[:, k],
            angle * up_sign,
            up_idx,
            orders[column],
            degrees=degrees,
            pivot=kernel_pivot,
        )
        angles[:, column] = turned[:, 0]
    target._set_motion(joint_angles=angles, **moving.motion_at(target, positions))

    if inplace:
        return None
    return target


def random_rotate_vertical(
    bvh: Bvh,
    angle_range: tuple[float, float] = (-np.pi, np.pi),
    world_up: str | None = None,
    degrees: bool = False,
    pivot: str | npt.ArrayLike = "origin",
    rng: np.random.Generator | None = None,
) -> Bvh:
    """Rotate motion by a random angle around the vertical axis.

    Draws one angle and applies it with :func:`rotate_vertical`, so on a
    static root (``CHANNELS 0``) it turns every tree below the root by that
    angle, and raises as :func:`rotate_vertical` raises.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    angle_range : tuple of (low, high)
        Angle sampling range in radians (default full circle,
        ``(-π, π)``), or in degrees if ``degrees=True``.
    world_up : str or None
        Signed axis string.  Auto-detected if None.
    degrees : bool, optional
        If True, interpret ``angle_range`` in degrees. Default False
        (radians).
    pivot : {"origin", "anchor"} or array-like of shape (3,), optional
        World-space point to turn about, as in :func:`rotate_vertical`.
        Only the *angle* is random; the pivot is fixed for the call.
    rng : numpy.random.Generator or None
        Random generator for reproducibility.

    Returns
    -------
    Bvh
    """
    if rng is None:
        rng = np.random.default_rng()
    angle = float(rng.uniform(angle_range[0], angle_range[1]))
    return rotate_vertical(  # type: ignore[return-value]
        bvh, angle, world_up=world_up, degrees=degrees, pivot=pivot
    )


# =========================================================================
# NumPy-level API — mirror_angles
# =========================================================================


def mirror_angles(
    joint_angles: npt.NDArray[np.float64],
    root_pos: npt.NDArray[np.float64],
    lr_joint_pairs: list[tuple[int, int]],
    lateral_idx: int,
    rot_channels: Sequence[Sequence[str]],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Mirror joint angles and root position (NumPy-level).

    Performs the array-level operations of mirroring: negating the
    lateral component of ``root_pos``, swapping L/R joint angle columns,
    and negating Euler angle components whose rotation axis is not the
    lateral axis.

    This function does **not** modify skeleton offsets (bone geometry).
    For a complete mirror that also adjusts the skeleton, use the
    Bvh-level :func:`mirror` function.

    Parameters
    ----------
    joint_angles : ndarray of shape (F, J, 3)
        Euler angles **in radians** (pybvh's internal convention).
    root_pos : ndarray of shape (F, 3)
        Root translation per frame.
    lr_joint_pairs : list of (left_idx, right_idx)
        Index pairs into the joint axis of ``joint_angles``.
    lateral_idx : int
        Index of the lateral axis (0=X, 1=Y, 2=Z).
    rot_channels : sequence of sequences of str
        Per-joint Euler channel order, e.g. ``[('Z','Y','X'), ...]``
        (each joint's ``rot_channels``) or ``['ZYX', ...]``.
        Length must equal ``J``.

    Returns
    -------
    (new_joint_angles, new_root_pos)
        Copies with the mirroring applied.

    Notes
    -----
    **Each joint keeps its own Euler order.** The pair members of
    ``lr_joint_pairs`` may declare different channel orders (BVH permits
    it, and solver output sometimes does it); when they do, the swapped
    triple is re-expressed in the destination joint's order by way of a
    rotation matrix rather than copied across verbatim. The alternative
    would be to swap the orders along with the numbers, but that changes
    the skeleton definition and would make the mirror of a mirror
    lossless only by accident. The two agree whenever a pair already
    shares an order, which is the common case.

    Re-expressing a triple returns the canonical Euler solution for that
    order, so the output numbers of a mismatched pair need not match the
    input numbers even though the rotation is the same — compare
    rotations (or FK positions), not raw angles.

    See Also
    --------
    mirror : Bvh-level wrapper that also mirrors skeleton offsets and
        auto-detects ``lr_joint_pairs``, ``lateral_idx``, and
        ``rot_channels`` from the skeleton.

    Examples
    --------
    >>> from pybvh import read_bvh_file
    >>> bvh = read_bvh_file('bvh_data/bvh_test1.bvh')
    >>> angles = bvh.joint_angles
    >>> pos = bvh.root_pos
    >>> pairs = bvh.lr_pairs
    >>> lat_idx = {'x': 0, 'y': 1, 'z': 2}[bvh.left_at(frame=0)[1]]
    >>> channels = [n.rot_channels for n in bvh.nodes if not n.is_end_site()]
    >>> new_angles, new_pos = mirror_angles(
    ...     angles, pos, pairs, lat_idx, channels)
    """
    new_angles = joint_angles.copy()
    new_root_pos = root_pos.copy()

    # Negate root_pos lateral component
    new_root_pos[:, lateral_idx] *= -1

    # Negate Euler components whose rotation axis is NOT the lateral axis.
    # This MUST happen before the L/R swap so each joint's own Euler order
    # is used for the negation (not the swapped destination's order).
    lateral_upper = "XYZ"[lateral_idx]
    for j_idx, channels in enumerate(rot_channels):
        for ch_idx, ch in enumerate(channels):
            if ch != lateral_upper:
                new_angles[:, j_idx, ch_idx] *= -1

    # Swap L/R joint angle columns.  A raw column swap is only valid when
    # both joints of the pair read their three numbers under the same Euler
    # order; when the orders differ the triple must be re-expressed in its
    # destination joint's order, or the same numbers would be interpreted
    # as a different rotation and silently distort the mirror.
    for lj, rj in lr_joint_pairs:
        left_order = "".join(rot_channels[lj])
        right_order = "".join(rot_channels[rj])
        left_data = new_angles[:, lj].copy()
        right_data = new_angles[:, rj].copy()
        if left_order == right_order:
            new_angles[:, lj] = right_data
            new_angles[:, rj] = left_data
        else:
            new_angles[:, lj] = rotations.rotmat_to_euler(
                rotations.euler_to_rotmat(right_data, right_order), left_order
            )
            new_angles[:, rj] = rotations.rotmat_to_euler(
                rotations.euler_to_rotmat(left_data, left_order), right_order
            )

    return new_angles, new_root_pos


# =========================================================================
# 6.1  Left-Right Mirroring
# =========================================================================


@overload
def mirror(
    bvh: Bvh,
    *,
    lr_mapping: dict[str, str] | None = ...,
    lateral: str | None = ...,
    inplace: Literal[True],
) -> None: ...
@overload
def mirror(
    bvh: Bvh,
    lr_mapping: dict[str, str] | None = ...,
    lateral: str | None = ...,
    inplace: Literal[False] = ...,
) -> Bvh: ...
def mirror(
    bvh: Bvh,
    lr_mapping: dict[str, str] | None = None,
    lateral: str | None = None,
    inplace: bool = False,
) -> Bvh | None:
    """Mirror (reflect) the motion across the lateral plane.

    Swaps left/right joint data and negates the appropriate rotation
    and position components so that the skeleton appears as a mirror
    image. :attr:`~pybvh.bvh.Bvh.joint_translations` are mirrored as the
    offsets are: the lateral component negated, the columns of an L/R
    pair swapped.

    World up, set or guessed, is reflected with the frames. A mirror
    whose lateral axis is world up (``lateral='z'`` on a ``'+z'`` clip,
    or the automatic axis on a rest pose lying on its side) reverses it;
    a mirror along another axis keeps it. A set axis is your statement
    about which way is up in the frames, so it is reversed with them and
    stays set, rather than kept as written, which the mirrored frames
    would contradict. A guess is reversed
    without guessing again and without warning again. Every value
    measured along world up, :attr:`~pybvh.bvh.Bvh.floor_height` first,
    is then the mirrored clip's.

    A stated :attr:`~pybvh.bvh.Bvh.rest_up` and
    :attr:`~pybvh.bvh.Bvh.rest_forward` are reflected with the offsets and
    stay stated: a lateral axis along one of them reverses it, and an axis
    across both keeps them. The automatic axis, rest left, lies across rest
    up, and across a stated rest forward that the pairs agree with.

    Parameters
    ----------
    bvh : Bvh
        Input motion.
    lr_mapping : dict or None
        ``{"LeftArm": "RightArm", ...}``.  Defaults to
        :attr:`Bvh.lr_mapping` (auto-detected or user-set). A name pair
        whose names repeat (two figures named alike) binds its joints as
        :attr:`Bvh.lr_pairs <pybvh.bvh.Bvh.lr_pairs>` says; a joint that
        gets no pair there is not swapped.
    lateral : str or None
        Axis perpendicular to the mirror plane, e.g. ``'x'`` or
        ``'+x'`` (the sign is irrelevant for mirroring).
        **Auto-detected if None**, and the detection is usually the
        right thing to use: it reads the skeleton's own left, the
        left-minus-right rest-pose positions averaged over the L/R joint
        pairs with the :attr:`~pybvh.bvh.Bvh.rest_up` component removed,
        so it measures how *this* skeleton is actually built rather than
        assuming a convention, and never reads ``world_up``. Rest up is
        read as it would be with *lr_mapping* set on the clip: on a rig
        without a named up joint, from the legs among its pairs. Pass an
        explicit axis only to override that, or when the detection
        raises because the L/R offsets are degenerate (parallel to
        ``rest_up``, or zero).
    inplace : bool, optional
        If True, modify *bvh* and return None.
        With True, the skeleton is replaced, not edited: a node taken from
        ``bvh.nodes`` before the call keeps its old values.

    Returns
    -------
    Bvh or None

    Raises
    ------
    ValueError
        If no left/right pairs are available, if an explicitly
        passed ``lr_mapping`` names joints that don't exist, or if one
        joint of an L/R pair translates and the other does not.
    """
    # Mirroring reflects the body across its lateral plane, so it refuses a
    # clip with no body whatever its arguments: an explicit `lateral` skips
    # rest left, and pairs of one figure alone would find a body in
    # `_rest_left_of`, where the clip's own pairs find none.
    bvh._body_anchor_index()

    # --- Detect L/R pairs (first, so we can fail fast with a clear error) ---
    explicit_mapping = lr_mapping is not None
    if lr_mapping is None:
        lr_mapping = bvh.lr_mapping

    if not lr_mapping:
        raise ValueError(
            "No L/R joint pairs available for mirror(). The extended "
            "name heuristic did not recognize this skeleton's convention. "
            "Provide a mapping explicitly — either set `bvh.lr_mapping = "
            "{...}` after loading, or pass `lr_mapping=` at load time "
            "(`read_bvh_file(..., lr_mapping=...)`). If your skeleton is "
            "not bilaterally symmetric, mirroring does not apply."
        )

    # Bind the name pairs to nodes once, then map the joint pairs into
    # joint_angles index space (axis 1). An explicitly passed mapping is
    # resolved strictly so typos raise instead of producing silently
    # half-mirrored output; the cached `Bvh.lr_mapping` was already
    # validated on assignment.
    resolved = bvh._lr_node_pairs_of(lr_mapping)
    if explicit_mapping and resolved.unknown_names:
        raise ValueError(
            f"lr_mapping references unknown joint names: "
            f"{resolved.unknown_names}. Check against `bvh.joint_names`."
        )
    joints = [n for n in bvh.nodes if isinstance(n, BvhJoint)]
    lr_j_pairs = resolved.joint_space_pairs(bvh.fk_topology.joint_idx)

    # A pair swaps its translation columns, so both joints of a pair
    # translate or neither does: a one-sided pair has no column to swap
    # into, and dropping or inventing position channels changes the
    # skeleton's declaration.
    translation_column = {
        j_idx: column
        for column, j_idx in enumerate(
            j_idx for j_idx, joint in enumerate(joints) if _is_translating_joint(joint)
        )
    }
    for lj, rj in lr_j_pairs:
        if (lj in translation_column) != (rj in translation_column):
            translating, other = (lj, rj) if lj in translation_column else (rj, lj)
            raise ValueError(
                f"Cannot mirror the L/R pair {joints[lj].name!r} / {joints[rj].name!r}: "
                f"{joints[translating].name!r} declares position channels and "
                f"{joints[other].name!r} does not. Mirroring swaps the pair's "
                "translations, so both joints of a pair must translate or neither."
            )

    # --- Detect lateral axis ---
    # Mirror is a skeleton operation (swap L/R joints, negate the lateral
    # component), so it reflects along rest left: the skeleton's own
    # left, read from the rest pose against rest up and never against
    # world up (ADR 0004), for the pairs of the mapping above. Only the
    # axis letter is consumed; the sign doesn't matter
    # for mirroring (reflecting across the plane perpendicular to the
    # axis is the same operation whether the axis points left or right).
    if lateral is None:
        rest_left = bvh._rest_left_of(lr_mapping)
        if rest_left is None:
            raise ValueError(
                "Cannot infer lateral axis from L/R mapping: averaged "
                "left-to-right offsets are degenerate (parallel to the "
                "rest pose's up, rest_up, or zero). Pass `lateral=` explicitly."
            )
        lateral_char = rest_left[1]
    else:
        lateral_char = _validate_axis_string(lateral, allow_unsigned=True)[1]
    lateral_idx = _AXIS_CHAR_TO_IDX[lateral_char]

    # Node-index pairs for offset swapping (includes end sites).
    # Shared with `Bvh.node_lr_pairs` — one pairing, two policies on an
    # unpairable joint: the property drops its end sites, mirror refuses,
    # because swapping some of a joint's tips and not others produces a
    # skeleton that is wrong rather than incomplete.
    lr_node_pairs = resolved.node_pairs
    if resolved.end_site_mismatches:
        left_name, num_left, right_name, num_right = resolved.end_site_mismatches[0]
        raise ValueError(
            f"Cannot pair end sites for mirror(): joint "
            f"{left_name!r} has {num_left} end site(s) "
            f"but its L/R partner {right_name!r} has "
            f"{num_right}."
        )

    # After the checks above, before the first write: a refused edit
    # raises its own error, not the warning of a world-up guess.
    target = bvh._edit_target(inplace)

    # --- Steps 1, 4, 5: Mirror arrays via NumPy-level API ---
    rot_ch = [j.rot_channels for j in joints]
    motion = target._motion_on_skeleton()
    new_angles, new_root_pos = mirror_angles(
        motion["joint_angles"],
        target.root_pos,
        lr_j_pairs,
        lateral_idx,
        rot_ch,
    )
    # Translations are positions, as offsets are: the lateral component is
    # negated and the pairs swap their columns.
    new_translations = motion["joint_translations"].copy()
    new_translations[..., lateral_idx] *= -1
    for lj, rj in lr_j_pairs:
        if lj in translation_column:
            lc, rc = translation_column[lj], translation_column[rj]
            new_translations[:, [lc, rc]] = new_translations[:, [rc, lc]]
    target._set_motion(root_pos=new_root_pos, joint_angles=new_angles)

    # --- Step 2: Negate node offset lateral component for ALL nodes ---
    offsets = target._offsets()
    offsets[:, lateral_idx] *= -1

    # --- Step 3: Swap offsets for L/R paired nodes ---
    for li, ri in lr_node_pairs:
        offsets[[li, ri]] = offsets[[ri, li]]
    target._replace_offsets(offsets, translations=new_translations)

    # The frames are reflected along the lateral axis, so world up is too:
    # reversed when the lateral axis is world up, kept otherwise; and the
    # offsets are, so the stated rest up and rest forward are too. Last, so
    # that an edit refused above leaves them as they were.
    reflection = np.eye(3)
    reflection[lateral_idx, lateral_idx] = -1.0
    target._carry_rest_frame(reflection)
    target._carry_world_up(reflection)

    if inplace:
        return None
    return target


# =========================================================================
# 8.  Coordinate-frame reorientation
# =========================================================================


def _apply_similarity_to_joints(
    angles: npt.NDArray[np.float64],
    joints: list,
    R_left: npt.NDArray[np.float64] | None,
    R_right: npt.NDArray[np.float64],
    joint_indices=None,
) -> None:
    """Apply ``R_j' = R_left @ R_j @ R_right`` to selected joints, in place;
    ``R_j' = R_j @ R_right`` when *R_left* is ``None``.

    Uses the per-joint-order overload of ``euler_to_rotmat`` /
    ``rotmat_to_euler`` so both conversions vectorize across the
    selected joint axis in one call.
    """
    if joint_indices is None:
        joint_indices = list(range(len(joints)))
    else:
        joint_indices = list(joint_indices)
    if not joint_indices:
        return

    sel = np.asarray(joint_indices)
    per_joint = [_euler_order(joints[j]) for j in joint_indices]

    block = angles[:, sel]  # (F, G, 3)
    R_j = rotations.euler_to_rotmat(block, per_joint)  # (F, G, 3, 3)
    R_j_new = R_j @ R_right if R_left is None else R_left @ R_j @ R_right
    angles[:, sel] = rotations.rotmat_to_euler(R_j_new, per_joint)


def _reorient_rest(target: Bvh, R_fix: npt.NDArray[np.float64], moving: _MovingJoints) -> None:
    """Rotate rest-pose offsets and joint translations by ``R_fix``,
    compensating rotations in place.

    Shared core of :func:`reorient_rest_up` and
    :func:`reorient_rest_forward`.  FK positions are unchanged:
    each moving joint of *moving* absorbs the inverse
    (``R_m' = R_m @ R_fixᵀ``) and every other joint gets the
    similarity transform ``R_j' = R_fix @ R_j @ R_fixᵀ``.  ``root_pos``
    and ``world_up`` are not touched (the world frame is unchanged). On a
    static root (``CHANNELS 0``), the moving joints are its children: their
    translations stay, as ``root_pos`` stays, and so do the static root's
    offset and its zero rotation.
    """
    R_fix_inv = R_fix.T  # orthogonal → inverse = transpose

    # 1. Rotate all offsets, and the translations that stand in for them
    motion = target._motion_on_skeleton()
    offsets = target._offsets() @ R_fix.T
    translations = motion["joint_translations"] @ R_fix.T
    if moving.translation_columns is not None:
        # A static root and its children's translations place the top
        # joints in the world, as root_pos places a root that moves.
        assert moving.static_offset is not None  # set with translation_columns
        offsets[0] = moving.static_offset
        translations[:, moving.translation_columns] = motion["joint_translations"][
            :, moving.translation_columns
        ]
    target._replace_offsets(offsets, translations=translations)

    # 2. Compensate joint rotations so FK positions are unchanged
    joints = [n for n in target.nodes if not n.is_end_site()]
    angles_copy = motion["joint_angles"].copy()

    # Top joints: right-multiply by R_fix_inv only
    _apply_similarity_to_joints(
        angles_copy, joints, None, R_fix_inv, joint_indices=moving.angle_columns
    )

    # All other joints but a static root, whose row stays zero: full similarity
    first = 0 if moving.translation_columns is None else 1
    moving_set = set(moving.angle_columns.tolist())
    others = [j for j in range(first, len(joints)) if j not in moving_set]
    _apply_similarity_to_joints(angles_copy, joints, R_fix, R_fix_inv, joint_indices=others)

    target._set_motion(joint_angles=angles_copy)


@overload
def reorient_world_up(bvh: Bvh, new_up: str, *, inplace: Literal[True]) -> None: ...
@overload
def reorient_world_up(bvh: Bvh, new_up: str, inplace: Literal[False] = ...) -> Bvh: ...
def reorient_world_up(bvh: Bvh, new_up: str, inplace: bool = False) -> Bvh | None:
    """Change the world coordinate system's vertical axis.

    Applies a global rotation to the entire animation (root translation,
    skeleton offsets, joint translations, root joint rotations) so the world vertical axis
    changes from the current ``bvh.world_up`` to ``new_up``.  The character
    looks visually identical; only the coordinate system changes. A
    static root (``CHANNELS 0``) keeps its zero rotation: its offset and
    ``root_pos`` turn with the world.

    Restricted to axis-aligned rotations (multiples of 90 degrees) for
    lossless transformation. Many rotations carry the old up onto the
    new one; pybvh applies the smallest. Between two different axes that
    is the 90-degree turn about the axis perpendicular to both. Between
    the two signs of one axis (``'+y'`` to ``'-y'``) no smallest one
    exists, and pybvh turns 180 degrees about the next axis in the cycle
    X, Y, Z (``y`` flips about ``z``, ``z`` about ``x``, ``x`` about
    ``y``); the flip about the other horizontal axis differs from it by a
    half turn about the up axis, so the character would face the
    opposite way.

    Parameters
    ----------
    bvh : Bvh
        Input motion. Its current :attr:`~pybvh.bvh.Bvh.world_up`, set or
        inferred, is the axis rotated away from.
    new_up : str
        Target up axis, e.g. ``'+y'``.
    inplace : bool, optional
        If True, modify *bvh* and return None. Default False: return a
        reoriented copy.
        With True, the skeleton is replaced, not edited: a node taken from
        ``bvh.nodes`` before the call keeps its old values.

    Returns
    -------
    Bvh or None
        The reoriented copy, or None when ``inplace=True``. Its
        ``world_up`` is *new_up*, set as an override. The guessed axis
        turns with the frames, so assigning ``'auto'`` afterwards gives
        the axis the rotated frames show. A stated
        :attr:`~pybvh.bvh.Bvh.rest_up` and
        :attr:`~pybvh.bvh.Bvh.rest_forward` turn with the offsets and stay
        stated, so they stay true of the rotated rest pose.
    """
    old_up = _validate_axis_string(bvh.world_up)
    new_up = _validate_axis_string(new_up)

    target = bvh._edit_target(inplace)

    if old_up == new_up:
        return None if inplace else target

    R = rotations._axis_aligned_rotation(_axis_to_vector(old_up), _axis_to_vector(new_up))

    motion = target._motion_on_skeleton()

    # 1. Rotate root positions
    target._set_motion(root_pos=(R @ motion["root_pos"].T).T)

    # 2. Rotate all node offsets, and the translations that stand in for them
    target._replace_offsets(
        target._offsets() @ R.T, translations=motion["joint_translations"] @ R.T
    )

    # 3. Conjugate ALL joint rotations: R_j' = R @ R_j @ R^T
    #    This is the correct formula for a global scene rotation applied to
    #    the BVH hierarchy (both offsets and rotations change together).
    #    A static root's row stays zero: it does not rotate, and its
    #    offset, rotated in step 2, carries the world's turn.
    joints = [n for n in target.nodes if not n.is_end_site()]
    angles_copy = motion["joint_angles"].copy()
    first = 1 if target.root.is_static() else 0
    _apply_similarity_to_joints(
        angles_copy, joints, R, R.T, joint_indices=range(first, len(joints))
    )
    target._set_motion(joint_angles=angles_copy)

    # 4. Update metadata: world up and the stated rest frame turn with the
    #    frames and the offsets, last, so that an edit refused above leaves
    #    them as they were.
    target._carry_rest_frame(R)
    target._carry_world_up(R)
    target.world_up = new_up

    return None if inplace else target


def _required_rest_up(bvh: Bvh) -> str:
    """*bvh*'s rest up, for a rest reorientation, which cannot turn without it."""
    rest_up = bvh.rest_up
    if rest_up is None:
        raise ValueError(
            "Cannot infer the skeleton's rest-pose up axis: the rest "
            "pose is degenerate (all joint offsets are zero or there "
            "are too few joints)."
        )
    return rest_up


def _required_rest_forward(bvh: Bvh) -> str:
    """*bvh*'s rest forward, for a turn of it: refused when it is the house default.

    Read from the orientation report, not :attr:`~pybvh.bvh.Bvh.rest_forward`,
    so that a refused clip gets the error alone, not the default's warning
    before it. Which of the two causes holds is read from the pairs of the
    body: none, or pairs whose rest left reads ``None``.
    """
    report = bvh._forward_orientation()
    assert report.rest_forward is not None  # a clip with a body has one
    if report.rest_forward_source != "default":
        return report.rest_forward
    default_note = (
        f"so its rest forward {report.rest_forward!r} is only the arbitrary-but-stable "
        f"axis for rest up {report.rest_up!r}, and a turn from it would depend on that "
        f"choice"
    )
    if len(bvh._facing_lr_pairs()) == 0:
        raise ValueError(
            f"reorient_rest_forward cannot turn this clip: pybvh reads the direction "
            f"the rest pose faces from a left/right pair of joints in the body, and "
            f"finds none, {default_note}. Name one pair, for example "
            f'`bvh.lr_mapping = {{"LeftArm": "RightArm"}}`, with these names '
            f"replaced by a left and a right joint of this clip. On a skeleton with no "
            f"left and right joints, state the axis its rest pose faces, one "
            f"perpendicular to rest up {report.rest_up!r}, with `bvh.rest_forward = ...`, "
            f"or pass `rest_forward=` to read_bvh_file."
        )
    raise ValueError(
        f"reorient_rest_forward cannot turn this clip: the left/right pairs of its "
        f"body give no left once the part of their left-minus-right spread along "
        f"rest up {report.rest_up!r} is removed (it lies along rest up, or cancels), "
        f"{default_note}. Check `bvh.rest_up` (`reorient_rest_up` turns it), or name "
        f"other pairs with `bvh.lr_mapping`."
    )


@overload
def reorient_rest_up(bvh: Bvh, new_up: str, *, inplace: Literal[True]) -> None: ...
@overload
def reorient_rest_up(bvh: Bvh, new_up: str, inplace: Literal[False] = ...) -> Bvh: ...
def reorient_rest_up(bvh: Bvh, new_up: str, inplace: bool = False) -> Bvh | None:
    """Rotate the skeleton's rest-pose offsets so its own up (rest up) aligns
    with ``new_up``, compensating all joint rotations so that FK positions
    are unchanged. :attr:`~pybvh.bvh.Bvh.joint_translations` turn with the
    offsets.

    This fixes files where the rest pose and animation disagree on the up
    axis (e.g. rest pose authored in Y-up but animation plays in Z-up).
    After this call, the disagreement warning disappears.

    The world coordinate system is unchanged: ``root_pos`` and ``world_up``
    are NOT modified.

    The rotation is chosen as :func:`reorient_world_up` chooses it.
    A rest up you stated (``bvh.rest_up = ...``) is the one the turn
    starts from, and it turns with the rest pose: the result states
    ``new_up``, with the source ``"set"``. A rest forward you stated
    turns with the rest pose too, and stays stated.

    On a static root (``CHANNELS 0``), each child of the root takes the
    compensating rotation that a root that moves takes, and keeps its
    translation, as ``root_pos`` stays; its offset turns with the rest
    pose. The static root keeps its offset and its zero rotation, so the
    FK positions are unchanged here too.

    Parameters
    ----------
    bvh : Bvh
        Input motion. Its rest-pose up axis is the one
        :attr:`~pybvh.bvh.Bvh.rest_up` reports: stated, or read from the
        rest pose.
    new_up : str
        Target rest-pose up axis, e.g. ``'+y'``.
    inplace : bool, optional
        If True, modify *bvh* and return None. Default False: return a
        reoriented copy.
        With True, the skeleton is replaced, not edited: a node taken from
        ``bvh.nodes`` before the call keeps its old values.

    Returns
    -------
    Bvh or None
        The reoriented copy, or None when ``inplace=True``.

    Raises
    ------
    ValueError
        If the rest pose is degenerate (no up axis can be inferred), or
        the clip has no body (:attr:`~pybvh.Bvh.body_anchor` is ``None``),
        whose error names the candidates; or if the root is static and a
        child of it declares no position channels, naming it: its position
        is its offset, which turns with the rest pose.
    """
    moving = _moving_joints(bvh, "reorient_rest_up")
    current_rest_up = _required_rest_up(bvh)
    new_up = _validate_axis_string(new_up)

    target = bvh._edit_target(inplace)

    if current_rest_up == new_up:
        return None if inplace else target

    R = rotations._axis_aligned_rotation(_axis_to_vector(current_rest_up), _axis_to_vector(new_up))
    _reorient_rest(target, R, moving)
    # Last, once nothing can raise: a stated up turns onto new_up, and a
    # stated forward turns with the rest pose.
    target._carry_rest_frame(R)
    return None if inplace else target


@overload
def reorient_rest_forward(bvh: Bvh, new_forward: str, *, inplace: Literal[True]) -> None: ...
@overload
def reorient_rest_forward(bvh: Bvh, new_forward: str, inplace: Literal[False] = ...) -> Bvh: ...
def reorient_rest_forward(bvh: Bvh, new_forward: str, inplace: bool = False) -> Bvh | None:
    """Rotate the skeleton's rest-pose offsets so the character faces
    ``new_forward``, compensating all joint rotations so FK positions are
    unchanged. :attr:`~pybvh.bvh.Bvh.joint_translations` turn with the
    offsets.

    The rotation is about the rest pose's own up,
    :attr:`~pybvh.bvh.Bvh.rest_up`: the rest pose turns in its own frame,
    whatever :attr:`~pybvh.bvh.Bvh.world_up` is, so ``rest_up`` is the
    same afterwards and :attr:`~pybvh.bvh.Bvh.rest_forward` is
    ``new_forward``. ``new_forward`` must not be parallel to ``rest_up``.
    A rest forward you stated (``bvh.rest_forward = ...``) is the one the
    turn starts from, and it turns with the rest pose: the result states
    ``new_forward``, with the source ``"set"``.

    On a static root (``CHANNELS 0``), each child of the root takes the
    compensating rotation that a root that moves takes, and keeps its
    translation, as ``root_pos`` stays; its offset turns with the rest
    pose. The static root keeps its offset and its zero rotation, so the
    FK positions are unchanged here too.

    Parameters
    ----------
    bvh : Bvh
        Input motion. Its rest-pose forward and up are those
        :attr:`~pybvh.bvh.Bvh.rest_forward` and
        :attr:`~pybvh.bvh.Bvh.rest_up` report: stated, or read from the
        rest pose.
    new_forward : str
        Target rest-pose forward axis, e.g. ``'+y'`` or ``'-z'``.
    inplace : bool, optional
        If True, modify *bvh* and return None. Default False: return a
        reoriented copy.
        With True, the skeleton is replaced, not edited: a node taken from
        ``bvh.nodes`` before the call keeps its old values.

    Returns
    -------
    Bvh or None
        The reoriented copy, or None when ``inplace=True``.

    Raises
    ------
    ValueError
        If the rest pose is degenerate (no up axis can be inferred), the
        clip has no body (:attr:`~pybvh.Bvh.body_anchor` is ``None``),
        whose error names the candidates, or ``new_forward`` is parallel
        to ``rest_up``; or if the root is static and a child of it
        declares no position channels, naming it: its position is its
        offset, which turns with the rest pose.
    ValueError
        If ``rest_forward`` is the default
        (``orientation_report.rest_forward_source`` is ``"default"``),
        whatever ``new_forward`` is, even the default axis itself: a turn
        from it would depend on which axis the house picked. The error
        names its cause and its way out. Either the body holds no L/R
        pair (none found, ``lr_mapping`` is ``None``, or its pairs lie
        outside the body): name one pair in ``lr_mapping``; on a skeleton
        with no left and right joints, state its rest forward
        (``bvh.rest_forward = ...``). Or the
        pairs of the body give no rest left once the part of their spread
        along ``rest_up`` is removed (it lies along ``rest_up``, or
        cancels): check ``rest_up`` (``reorient_rest_up`` turns it), or
        name other pairs.
        This refusal comes after the errors above, and the clip is left
        unchanged.
    ValueError
        If the rest forward you stated conflicts with pybvh's reading
        (``orientation_report.rest_frame_conflict`` is not ``None``):
        the L/R pairs contradict it, or it lies along the rest up pybvh
        read. The message is that sentence. This refusal comes after
        the errors above too, and the clip is left unchanged.
    """
    new_forward = _validate_axis_string(new_forward)
    moving = _moving_joints(bvh, "reorient_rest_forward")
    rest_up = _required_rest_up(bvh)
    if rest_up[1] == new_forward[1]:
        raise ValueError(f"new_forward ({new_forward}) cannot be parallel to rest_up ({rest_up})")

    current_fwd = _required_rest_forward(bvh)

    target = bvh._edit_target(inplace)

    if current_fwd == new_forward:
        return None if inplace else target

    R = rotations._axis_aligned_rotation(
        _axis_to_vector(current_fwd), _axis_to_vector(new_forward), about=_axis_to_vector(rest_up)
    )
    _reorient_rest(target, R, moving)
    # Last, once nothing can raise: a stated forward turns with the rest
    # pose, onto new_forward.
    target._carry_rest_frame(R)
    return None if inplace else target
