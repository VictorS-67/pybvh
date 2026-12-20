# The user states the rest frame, and a fact the user set is never overruled by one pybvh reads

ADR 0004 reads the skeleton's own frame from the rest pose alone. Rest up comes from a named head, neck, chest or spine joint, else from the legs, else from the axis of largest spread. Rest forward is rest left × rest up, with rest left read from the L/R pairs; without a usable pair it is a house default. On a body whose joint names pybvh does not recognise, naming one pair in `lr_mapping` gives rest forward, `mirror`'s axis and the per-frame facing at once. A skeleton with no left and right joints (a hand alone, a prop, a gizmo) has no pair to name, and since #234 `reorient_rest_forward` and `harmonize(target_rest_forward=)` refuse a default rest forward. So the rest pose of such a skeleton cannot be turned. In the rig zoo (136 files, 33 sources), 3 rigs have a default rest forward: MocapNET's axis gizmo and two hands alone. All three read rest up from the largest spread, the weakest reading. On the left hand, rest up is `+x`, along the fingers, the axis a user may well call forward. Which way such a skeleton faces is a convention the user knows and pybvh cannot measure. This record says how the user states it. Issue #237 implements it.

## Decision

**1. The principle.** A fact the user set is never overruled by one pybvh reads. A set world up, a set L/R mapping and a set body anchor already win over pybvh's reading, but no text stated the rule. Where pybvh cannot honour a fact the user set without overruling it or giving a wrong result, it refuses the clip at use, as it refuses a clip with no body (ADR 0011).

**2. Two settings.** `bvh.rest_up` and `bvh.rest_forward` become settable. Each takes a signed axis string, validated as `world_up`'s is, or `None` or `"auto"` to return to pybvh's reading. `read_bvh_file`, `read_bvh_directory`, `Bvh(...)` and `Bvh.from_file` take `rest_up=` and `rest_forward=`, default `"auto"`, wherever they take `world_up=`. That is the one-line form: `read_bvh_file(path, rest_up="+z", rest_forward="+x")`. A stated axis is the axis, and the report gives it the source `"set"`: `rest_up_source` gains `"set"` beside `"named_joint"`, `"leg_pair"` and `"largest_spread"`, and `rest_forward_source` gains `"set"` beside `"lr_geometry"` and `"default"`. The rest pose is not read for a stated axis.

A stated rest up is read wherever rest up is read: rest left is measured against it, so `mirror`'s automatic axis and a measured rest forward follow it, and the world-up guess that falls back to rest up reads it, still labelled `"rest_up"`. A stated rest forward is what `reorient_rest_forward` and `harmonize(target_rest_forward=)` turn from, and the clip they return states their target. With `reference=`, `harmonize` turns from the reference's statement, since its retarget stage gives each clip the stated axes of `reference`.

Two stated axes along one another, either sign, raise `ValueError` at the second assignment. Each setter reads only the other stated axis, never pybvh's reading, so the two setters are order-free.

`rest_left` in the report stays the left the pairs measure, `None` without one. `has_lr_geometry` is `rest_left is not None`, its documented meaning: whether the pairs give a left. With a stated rest forward, it no longer equals `rest_forward_source == "lr_geometry"`.

**3. The conflicts, refused at use.** A stated rest forward conflicts in two cases:

1. The L/R pairs give a rest left, and rest left × rest up differs from the stated axis, by axis or by sign. The fixes are to correct `lr_mapping`, or to return `rest_forward` to `None`.
2. The stated axis lies along a rest up that pybvh read, not one the user stated. The fix is to state `rest_up` as well.

When both hold, the second is reported. A stated rest forward cannot conflict with a stated rest up except by lying along it, which the second assignment refuses. A stated rest up cannot conflict with the pairs, since rest left is measured with its rest-up part removed.

`orientation_report.rest_frame_conflict` is `None`, or the sentence that the refused operations raise, naming both axes and the fixes. The report computes it and never raises. Every operation that reads rest forward, rest left or the facing raises `ValueError` with that sentence, after the check for a body: `rest_forward`, `rest_forward_axis`, `forward_at`, `left_at`, `facing_frame`, `root_trajectory`, `mirror` with its automatic lateral axis, `reorient_rest_forward`, `harmonize(target_rest_forward=)`, and drawing, whose camera reads the facing. `orientation_report`, `rest_up`, `world_up`, `has_lr_geometry`, `mirror(lateral=...)` and `reorient_rest_up` answer as on any clip. `mirror` with its automatic axis refuses the clip's own conflict whatever `lr_mapping=` it is given, and also a stated rest forward that the pairs of a given `lr_mapping=` contradict, since it reflects across the plane of those pairs. That refusal is of the call, not of the clip: the report holds no conflict, and its sentence names the given `lr_mapping=` and the fixes of the call (correct the given `lr_mapping=`, pass `lateral=`, or return `rest_forward` to `None`).

**4. A stated rest forward counts as measured.** Wherever ADR 0004 asks for a measured rest forward, a stated one serves. The heading stage of the facing chain (ADR 0004, decision 2) runs on it, on a clip with no L/R pairs too: there every row takes the heading, with `valid = False`, and the house default only where the heading cannot be read. `root_trajectory` builds its heading on it without the default warning. The rest-forward default warning fires only on a default. The facing warning that names the skeleton fires only on a skeleton with no L/R pairs and a default rest forward; with a stated rest forward, a row that falls to the house default gets the warning that names the rows.

**5. The lifecycle (ADR 0003).** The stated rest up and the stated rest forward are two of the user's settings. Two events are added: *the stated rest up changed* and *the stated rest forward changed*. Both clear the orientation report. Stating rest up, or returning it to pybvh's reading, also clears a world up the clip guessed itself and the scene ground, as setting the L/R mapping does: a guess that fell back to rest up reads the stated axis, a guess from the first frame comes out the same and does not warn again, and an inherited guess and a set world up stay. Stating rest forward does not touch world up.

**6. The carrying, written once.** One private step maps both stated axes by the axis-aligned orthogonal map that an edit applies to the offsets, and the axes stay stated. It runs after every check that can raise, so a refused edit leaves them as they were. It clears the report only and keeps world up, guessed or set, since an edit of the rest pose does not move the world. It serves four edits:

| Edit | Stated rest up | Stated rest forward |
|---|---|---|
| `reorient_rest_up(new_up)` | becomes `new_up` | turns with the rest pose |
| `reorient_rest_forward(new_forward)` | stays (the turn is about rest up) | becomes `new_forward` |
| `reorient_world_up` | turns with the offsets | turns with the offsets |
| `mirror` | reflected along the lateral axis: reversed only when that axis lies along it | the same |

The automatic lateral axis, rest left, lies across rest up and across a stated rest forward that the pairs agree with, so it keeps both. `scale` keeps them, since it takes positive factors only (#136). Every derived clip keeps them, as it keeps a set world up: a copy, a slice, `a + b` from `a`, `resample`, a transformed clip, a pickle, `extract_joints` and `copy(nodes=)`. `retarget(new_skeleton)` gives its result the stated axes of `new_skeleton`, or none. The BVH format has no field for them, so writing a file loses them, as it loses a set world up.

## Why

**The user knows a convention that pybvh cannot measure.** On a skeleton with no left and right joints, no reading of the rest pose says which way is forward. A stated axis is the one way that serves every such skeleton: a hand alone, a prop, a gizmo. On the three zoo rigs, rest up comes from the largest spread, the weakest reading, and on the hands it runs along the fingers. If a computed rest up could overrule a stated forward, the user would have no statement to make, so rest up can be stated too.

**Neither side of a conflict can win.** Rest left is tied to rest forward: left = up × forward. `mirror` swaps the L/R pairs, so it reflects across the plane between them, and the per-frame facing reads the pairs. If a stated forward won over the pairs in `rest_forward` alone, pybvh's reading would still win in `mirror` and in the facing, and the clip would face one way and mirror across another. If the pairs won, the user's statement would be overruled. So the clip is refused, and the error says how to remove the conflict.

**At use, as a clip with no body.** One check in the report covers every path to rest forward, rest left and the facing, and an `lr_mapping` set after `rest_forward` too. The one exception is `mirror` with a given `lr_mapping=`: its pairs are not the clip's, so `mirror` checks them itself and the report does not record that refusal. A check at the assignment against pybvh's reading would make the order of the two setters matter: on the hand, stating forward `+x` before rest up `+z` would raise at the first line. The report records the conflict without raising, so a user can read what is wrong before anything fails.

**A stated forward is a fact of the clip.** ADR 0004 withholds the heading from a defaulted rest forward because the heading of a guess measures nothing. A stated axis is not a guess. It is the user's statement of where the rest pose faces, and the body anchor's world rotation carries it into the world as it carries a measured one.

**A guess must not stay on a rest up the user replaced.** A world up that fell back to rest up was read from pybvh's rest up. Kept after the user states rest up, it would rest on the reading the statement replaced. This is the reason ADR 0004 gives for guessing again when the L/R mapping is set.

**A statement about the rest pose moves with the rest pose.** An edit that turns or reflects the offsets changes which axis of the file the skeleton's up and forward lie along. Mapping the stated axes by the same map keeps the statement true of the new rest pose. The targets fall out of the map: `reorient_rest_up`'s rotation sends the old rest up to its target, and `reorient_rest_forward`'s, about rest up, keeps rest up and sends the old forward to its target. `retarget` replaces the rest pose with `new_skeleton`'s, but for the nodes without a match, which keep their offsets (`strict=False`), so the statements of the source no longer describe it.

## How it sits with ADRs 0003 and 0004

**ADR 0004, decisions 1 to 3, are amended.** Decision 1: rest up and rest forward are read from the rest pose unless the user states them. Rest left stays read from the pairs, against the rest up in effect. Decision 2: the heading stage runs on a measured or a stated rest forward, also on a clip with no L/R pairs. Decision 3: both sources gain `"set"`, the report gains `rest_frame_conflict`, `has_lr_geometry` is `rest_left is not None`, and the facing warning that names the skeleton fires only with a default rest forward. The two frames stand: a stated axis is a fact of the skeleton's own frame, and no computation combines it with world up.

**ADR 0003's user settings gain a stated rest up and a stated rest forward**, with two events:

| Derived value | Computed from | Cleared by |
| --- | --- | --- |
| orientation report (ADR 0004) | as before, and the stated rest up and rest forward | as before, and stated rest up changed, stated rest forward changed |
| guessed world up, a guess of the clip's own | as before, and the stated rest up when the guess falls back to rest up | as before, and stated rest up changed |
| scene ground | as before | as before, and stated rest up changed |

An inherited world up stays when rest up is stated, as it stays when the L/R mapping is set. pybvh's own edits that carry the stated axes clear the report only.

## Considered options

- **A front joint as the source of rest forward**: rejected. It needs a joint in front of the body and off rest up. On a hand, rest up runs along the fingers.
- **Neither a stated axis nor a front joint**: rejected. The three zoo rigs with a default rest forward stay blocked.
- **The stated axis wins over the pairs and warns**: rejected. `mirror` and the per-frame facing still read the pairs, so pybvh's reading would win there.
- **Setting aside the axis that conflicts**: rejected. Setting aside the stated axis is pybvh's reading overruling the user. The pairs' left cannot be set aside while `mirror` reflects across the plane of the pairs and the facing reads them.
- **Refusing a conflict at each assignment**: rejected. The setters would depend on their order, and an `lr_mapping` set later would escape the check. The assignment refuses only two stated axes along one another, which needs no reading of the rest pose.
- **A tuple, `bvh.rest_frame = ("+z", "+x")`**: rejected. Both members are axis strings, so a swapped pair is valid and silently means something else.
- **A combined method, `set_rest_frame(up=, forward=)`**: rejected. With order-free setters it is a wrapper that adds nothing (`CODING_STANDARDS.md`, shallow-module), and every public attribute is a property whose setter validates.

## Consequences

The change is additive. With nothing stated, every value is what it was, every operation raises and warns where it did, and `has_lr_geometry` gives what it gave, but for one fix of an older fault. An in-place edit on a clip whose world-up guess was pending (after an `lr_mapping`, `body_anchor` or `rest_up` assignment) could make the guess after the edit, from the edited clip. It now makes the guess before it writes, as a copy does, so the world up it gives can change, and the guess's warning comes in the edit. The fix keeps ADR 0003's promise that an edit keeps world up. The messages of the rest-forward default warning and of `reorient_rest_forward`'s refusal of a default (#234) now also name `bvh.rest_forward = ...` for a skeleton with no left and right joints. The new refusals arise only from a stated axis. A stated rest frame does not give a clip a body: a clip with no body refuses the same operations as before, first. Rest left cannot be stated: it follows from rest up and rest forward, or it is measured from the pairs. Writing a clip loses its stated axes, and the user states them again after reading the file back. On a body, the docs point to `lr_mapping` first, since one pair also gives `mirror` its axis and the measured per-frame facing, which a stated rest forward does not. The CHANGELOG of v0.10.0 lists the addition.
