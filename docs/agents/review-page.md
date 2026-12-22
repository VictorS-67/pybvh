# Review pages

The skill `review-page` makes a page from which a person decides between two or more options without reading the code. This page and `scripts/review_page/` are pybvh's part of it: what the skill must know of pybvh. The skill's own reference defines the files of a review that are named here: `examples.json`, `spec.json` with `truth_for`, `review.json` and `runs/`.

## The files

- `scripts/review_page/measure.py`: how to open a clip, what to give to an argument that has no default, the runs that the skill's probe cannot find itself (`render()` for each backend, the training path of pybvh-ml).
- `scripts/review_page/figures.py`, `figure.html`: how a clip and a path on the floor are drawn.

A change to a public name of `Bvh`, of `bvhplot.render` or of pybvh-ml may need a change in `measure.py`: search it for the name. Run the probe with `MPLBACKEND=Agg`, with pybvh-ml and pybvh-qualities on the path where you have them, since a change here reaches them.

## Examples worth showing

- `bvh_data/bvh_test1.bvh`: a person walks, each joint has a name of its own, and the hips are the top node. Take it as the ordinary clip, and write the failing ones from it.
- The same movement with another node above the hips, that stays still or moves on its own path.
- Two people in one file. The reader needs `world_up` for it, or most functions stop.
- Two joints that share a name.

`bvh_data/synthetic/` holds files with two figures (`two_figures_moving_root.bvh`, `two_figures_static_root.bvh`), with another node on top and with joints that also translate; its `README.md` says what each is for. The finished reviews in the skill's `examples/` hold scripts that write such files from the movement of `bvh_test1`.

A row of `examples.json` holds `id`, `file` (without `.bvh`) and, where needed, `world_up` and `anchor` (a joint name, or a node's number). Where a failing example has the same joints under other names, the row of the example that holds its **correct answer** also holds `names`: its own names to those of the failing one.

## What counts as correct

The same movement in a file without the cause of the fault gives the correct answer. Its node table may have another length, so name in `truth_for` the functions whose results can be compared. Compare a path on the floor without its height: `floor_height` reads every node, also one above the body.

## The figures

A run in `runs/<option>.json` holds `side` (the axis that goes across the page) and each example. A clip in it is `names`, `parent`, `end` (true for an end site) and `pos` (frames, nodes, three coordinates, the third one up). No option has the id `right`: it is the name of the correct result.

- **Another pose or movement.** An example holds the clips `before`, `after` and `right`, and `pairs`, the left and right joints that the code pairs. A step of `review.json` may name joints in `names`, or show the pairs with `pairs`.
- **A path on the floor.** The file holds `view`, the two axes of the picture. An example holds the clip `before`, `trail`, `right_trail`, `floor` (the outline of the ground), and `map` and `right_map`, pybvh's own picture from above as an image address. A step may name joints in `names`, give them other words in `labels`, and show a `trail`, `today` or `right`.

`still` in `review.json` is the frame that a picture that does not move shows; it is 14 when left out, and the last frame of a shorter clip. Choose one that shows the body from the front.
