Closes #

## Why

<!-- The problem, and what becomes possible once this ships. -->

## Review depth

**breaking | behaviour-change | internal | documentation.** <!-- Keep one; it is the PR's first label. Then one sentence on what a user sees. A breaking change names its CHANGELOG rows. -->

**localized | extensive.** <!-- Keep one; it is the PR's second label. Then the public names touched, whether the file round trip is involved, and which consumer must change. -->

**two-way | one-way.** <!-- Keep one; it is the PR's third label. Then what a revert of the merge undoes, or for a one-way PR, what it does not undo. -->

**Needs your eyes on:**
- <!-- The decisions taken while building: a choice between defensible options, a deliberate omission, a surprise. The review's judgement calls, declined findings and the points it left open at its end. Or "None." Merge instructions go in one line after this list, not in it. -->

## Change outline

<!-- The smallest views that show the shape of the change, each next to one short sentence, ordered to tell the story: an API diff-sketch, a data shape, pseudocode of an algorithm, a call tree, a shallow file tree, a Mermaid diagram. Not prose, not a file-by-file list. -->

## Evidence

<!-- Before and after. A fix: the issue's reproduction, with its output on main and on this branch. A feature: the test that failed and now passes, as pseudocode. A bvhplot change to what is drawn: an image, or a link to the showcase; one that draws the same picture: the evidence above. A claim that behaviour is preserved names the command or test that shows it. Then the full-suite line. -->

## Migration

<!-- Breaking changes only: what a user of the previous release changes, in one paragraph. Delete this section otherwise. -->
