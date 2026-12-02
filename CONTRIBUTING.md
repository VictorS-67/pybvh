# Contributing to pybvh

This page describes how changes reach `main`. It applies to the maintainer as much as to outside contributors: the workflow exists so that every change is reviewable on its own, gated by CI on its own, and revertable on its own.

## Setting up

Create the development environment, a `.venv` at the root of the checkout, with [uv](https://docs.astral.sh/uv/), and run the test suite before you start:

```bash
uv venv --python 3.10
uv pip install --python .venv -e ".[all-viz]" --group dev
.venv/bin/python -m pytest tests/ pybvh/ --doctest-modules -v
.venv/bin/pre-commit install
```

Python 3.10 is the oldest version pybvh supports. Each worktree gets its own `.venv` from the first two lines, so its tests run on its own code. `--python .venv` names that `.venv` as the target: without it, `uv pip install` installs into an environment that is active in the shell, such as another worktree's. These commands write no `uv.lock`; `uv run` and `uv sync` write one, and pybvh has not decided to commit one. Without uv, make the same `.venv` with `python3.10 -m venv .venv`, bring its pip to 25.1 or later with `.venv/bin/pip install -U pip` (a new `.venv` holds the pip its Python bundles, which can be older), and fill it with `.venv/bin/pip install -e ".[all-viz]" --group dev`.

The `dev` dependency group in `pyproject.toml` holds the tools for working on pybvh: pytest and what the tests import, ruff and mypy at the versions CI runs, and pre-commit. pip installs dependency groups from version 25.1 on.

The last line installs the git hooks once per clone: on every commit, ruff and ruff format run on the staged files and the message is checked against the rules under "Commits", the same checks CI runs on a pull request. The worktrees of a clone share its hooks, and the hook runs the pre-commit of the `.venv` that installed it, or, once that `.venv` is gone, whatever `pre-commit` is on the PATH, so run that line in the clone's main checkout, not in a worktree you will delete. The message check is gate-kit's: pre-commit installs it in an environment of its own, as it does ruff's hooks, so it does not depend on the `python3` of your PATH.

Run the tests as `python -m pytest` from the root of the checkout, not as bare `pytest`: it puts that directory first on the import path, so the tests import the checkout's own `pybvh` even when the environment that runs them has `pybvh` installed from another clone or worktree. `pybvh/ --doctest-modules` adds the examples in the docstrings to the suite; they read their clip from `bvh_data/`, so they too run from the root. While you work, run the tests each commit touches before committing it; run the full suite once on the finished branch.

The optional visualization backends (`pybvh[opencv]`, `pybvh[interactive]`, `pybvh[viewer]`) each unlock further tests; tests that need a backend you do not have are skipped, not failed.

## Branches and pull requests

Every change goes through a pull request into `main`. `main` is the next release in progress; it is protected, so nothing is pushed to it directly, including one-line fixes. A one-line fix does not get a pull request of its own: it goes, as its own commit, on the branch of an open pull request or the next one opened. That pull request's body mentions it, its labels and CHANGELOG entry cover it, and its review covers it.

- **One branch per change.** A branch holds one logical change: one feature, one fix, one refactor. A one-line fix riding along, as above, is the only exception. Name it by intent, for example `fix/world-up-warn-flag`, `deepen/scene`, `docs/tutorial-4`.
- **Branch from `main`, merge into `main`.** There is no long-lived development or release branch. Releases are marked by tags.
- **Stack dependent work, or sequence it.** When change B builds on change A, B either branches from `main` once A has merged, or is opened at once on A's branch as a stacked PR, so that B's review need not wait for A's merge. A stacked PR gets every check against its parent branch. A stack is merged from the bottom up: when A merges, its head branch is deleted (the repository does this automatically, see "Merging") and GitHub retargets B to `main`. Since `main` requires a branch to be up to date before merging, B is then rebased on `main` with `git rebase --onto origin/main <the last commit of A in B's history>`, whatever A's merge method, and its checks run again there. B's history holds A's commits as B branched from them; when `main` holds them under other hashes, as after a squash or after A was amended or rebased once B branched, a plain `git rebase origin/main` can replay the old ones, since it skips only a commit whose change landed unaltered.
- **Land a batch of related PRs through one integration PR.** When several related changes are ready at the same time, each keeps its own branch and PR and is reviewed there, and they reach `main` together, so that CI runs once over the combined tree and no reviewed branch is rebased after each of its siblings merges; two dependent changes are still stacked or sequenced as above. An integration branch from `main` merges each branch unchanged with `git merge --no-ff`, so its reviewed commits keep their hashes. A conflict between two branches is resolved once, in the merge commit that meets it, and that commit's message says how it was resolved. One integration PR carries every `Closes #N` of the batch and a Migration section if any of the merged PRs is breaking; its body and its review cover what is new in it: the conflict resolutions and any commit of its own. It is merged with a merge commit, and GitHub then marks each individual PR merged. If `main` moves before the integration PR merges, the integration branch is rebuilt rather than rebased, since a plain rebase would flatten its merges: keep the old tip, start again from the current `main`, merge the same reviewed branch heads with the same resolutions, replay the branch's own commits in order, check that `git diff <old-tip> <new-tip>` shows only what `main` brought in, and push with `--force-with-lease`.
- **Open the PR as a draft on the first push.** CI then runs on every push, and the PR description is where the notes live while the work is in progress. Mark it ready for review when the checklist below is done, which no branch is on its first push: its review and its checks come after.
- **Link the issue.** The PR body says `Closes #N` for the issue it resolves, so merging closes the issue.

Before marking a PR ready:

- the full suite passes locally on the finished branch: `.venv/bin/python -m pytest tests/ pybvh/ --doctest-modules -v`
- `CHANGELOG.md` has its entry (see below), unless the change is invisible to users
- docstrings name any convention the change chose (see "Name every convention choice" in `CODING_STANDARDS.md`)
- the branch is rebased on its current base, which is `main`, or its parent branch while the PR is stacked; an integration branch is built on the current `main`; a pull request that merges itself may instead carry the catch-up merges of `main` that the `merge-two-way` workflow adds (see "Keeping a branch current")
- the review described in "The review before ready" has ended, and its fixes are in
- the required checks have run green against the current base

For a pull request that merges itself (see "Merging"), marking it ready is the last step before the merge, so one whose review ended with a point still open stays a draft for the maintainer.

## The pull request body

The body follows `.github/PULL_REQUEST_TEMPLATE.md`, which GitHub prefills on a new PR. It is written for the reviewer, who decides from its first lines how much attention the PR needs, and it shows the shape of the change rather than describing it.

- **Why**: the problem, and what becomes possible once the change ships.
- **Review depth**: three lines that each open with a label, and one short list. The first label is the kind of change, which is also the PR's first label: `breaking` (a user of the previous release must change something, under the 0.x policy in `CHARTER.md`; it has its CHANGELOG rows and a Migration section), `behaviour-change` (valid input gives a different result, with no API change), `internal` (nothing a user can see) or `documentation`. The second is the blast radius, the PR's second label: `localized` (one module, and callers are unaffected) or `extensive` (several modules, or a consumer such as pybvh-ml must change). The third is the door, the PR's third label: `two-way` (a `git revert -m 1` of its merge undoes its effect) or `one-way` (it does not, as for a destructive action or a decision that is hard to reverse). "Needs your eyes on" lists the decisions taken while building that the reviewer should weigh, and the review's judgement calls, declined findings and the points it left open at its end, or says "None."
- **Change outline**: the shape of the change as the smallest views that show it, each next to one short sentence: an API diff-sketch, a data shape, pseudocode of an algorithm, a call tree, a shallow file tree, a Mermaid diagram. Not prose, not a file-by-file list.
- **Evidence**: before and after. For a fix, the issue's reproduction with its output on `main` and on the branch; for a feature, the test that failed and now passes; for a bvhplot change to what is drawn, an image or a link to the showcase, and for one that draws the same picture, the evidence of any other change. A claim that behaviour is preserved names the command or the test that shows it, so the reader can rerun it rather than trust it. Then the full-suite line.
- **Migration**: breaking changes only.

Test inventories, review rounds and per-commit detail belong in the commits and the issue, not in the body. Merge instructions, such as a stacking order or a merge method, go in one line after the "Needs your eyes on" list, not in it.

## The review before ready

Every PR is reviewed before it is marked ready, by someone who did not write it: a person, or an agent working in a fresh context that holds none of the author's working notes. The checks hold the mechanical rules; this review holds what they cannot, so that the maintainer receives a branch whose open questions are the points its body lists under "Needs your eyes on".

The reviewer reads the diff with the parent issue, `CODING_STANDARDS.md` and the PR body, and checks that:

- the change does what the issue asks, and the tests show it;
- the diff follows `CODING_STANDARDS.md`;
- the three labels match the diff, derived from the diff rather than taken from the body; for an integration PR, the first is the strongest kind among its PRs (`breaking`, then `behaviour-change`, `internal`, `documentation`), the second is `extensive` when any of them is, and the third is `one-way` when any of them is;
- every Evidence claim that behaviour is preserved names the command or test that shows it;
- "Needs your eyes on" holds points to weigh, not merge instructions.

The review above is round 1. Each finding is triaged by how realistic it is: a **regression** breaks something that worked, a **likely** defect is one realistic use will hit, a **theoretical** one needs a contrived input. The reviewer reports the findings and does not change the branch. The author commits the fix for each regression and likely defect, and a fix-check, a fresh review of the fixes alone (below), reads the result: the maintainer receives fixed code rather than review comments, and no reviewer reviews their own fix. A fix answers the fault its finding names, in every case it covers and in every place that states it, with the fewest words, and makes no other change; a choice it makes goes to "Needs your eyes on". A finding whose place is the PR body, its labels, a commit message or the author's account of a fix (below) never blocks, whatever its triage: the author corrects it, and no round checks the correction. A theoretical finding becomes a note on the issue, not a fix. A finding that is a judgement call rather than a defect goes to "Needs your eyes on". The author may decline a finding they disagree with, but not silently: the disagreement and its reason go to "Needs your eyes on".

Each round after round 1 is a fix-check. A fix-check reads three things: the findings of the round before, except those on the PR body, its labels, a commit message or the author's account of a fix; the author's account of each, the fix and where it is or why there is none, which the author writes for the fix-check rather than in the PR body; and the commits that fix them, as their list (`git log`) and their diff, so that a fix that only cuts commits again shows. It answers per finding `answered`, `unanswered: <why>`, `broke: <what>`, or `not fixed`, the answer for a finding that got no fix by the rules above (a theoretical one, a judgement call, or one the author declined with its reason under "Needs your eyes on"); a blocking finding that the fixes leave standing otherwise is `unanswered`. It adds a line `broke: <place> | <what>` for each break that no finding names. An `unanswered` or `broke` answer blocks, and so does such a line; `not fixed` does not. The author fixes what blocks as above. For the second fix-check, the findings of the round before are the first's `unanswered` and `broke` answers and its `broke:` lines, each carried as its original finding, or line, with what is still open.

A fix that does to prose (a comment, a docstring, a CHANGELOG row) exactly what its finding asks, and changes no code, no test and no rule text, needs no fix-check. Rule text is the prose that states a rule a contributor follows, wherever it stands: in this page, in the comments of a workflow, or in the instructions for contributors in `docs/tutorials.md`, for example.

The review ends at the first round that leaves nothing that blocks, at the first round whose fixes all need no fix-check, or at the second fix-check: what it leaves open gets no fix and goes to "Needs your eyes on", and the PR is marked ready once its checks pass (see the end of this section). A further round needs the maintainer's word, and is a fix-check unless the maintainer asks for another review.

Each finding also names its class, the kind of defect it is, so that it points at the rule it breaks: a finding is written as its triage word and its class, such as "likely, `weak-assertion`". Each class is a term with a proper meaning, and a finding takes the class whose meaning covers it, not the nearest one stretched to fit. The classes that open rules in `CODING_STANDARDS.md`, each rule stating what the work should be, are `tautological-test`, `weak-assertion`, `overspecified-test` and `test-gap` in "Tests"; `shallow-module`, `mysterious-name`, `inconsistent-naming`, `magic-literal`, `duplication`, `dead-code`, `speculative-generality` and `band-aid-fix` in "Code and API quality"; and `narrating-comment`, `unverified-claim` and `incomplete-documentation` in "Docs". Three sit outside those rules:

- `bug`: the work does the wrong thing, in a way its user can observe. A document read by the work's user (a caller reading the public docs, a contributor following this page) that would lead them to a wrong result or a wrong step is a bug, whatever class its wording would otherwise take. A statement addressed to the reviewer or the maintainer, such as a PR body's Evidence or a commit message, is `unverified-claim` or `incomplete-documentation`, never a bug on these grounds.
- `pr-hygiene`: the record around the change (its commits, the PR body and labels, the form or place of a CHANGELOG entry) breaks the rules on this page. Of these, only a finding on the PR body, its labels or a commit message never blocks (above).
- `other`: a finding no class covers.

The PR is marked ready once the review has ended, its fixes are in, and the required checks have run green against the current base, unless it merges itself and has a point still open (see "Branches and pull requests").

## Commits

Commits are **atomic**: each one is a single logical step, so it can be reverted or cherry-picked on its own, and it aims to leave the test suite green. The review does not run the suite at each commit: a squash or a merge commit, the two methods under "Merging", puts each pull request on the first-parent line of `main` as one commit whose checks ran green, and `git bisect --first-parent` bisects over that line. A refactor that touches five backends is five commits, not one; a fix and its test are one commit, not two.

Messages follow the pattern already in the history, `type(scope): subject`, with the subject at most 72 characters:

```
fix(bvhplot): set the camera before the box aspect, not after
refactor(bvhplot): Scene carries node names and rest coords
docs(changelog): record the publication-figures guide
```

Types in use: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `release`. The body, when there is one, explains *why*: the constraint, the bug's mechanism, the alternative that was rejected. The diff already says what.

A blank line separates the subject from the body, and a body paragraph is one line, not wrapped by hand; list items and indented blocks may follow one another. Commits carry no trailers such as `Co-Authored-By:`, and a `fixup!` or `squash!` commit is squashed before review. The commit message check of [gate-kit](https://github.com/VictorS-67/gate-kit) holds these rules, as the commit-msg hook and in CI over every commit a pull request adds, merge commits apart, both at the version that `.pre-commit-config.yaml` names. pybvh's own values, the subject's form and its limit, are in `.github/gate-kit.toml`.

A commit that only reformats code is listed in `.git-blame-ignore-revs`, so that `git blame` attributes each line to the change that wrote it. GitHub's blame view reads that file on its own; point your clone at it once with `git config blame.ignoreRevsFile .git-blame-ignore-revs`. The listed hash must be the one that lands on `main`, so a PR carrying such a commit is merged with a merge commit.

## Keeping a branch current

When `main` moves while your branch is open, rebase rather than merging `main` into the branch:

```bash
git fetch origin
git rebase origin/main
git push --force-with-lease
```

Rebasing keeps the branch a straight line of commits; merging `main` in leaves catch-up merge commits that carry no content. Rewriting is safe because only the author commits to a branch: a reviewer reports findings and never pushes to it. Use `--force-with-lease`, never bare `--force`: the lease refuses to overwrite a remote branch that moved since you last fetched. Never rebase commits that are already on `main`. A branch that an integration branch has merged is the exception to keeping current: it stays as it was reviewed, and the integration branch is rebuilt instead (see "Branches and pull requests").

A pull request that merges itself is the other exception: once it is ready, the `merge-two-way` workflow keeps it current by merging `main` into its branch (see "Merging"), and the catch-up merge commits stay. Each merge into `main` leaves every other open pull request behind, and a rebase of each by hand would hold the queue until its author came back. The workflow's merge is a push to the author's branch, so take it in before pushing to the branch again: `git pull --no-rebase` adds it to your local branch, after which a plain push goes through; or `git fetch origin`, check with `git log --oneline HEAD..origin/<branch>` that the branch gained only the workflow's merges, then `git rebase origin/main`, which drops them and keeps what they brought, and push with `--force-with-lease`. A fetch alone does not protect the branch: it moves the lease to the remote tip, and the next forced push overwrites whatever came in.

A stacked branch is kept current on its parent branch the same way, with `origin/<parent-branch>` in place of `origin/main`. If the parent was amended or rebased since your branch last took it, rebase with `git rebase --onto origin/<parent-branch> <the last commit of the parent in your branch's history>`, for the reason given under "Branches and pull requests".

## Merging

Choose the merge method per PR:

- **Squash** when the PR is small or its intermediate commits are not worth keeping. The squash commit's message is written like any other commit.
- **Merge commit** when the branch carries several atomic commits worth preserving for `git bisect` and `git blame`: the PR stays one unit on `main` (`git log --first-parent` shows one line per PR, one `git revert -m 1` undoes it) and the reviewed commits keep their hashes. An integration PR is always merged this way, so that every branch it carries reaches `main` with the hashes it was reviewed at. Rebase-and-merge only suits a PR of one to a few commits.

A pull request opened by the maintainer's machine account, `VictorS-67-bot`, merges itself when it is labelled `two-way` and `localized` and its kind is not `breaking`. Once it is ready and every required check is green on its head commit, the `merge-two-way` workflow merges it, with a merge commit. Before it merges, the workflow checks the labels again with `pr-hygiene`'s rules, and checks that the branch is not behind `main`. When such a pull request would merge but for being behind `main`, the workflow brings it up to date by merging `main` into its branch, and its checks run again; it does this for one pull request at a time, the oldest first, and not while another is up to date with its checks still running. Such a pull request still waits for the maintainer when it changes a file that states or implements the rules, a pytest, ruff or mypy setting, or the public namespace. `scripts/merge_two_way.py` lists those files. The maintainer merges every other pull request.

Delete the branch after merging. The repository is set to do this automatically.

## Issues and milestones

Planned work is tracked as GitHub issues, one per change, and grouped into a milestone per version (`v0.10.0`, ...). The milestone page is the release's scope: what is done, what is left. Bug reports from outside the lab are issues too. When a change is too large for one agent session, the maintainer's tooling splits it into local tickets that all commit to the change's branch; the issue and the PR stay one per change. See `docs/agents/issue-tracker.md` for those conventions.

## Releases

A release is its own PR: it bumps the version in `pyproject.toml`, dates the CHANGELOG section, updates `CITATION.cff` and the README citation, and nothing else. `tests/test_release_metadata.py` checks that these agree. Because it changes the version, the release PR is the one whose `test-backends` check installs every visualization backend and runs the full suite against them, which takes minutes, so on any other PR that check passes at once. After the PR merges, the tag is created on `main` and the publish workflow uploads to PyPI.

## The CHANGELOG

`CHANGELOG.md` follows Keep a Changelog and shows only the *net* change per version: each entry describes the migration from the previous shipped release to this one. While a version is unreleased its section is rewritten in place as the code evolves, not appended to: if something added during the version is renamed, revised or removed before shipping, the CHANGELOG shows only the final state. "Previously" in an entry always means the last shipped release; when unsure what that release did, read it with `git show v<prev>:<path>`. Shipped sections are never edited: each describes the code as it was when it shipped.

## The README

`README.md` is pybvh's page on PyPI as well as on GitHub, the first page a prospective user reads. Write it as the page of a maintained library, not of a personal project.
