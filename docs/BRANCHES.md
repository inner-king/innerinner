# Branch map

Where work lives on `origin`, and how it moves. Refreshed on 2026-12-10, when the old topic branches were retired.

## Flow

```
feature branch  <role>/<topic>  --review + tests-->  integration  --reference points-->  main  +  release/<date> tag
```

- `integration` is the default branch and where development happens.
- Work starts on a feature branch named `<role>/<topic>` (for example `coder/food-presets`). When it is reviewed, tested and merged into `integration`, the branch is deleted.
- `main` is moved only at a reference point (a presentation, a submission): it is set to the `integration` commit of that day, and the commit gets a tag `release/<date>`.
- A retired branch is not lost: before it was deleted, the same commit got a tag `archive/<name>`.

## Branches on `origin`

| Branch | What it holds |
| --- | --- |
| `integration` | Default branch. Development; everything that has been reviewed and tested. |
| `main` | The latest reference point (see the `release/*` tags). |
| `research4/food-cutting` | Work in progress of a team member (vegetable and food cutting scenes). Not touched by the code team. |

Everything else was archived on 2026-12-10 and removed as a branch.

## Getting an old branch back

```bash
git fetch origin --tags
git tag -l 'archive/*'                       # the retired branches, by name
git switch -c <name> archive/<name>          # a local branch at the old tip
```

The earlier retirement (2026-11-01) used the same `archive/<name>` scheme.

## How to refresh the list

Run from a clone or worktree; this only reads from `origin`.

```bash
git fetch origin --prune --tags
git ls-remote --heads origin | sed 's#.*refs/heads/##'
git ls-remote --tags origin | sed 's#.*refs/tags/##' | grep -v '\^{}' | grep -E '^(release|archive)/' | sort | tail -n 20
```

## Where results go

Code, pre-registered rules and a one-page result per experiment go to GitHub (`docs/RESULTS.md` lists them). Demonstration datasets and trained checkpoints go to Hugging Face, and videos, evaluation records and raw demonstrations go to the team Drive. See `docs/RESULTS.md` for the links of each experiment.
