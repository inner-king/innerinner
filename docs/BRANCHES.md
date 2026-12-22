# Branch map

`main` is the only branch on `origin`. The project ended in December 2026, and on 2026-12-22 the last working branches were retired; everything they held is in `main`.

| Retired on 2026-12-22 | What it held | Tag |
| --- | --- | --- |
| `integration` | The development branch, default until that day | `archive/integration` |
| `research4/food-cutting` | Vegetable and food cutting scenes | `archive/research4/food-cutting` |
| `research4/gs-synth-dataset` | Synthetic cutting video in the 3DGS kitchen | `archive/research4/gs-synth-dataset` |
| `research/gs-food-render` | Cut food drawn with Gaussians | `archive/research/gs-food-render` |

Documents and code comments that name one of these branches with a commit still resolve: the commits are part of `main`.
Older branches were retired the same way on 2026-11-01 and 2026-12-10.

## Getting an old branch back

```bash
git fetch origin --tags
git tag -l 'archive/*'                       # the retired branches, by name
git switch -c <name> archive/<name>          # a local branch at the old tip
```

## How to refresh the list

Run from a clone or worktree; this only reads from `origin`.

```bash
git fetch origin --prune --tags
git ls-remote --heads origin | sed 's#.*refs/heads/##'
git ls-remote --tags origin | sed 's#.*refs/tags/##' | grep -v '\^{}' | grep -E '^(release|archive)/' | sort | tail -n 20
```

## Where results go

Code, pre-registered rules and a one-page result per experiment go to GitHub (`docs/RESULTS.md` lists them). Demonstration datasets and trained checkpoints go to Hugging Face, and the raw experiment records go to a third Hugging Face repository (see `docs/ARCHIVE.md`). See `docs/RESULTS.md` for the links of each experiment.
