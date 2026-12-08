# CI status

Observed from this machine with `gh run view`. Several runs have been started on the feature branch;
the first one failed and its failure is kept below because it found a real bug.

## Latest run — success

| Field | Value |
| --- | --- |
| Workflow | `Tests` (`.github/workflows/tests.yml`) |
| Run id | `47712174466` |
| Event | `pull_request` (PR #1) |
| Branch | `feature/student-performance-mlops` |
| Commit | `25958bc` — axe-core accessibility audit, its fixes and ledger row 54 |
| Started / finished | 2026-12-06 22:46:58Z → 22:50:29Z (3 min 31 s) |
| Conclusion | **success** |

## Earlier runs — success

`47708843962` (frontend design-system restyle, `571095f`) and
`47697584623` — details below for the second.

| Field | Value |
| --- | --- |
| Commit | the bundle-newline fix (`079fac5`) and everything before it |
| Started / finished | 2026-12-06 20:25:48Z → 20:31:54Z (6 min 6 s) |
| Conclusion | **success** |

### `Unit, integration and API tests` — success

Every step passed:

1. checkout, Python setup, dependency install;
2. **Restore the approved dataset with DVC** (`dvc pull` from the committed local remote);
3. byte-compile the package;
4. `python -m student_performance.cli validate` against the restored dataset;
5. `python -m pytest` — the same suite that passes locally;
6. **Verify release bundle and 65-row ledger** (`python -m student_performance.cli verify`), which
   recomputes the manifest checksums of `models/v2.0.0-full-release` and checks that every ledger
   row's evidence file exists.

### `Container build (API)` — success

`docker build -f Dockerfile.api` completed on the runner. This is a build, not a run: no container
was started and no request was served from it. The local `docker compose up` remains **not
executed** because the Docker engine on this machine was not running (`HTTP 500` on `/_ping`).

## First run — failure (kept for the record)

| Field | Value |
| --- | --- |
| Run id | `47696157867` |
| Conclusion | failure in 2 min 16 s |

`tests/test_predictor.py` failed with `checksum mismatch for imputer.json`. The cause was real:
Python's text mode translated `\n` to `\r\n` when the bundle was written on Windows, so the
manifest hashed bytes that a Linux checkout could never reproduce. The fix writes bundle JSON with
`newline="\n"`, marks `models/**` as binary in `.gitattributes`, and recomputes the committed
manifest over the normalised bytes. The bundle now verifies in a fresh clone with
`core.autocrlf=false`, and CI passes.

## Not observed

* The `Benchmark` workflow (`.github/workflows/benchmark.yml`) is `workflow_dispatch` only and has
  not been triggered; the release evidence in this branch came from the local full run.
* No branch protection, required reviews or status-check enforcement was configured, so a green run
  here is evidence, not a gate.
