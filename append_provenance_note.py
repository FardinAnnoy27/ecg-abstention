"""Append final provenance, chronology, and remote-push disclosure note
to docs/amendments.md without altering earlier pre-registered blocks or hashes.
"""
from pathlib import Path

AMEND_FILE = Path("docs/amendments.md")
MARKER = "## Provenance and chronology note"

NOTE = """
## Provenance and chronology note (recorded 2026-12-14)

- **Single-session execution & non-blind Amendment 6 design:** All amendments and evaluations from `1001cf9` through `0cade40` were executed in a single continuous session on `2026-12-14` (`01:32` to `04:02 +0600`), with pre-registration commits interleaved with evaluation commits. In particular, `Amendment 6` (`b219849`, `02:47`) was finalized after the forward `Amendment 5` results (`1121fe7`, `02:28`) were known, with the forward coverage drift (`0.45–0.57`) already visible when choosing the `[0.70, 0.90]` validity band. `Amendment 6` is therefore qualified as finalized prior to any reverse-direction training/evaluation (`4946acb`), not blind to the forward direction.
- **Observation prior to results commit:** The output of `eval_reverse.py` (`4946acb`) was observed in full prior to committing `0cade40`; the pre-registered verdict rule was applied verbatim without post-hoc threshold or endpoint adjustment.
- **External remote timestamp:** Following this disclosure commit, `main` is pushed to `origin/main` so all commit hashes carry external remote timestamps alongside the local git history.
- **Manuscript framing boundary:** Because realized MIT-BIH DS2 coverage (`0.568`) falls outside `[0.70, 0.90]`, the reverse frozen-threshold endpoint cannot test or confirm the ranking-versus-threshold decomposition in the reverse direction and is reported strictly as descriptive. No coverage-matched reverse analysis is included in the manuscript unless separately pre-registered in a future dated amendment.
"""


def main():
    existing = AMEND_FILE.read_text(encoding="utf-8")
    if MARKER in existing:
        raise SystemExit("Provenance note already recorded.")
    with open(AMEND_FILE, "a", encoding="utf-8") as f:
        f.write(NOTE)
    print("Appended provenance and chronology note to docs/amendments.md.")


if __name__ == "__main__":
    main()