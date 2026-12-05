"""Policy guard: retired wording survives only where an allowlist entry says why.

DrEvalPy calls the biological source of a drug response measurement a *sample* and the
measurements of a curve *concentrations* (see GLOSSARY.md): a cell line is one sample type, and
the screens measure drug concentrations in vitro, not doses. This test scans the git-tracked
sources under ``src/`` and ``tests/`` for each retired term in ``POLICIES`` and fails on any hit
that the term's allowlist does not cover. Each entry carries a reason, and
``test_allowlist_entries_still_match`` fails once an entry outlives its text.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
SCANNED_SUFFIXES = (".py", ".yaml", ".yml", ".json", ".md")


class Policy(NamedTuple):
    """One retired term.

    :param term: Regex of the retired wording.
    :param hint: Lowercase text every hit contains, to skip files and lines cheaply.
    :param advice: What to write instead, shown on failure.
    :param allowlist: ``(path glob, regex searched in the line, reason)`` entries; ``*`` in the
        glob also matches ``/``.
    """

    term: re.Pattern[str]
    hint: str
    advice: str
    allowlist: tuple[tuple[str, str, str], ...]


POLICIES: dict[str, Policy] = {
    "cell line": Policy(
        term=re.compile(r"(?i)cell[ _-]?lines?|CellLine"),
        hint="cell",
        advice="say 'sample'; allowlist a hit only if the data really are cell lines",
        allowlist=(
            (
                "src/drevalpy/types/data/dataset/_dataset.py",
                r"cell_line_name|cell-line datasets",
                "documents the optional cellosaurus_id / cell_line_name metadata of cell-line datasets",
            ),
            (
                "src/drevalpy/components/featurizers/sample/gene_lists/_make_gene_lists.py",
                r"cellosaurus_id|cell_line_name",
                "optional columns of cell-line gene-list tables are tolerated, not required",
            ),
            (
                "tests/*",
                r"cell_line_name",
                "tests build and read the optional cell_line_name column of cell-line datasets",
            ),
            (
                "tests/types/data/dataset/test_dataset.py",
                r"cell-line columns",
                "a dataset without the optional cell-line columns (cellosaurus_id / cell_line_name)",
            ),
            (
                "src/drevalpy/components/predictors/literature/srmf/predictor.py",
                r"prediction in cell lines",
                "title of the SRMF paper, which studies cell lines",
            ),
        ),
    ),
    "dose": Policy(
        term=re.compile(r"(?i)dos(e|ing)"),
        hint="dos",
        advice="say 'concentration'; allowlist a hit only for a name drevalpy cannot rename",
        allowlist=(
            (
                "src/drevalpy/curation/_curvecurator.py",
                r'"doses"|"dose_scale"|"dose_unit"|key ``doses``',
                "CurveCurator's [Experiment] config keys, which drevalpy passes to and reads from CurveCurator",
            ),
            (
                "src/drevalpy/curation/*",
                r"n_doses",
                'column of uns["replicate_fits"] in the published datasets, kept so they read the same',
            ),
            (
                "src/drevalpy/curation/*",
                r"too_few_doses|TOO_FEW_DOSES",
                'status value in uns["replicate_fits"] of the published datasets, and the enum member named after it',
            ),
            (
                "tests/*",
                r"n_doses|too_few_doses|TOO_FEW_DOSES",
                "tests build and read the published replicate-fits column and status value",
            ),
        ),
    ),
}


@lru_cache(maxsize=1)
def _tracked_files() -> tuple[str, ...]:
    """Git-tracked files under ``src/`` and ``tests/`` with a scanned suffix."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    try:
        listing = subprocess.run(  # noqa: S603 - fixed argv, git resolved via shutil.which
            [git, "ls-files", "-z", "--", "src", "tests"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git metadata is unavailable")
    paths = (p for p in listing.split("\0") if p.endswith(SCANNED_SUFFIXES) and p != SELF)
    return tuple(p for p in paths if (REPO_ROOT / p).is_file())


@lru_cache(maxsize=len(POLICIES))
def _hits(name: str) -> tuple[tuple[str, int, str], ...]:
    """Every ``(path, line number, line)`` that matches the term of policy *name*."""
    policy = POLICIES[name]
    found = []
    for path in _tracked_files():
        text = (REPO_ROOT / path).read_text(encoding="utf-8", errors="replace")
        if policy.hint not in text.lower():
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if policy.hint in line.lower() and policy.term.search(line):
                found.append((path, n, line))
    return tuple(found)


def _covers(entry: tuple[str, str, str], path: str, line: str) -> bool:
    glob, pattern, _ = entry
    return fnmatch(path, glob) and re.search(pattern, line) is not None


@pytest.mark.parametrize("name", POLICIES)
def test_no_unlisted_wording(name: str) -> None:
    """New text uses the GLOSSARY.md term; a hit outside the allowlist fails."""
    policy = POLICIES[name]
    stray = [
        f"{path}:{n}: {line.strip()}"
        for path, n, line in _hits(name)
        if not any(_covers(e, path, line) for e in policy.allowlist)
    ]
    assert not stray, f"{name!r} wording outside its allowlist ({policy.advice}, see GLOSSARY.md):\n" + "\n".join(stray)


@pytest.mark.parametrize("name", POLICIES)
def test_allowlist_entries_still_match(name: str) -> None:
    """An allowlist entry that matches nothing is stale and must be deleted."""
    stale = [
        f"{glob} ~ {pattern}"
        for entry in POLICIES[name].allowlist
        for glob, pattern, _ in [entry]
        if not any(_covers(entry, path, line) for path, _, line in _hits(name))
    ]
    assert not stale, f"stale {name!r} allowlist entries:\n" + "\n".join(stale)


@pytest.mark.parametrize("name", POLICIES)
def test_allowlist_entries_carry_a_reason(name: str) -> None:
    """Every entry explains itself."""
    assert all(reason.strip() for _, _, reason in POLICIES[name].allowlist)
