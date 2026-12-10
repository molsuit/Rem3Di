"""``PreparerRecord.for_script``: which script of which checkout wrote a bundle
(``remedi_data.format.provenance``)."""

from __future__ import annotations

import re
from pathlib import Path

from remedi_data.format import PreparerRecord


def test_preparer_record_for_a_script_in_this_repository() -> None:
    """This file sits in a git checkout (a worktree's ``.git`` is a file), so the
    path is relative to the checkout root and the sha is read."""
    record = PreparerRecord.for_script("molsuit/Rem3Di", Path(__file__))
    assert record.repo == "molsuit/Rem3Di"
    assert record.script == "packages/remedi-data/tests/format/test_provenance.py"
    assert record.git_sha is not None
    assert re.fullmatch(r"[0-9a-f]{40}", record.git_sha)


def test_preparer_record_path_is_relative_to_the_nearest_checkout(
    tmp_path: Path,
) -> None:
    """The nearest ``.git`` decides the relative path; an unreadable sha is None."""
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    script = repository / "preparers" / "tdc" / "prepare.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('prepare')\n")
    record = PreparerRecord.for_script("molsuit/remedi-data", script)
    assert record.script == "preparers/tdc/prepare.py"
    assert record.git_sha is None

    # outside any checkout the bare file name is recorded
    loose_script = tmp_path / "loose_script.py"
    loose_script.write_text("\n")
    record = PreparerRecord.for_script("somewhere", loose_script)
    if not any((parent / ".git").exists() for parent in loose_script.parents):
        assert record.script == "loose_script.py"
