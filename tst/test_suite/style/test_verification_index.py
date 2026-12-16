"""
Style-gate enforcement of the ADR-0008 provenance index (#227).

docs/verification.md is the provenance index ADR-0008 mandates, but nothing checked it, so
it drifted from the code (missing ~30 tests, two false claims).  These tests run the
checker in ``verification_index.py``:

  * red-first: a fake repo tree in ``tmp_path`` with a deliberately unindexed dummy test,
    a dummy test with no ``Oracle:`` line, a Layer mismatch, a stale index row, a
    malformed Oracle line and a duplicate row -- the checker must report each one;
  * hardening (review of #227): a test file in a SUBFOLDER and a ``*_test.py`` file
    are collected; index rows inside an HTML comment or a fenced code block do not
    count; an indented or a second ``Oracle:`` line is reported;
  * a clean fake tree reports nothing (the checker is not trivially red);
  * the real repo reports zero problems.

Runs in the style tier (``run_test_suite.py --style`` -> ``pytest test_suite/style``).
"""

# Modules
import os
import textwrap

from test_suite.style import verification_index as vi

HEADER = (
    "| Test | Layer | Oracle type | Ground-truth oracle | Citation | Method anchor |\n"
    "|------|-------|-------------|---------------------|----------|---------------|\n"
)


def _write_test(root, rel, oracle_line):
    path = os.path.join(root, "tst", "test_suite", rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = "Dummy test module." + (f"\n\n{oracle_line}\n" if oracle_line else "\n")
    with open(path, "w") as fh:
        fh.write(f'"""\n{body}"""\n\n\ndef test_dummy():\n    assert True\n')


def _row(name, layer, otype):
    return f"| `{name}` | {layer} | {otype} | oracle | cite | self |"


def _write_index(root, rows, tail=""):
    path = os.path.join(root, "docs", "verification.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [_row(*r) for r in rows]
    with open(path, "w") as fh:
        fh.write("# Index\n\n## Section\n\n" + HEADER + "\n".join(lines) + "\n"
                 + tail)


def _clean_tree(root):
    _write_test(root, "verification/test_verify_good_cpu.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    _write_test(root, "unit_tests/test_unit_snap_cpu.py",
                "Oracle: Layer 2 -- self-snapshot.  Baseline; anchor x.  TODO: y.")
    _write_test(root, "cylindrical/test_infra_cpu.py",
                "Oracle: n/a -- infrastructure.  Harness contract.")
    return [("test_verify_good_cpu.py", "1", "analytic"),
            ("test_unit_snap_cpu.py", "2", "self-snapshot"),
            ("test_infra_cpu.py", "n/a", "infrastructure")]


def _problems(root):
    problems = vi.check(root=str(root))
    print("\n".join(problems))  # shown by pytest on failure / with -s
    return problems


def _one_matching(problems, *needles):
    hits = [p for p in problems if all(n in p for n in needles)]
    assert len(hits) == 1, f"expected one problem with {needles}; got {problems}"
    return hits[0]


def test_clean_fake_tree_passes(tmp_path):
    _write_index(tmp_path, _clean_tree(tmp_path))
    assert _problems(tmp_path) == []


def test_unindexed_dummy_test_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_unindexed_dummy_cpu.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    _write_index(tmp_path, rows)
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_unindexed_dummy_cpu.py", "no row")
    assert len(problems) == 1


def test_missing_oracle_line_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "verification/test_verify_no_oracle_cpu.py", None)
    _write_index(tmp_path, rows + [("test_verify_no_oracle_cpu.py", "1", "analytic")])
    problems = _problems(tmp_path)
    _one_matching(problems, "test_verify_no_oracle_cpu.py", "no 'Oracle:' line")
    assert len(problems) == 1


def test_layer_mismatch_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    rows[1] = ("test_unit_snap_cpu.py", "1", "analytic")  # docstring says Layer 2
    _write_index(tmp_path, rows)
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_snap_cpu.py", "row says Layer 1 / analytic",
                  "docstring says Layer 2 / self-snapshot")
    assert len(problems) == 1


def test_stale_row_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_index(tmp_path, rows + [("test_verify_deleted_cpu.py", "1", "analytic")])
    problems = _problems(tmp_path)
    _one_matching(problems, "stale row", "test_verify_deleted_cpu.py")
    assert len(problems) == 1


def test_malformed_and_disallowed_oracle_lines_fail(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_free_text_cpu.py",
                "Oracle: Layer 1 -- structural/physical through the production path.")
    _write_test(tmp_path, "unit_tests/test_unit_bad_pair_cpu.py",
                "Oracle: Layer 1 -- self-snapshot.  A snapshot is not Layer 1.")
    _write_index(tmp_path, rows + [("test_unit_free_text_cpu.py", "1", "analytic"),
                                   ("test_unit_bad_pair_cpu.py", "1", "self-snapshot")])
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_free_text_cpu.py", "malformed 'Oracle:' line")
    _one_matching(problems, "test_unit_bad_pair_cpu.py", "not allowed for layer '1'")
    assert len(problems) == 2


def test_duplicate_row_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_index(tmp_path, rows + [rows[0]])
    problems = _problems(tmp_path)
    _one_matching(problems, "test_verify_good_cpu.py", "2 rows")
    assert len(problems) == 1


def test_unindexed_file_in_subfolder_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/sub/deeper/test_unit_nested_dummy_cpu.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    _write_index(tmp_path, rows)
    problems = _problems(tmp_path)
    _one_matching(problems, "unit_tests/sub/deeper/test_unit_nested_dummy_cpu.py",
                  "no row")
    assert len(problems) == 1


def test_unindexed_star_test_py_file_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "cylindrical/nested_dummy_test.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    _write_index(tmp_path, rows)
    problems = _problems(tmp_path)
    _one_matching(problems, "cylindrical/nested_dummy_test.py", "no row")
    assert len(problems) == 1


def test_star_test_py_row_is_accepted(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "cylindrical/nested_dummy_test.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    _write_index(tmp_path, rows + [("nested_dummy_test.py", "1", "analytic")])
    assert _problems(tmp_path) == []


def test_row_inside_html_comment_does_not_count(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_commented_cpu.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    tail = ("\n<!--\n" + HEADER + _row("test_unit_commented_cpu.py", "1", "analytic")
            + "\n-->\n")
    _write_index(tmp_path, rows, tail=tail)
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_commented_cpu.py", "no row")
    assert len(problems) == 1


def test_row_inside_fenced_code_does_not_count(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_fenced_cpu.py",
                "Oracle: Layer 1 -- analytic.  Closed form.")
    tail = ("\n```\n" + HEADER + _row("test_unit_fenced_cpu.py", "1", "analytic")
            + "\n```\n")
    _write_index(tmp_path, rows, tail=tail)
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_fenced_cpu.py", "no row")
    assert len(problems) == 1


def test_indented_oracle_line_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_indented_cpu.py",
                "  Oracle: Layer 1 -- analytic.  Indented.")
    _write_index(tmp_path, rows + [("test_unit_indented_cpu.py", "1", "analytic")])
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_indented_cpu.py", "indented 'Oracle:' line")
    assert len(problems) == 1


def test_second_indented_oracle_line_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_two_oracles_cpu.py",
                "Oracle: Layer 1 -- analytic.  First.\n\n"
                "    Oracle: Layer 2 -- self-snapshot.  A hidden second one.")
    _write_index(tmp_path, rows + [("test_unit_two_oracles_cpu.py", "1", "analytic")])
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_two_oracles_cpu.py", "indented 'Oracle:' line")
    assert len(problems) == 1


def test_second_oracle_line_fails(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_test(tmp_path, "unit_tests/test_unit_double_cpu.py",
                "Oracle: Layer 1 -- analytic.  First.\n\n"
                "Oracle: Layer 2 -- self-snapshot.  Second.")
    _write_index(tmp_path, rows + [("test_unit_double_cpu.py", "1", "analytic")])
    problems = _problems(tmp_path)
    _one_matching(problems, "test_unit_double_cpu.py", "2 'Oracle:' lines")
    assert len(problems) == 1


def test_messages_name_the_index_path_given(tmp_path):
    rows = _clean_tree(tmp_path)
    _write_index(tmp_path, rows + [("test_verify_deleted_cpu.py", "1", "analytic")])
    moved = os.path.join(tmp_path, "docs", "other_index.md")
    os.replace(os.path.join(tmp_path, "docs", "verification.md"), moved)
    problems = vi.check(root=str(tmp_path), index_path=moved)
    _one_matching(problems, "docs/other_index.md:", "stale row")


def test_real_repo_index_matches_docstrings():
    problems = vi.check()
    assert problems == [], "docs/verification.md is out of step with the test " \
        "docstrings (ADR-0008):\n" + textwrap.indent("\n".join(problems), "  ")
