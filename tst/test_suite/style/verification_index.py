"""
ADR-0008 provenance-index checker (#227).

ADR-0008 asks every HED verification and unit test to name its ground-truth oracle in an
``Oracle:`` docstring line and to have a row in ``docs/verification.md``.  Without a check
the index rotted.  This module compares the two and returns a list of problems (empty =
consistent).  It is imported by ``test_verification_index.py`` (style gate) and can be run
directly::

    python3 tst/test_suite/style/verification_index.py

Rules checked:

  (a) every ``test_*.py`` or ``*_test.py`` anywhere under
      ``tst/test_suite/{verification,cylindrical,unit_tests}`` (subfolders included) has
      exactly one module-docstring line of the form
      ``Oracle: <Layer 1|Layer 2|n/a> -- <type>.`` starting in column 0, with a type
      allowed for that layer (an indented or a second ``Oracle:`` line is a problem);
  (b) every such file has exactly one row in ``docs/verification.md``;
  (c) that row's Layer and Oracle-type cells equal the docstring's;
  (d) every row in the index names a test file that exists.

Index rows inside HTML comments (``<!-- ... -->``) or fenced code blocks are ignored.

Allowed (layer, type) pairs.  The four ADR-0008 types, plus two the index needs:
``self-consistency`` (Layer 2: AthenaK is compared with AthenaK -- a control run, a
second code path or a qualitative signature -- with no committed snapshot) and
``infrastructure`` (``n/a``: harness/scaffold tests with no physical result).
"""

import ast
import os
import re
import sys

TEST_DIRS = ("verification", "cylindrical", "unit_tests")

ALLOWED = {
    "1": ("analytic", "literature", "other-code"),
    "2": ("self-snapshot", "self-consistency"),
    "n/a": ("infrastructure",),
}
_TYPES = "|".join(sorted({t for ts in ALLOWED.values() for t in ts}))
ORACLE_RE = re.compile(
    r"^Oracle: (?:Layer (?P<layer>[12])|(?P<na>n/a)) -- (?P<type>" + _TYPES + r")\.(\s|$)"
)
_ROW_FILE_RE = re.compile(r"`((?:test_[A-Za-z0-9_]+|[A-Za-z0-9_]+_test)\.py)`")


def repo_root():
    """Repo root: this file lives at <root>/tst/test_suite/style/."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", ".."))


def indexed_test_files(root):
    """Map basename -> path relative to tst/test_suite for every indexed test module."""
    suite = os.path.join(root, "tst", "test_suite")
    out = {}
    for d in TEST_DIRS:
        top = os.path.join(suite, d)
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = sorted(n for n in dirnames if n != "__pycache__")
            for name in sorted(filenames):
                if is_test_module(name):
                    rel = os.path.relpath(os.path.join(dirpath, name), suite)
                    out.setdefault(name, []).append(rel.replace(os.sep, "/"))
    return out


def is_test_module(name):
    """pytest's default python_files patterns: test_*.py and *_test.py."""
    return name.endswith(".py") and (name.startswith("test_")
                                     or name.endswith("_test.py"))


def parse_oracle(path):
    """Return ((layer, type), None) for a file's Oracle: line, or (None, problem)."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    try:
        doc = ast.get_docstring(ast.parse(src), clean=False)
    except SyntaxError as exc:
        return None, f"cannot parse ({exc.msg})"
    if not doc:
        return None, "no module docstring (ADR-0008 needs an 'Oracle:' line)"
    indented = [ln for ln in doc.splitlines()
                if ln.lstrip().startswith("Oracle:") and not ln.startswith("Oracle:")]
    if indented:
        return None, (f"indented 'Oracle:' line {indented[0].strip()!r}; it must start "
                      f"in column 0 and appear exactly once")
    lines = [ln for ln in doc.splitlines() if ln.startswith("Oracle:")]
    if not lines:
        return None, "module docstring has no 'Oracle:' line (ADR-0008)"
    if len(lines) > 1:
        return None, f"module docstring has {len(lines)} 'Oracle:' lines (need exactly 1)"
    m = ORACLE_RE.match(lines[0])
    if not m:
        return None, (f"malformed 'Oracle:' line {lines[0]!r}; expected "
                      "'Oracle: Layer <1|2> -- <type>.' or "
                      "'Oracle: n/a -- infrastructure.'")
    layer = "n/a" if m.group("na") else m.group("layer")
    otype = m.group("type")
    if otype not in ALLOWED[layer]:
        return None, (f"oracle type {otype!r} is not allowed for layer {layer!r} "
                      f"(allowed: {', '.join(ALLOWED[layer])})")
    return (layer, otype), None


def _cells(line):
    """Split a markdown table row into stripped cells (no escaped-pipe support needed)."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", body)]


def _live_lines(text):
    """Yield (lineno, line), blanking lines inside HTML comments or fenced code blocks."""
    in_comment = in_fence = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not in_comment and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = not in_fence
            yield lineno, ""
            continue
        if in_fence:
            yield lineno, ""
            continue
        live = []
        rest = line
        while rest:
            if in_comment:
                end = rest.find("-->")
                if end < 0:
                    rest = ""
                else:
                    rest, in_comment = rest[end + 3:], False
            else:
                start = rest.find("<!--")
                if start < 0:
                    live.append(rest)
                    rest = ""
                else:
                    live.append(rest[:start])
                    rest, in_comment = rest[start + 4:], True
        yield lineno, "".join(live)


def parse_index(index_path, label=None):
    """Return (rows, problems).  rows: list of (lineno, basename, layer, type)."""
    label = label or index_path
    rows, problems = [], []
    in_table = False
    with open(index_path, encoding="utf-8") as fh:
        text = fh.read()
    for lineno, line in _live_lines(text):
        if not line.lstrip().startswith("|"):
            in_table = False
            continue
        cells = _cells(line)
        if cells and cells[0] == "Test":
            in_table = cells[1:3] == ["Layer", "Oracle type"]
            continue
        if not in_table or set(cells[0]) <= set("-: "):
            continue
        names = _ROW_FILE_RE.findall(cells[0])
        if len(names) != 1:
            problems.append(f"{label}:{lineno}: a row must name exactly one "
                            f"test file in backticks in its first cell, found {names}")
            continue
        if len(cells) < 3:
            problems.append(f"{label}:{lineno}: row has too few cells")
            continue
        layer = cells[1].replace("*", "").strip()
        otype = cells[2].replace("`", "").replace("*", "").strip()
        rows.append((lineno, names[0], layer, otype))
    return rows, problems


def check(root=None, index_path=None):
    """Return a list of human-readable problems; empty means the index is consistent."""
    root = root or repo_root()
    index_path = index_path or os.path.join(root, "docs", "verification.md")
    suite = os.path.join(root, "tst", "test_suite")
    problems = []

    files = indexed_test_files(root)
    for name, paths in sorted(files.items()):
        if len(paths) > 1:
            problems.append(f"{name}: basename is not unique ({paths}); the index keys "
                            f"rows by basename")

    oracles = {}
    for name, paths in sorted(files.items()):
        rel = paths[0]
        oracle, err = parse_oracle(os.path.join(suite, rel))
        if err:
            problems.append(f"{rel}: {err}")
        else:
            oracles[name] = oracle

    if not os.path.isfile(index_path):
        return problems + [f"{index_path}: provenance index not found"]
    label = os.path.relpath(index_path, root)
    if label.startswith(".."):
        label = index_path
    rows, row_problems = parse_index(index_path, label)
    problems.extend(row_problems)

    by_name = {}
    for lineno, name, layer, otype in rows:
        by_name.setdefault(name, []).append((lineno, layer, otype))
        if name not in files:
            problems.append(f"{label}:{lineno}: stale row: {name} does not "
                            f"exist under tst/test_suite/{{{','.join(TEST_DIRS)}}}")

    for name, paths in sorted(files.items()):
        rel = paths[0]
        hits = by_name.get(name, [])
        if not hits:
            problems.append(f"{rel}: no row in {label} (ADR-0008 index)")
            continue
        if len(hits) > 1:
            where = ", ".join(str(h[0]) for h in hits)
            problems.append(f"{rel}: {len(hits)} rows in {label} "
                            f"(lines {where}); need exactly 1")
        if name not in oracles:
            continue
        layer, otype = oracles[name]
        for lineno, row_layer, row_type in hits:
            if (row_layer, row_type) != (layer, otype):
                problems.append(
                    f"{label}:{lineno}: {name} row says Layer {row_layer} / "
                    f"{row_type}, docstring says Layer {layer} / {otype}")
    return problems


def main():
    problems = check()
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
