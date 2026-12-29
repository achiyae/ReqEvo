"""
Change coverage for ReqEvo: guarantees that no source change is ever lost.

The semantic stages (LLM separation, move detection, merging, splitting) decide
how changes are *grouped*. This module decides whether they are *complete*. Every
deleted old line and every added new line, blank lines included, is identified by
its position in the document, and must be owned by at least one diff entry.
"""

import difflib
import html
import os
import re
import subprocess
import tempfile
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

# A changed line: (side, zero-based line index), side being "-" (old) or "+" (new).
Position = Tuple[str, int]

REFLOW_REASON = "Only whitespace or line wrapping changed; the wording is unchanged."
BLANK_REASON = "Only blank lines were added or removed; no text changed."
UNCHANGED_REASON = "The wording and meaning of the requirement remain unchanged."


class CoverageError(ValueError):
    """Raised when an artifact would omit a source change."""


class SourceChanges(NamedTuple):
    hunks: List[str]                 # hunk bodies with context, without @@ headers
    blocks: List[List[Position]]     # contiguous edits, in document order
    old_lines: List[str]
    new_lines: List[str]

    def text(self, position: Position) -> str:
        side, index = position
        return (self.old_lines if side == "-" else self.new_lines)[index]


def _split_lines(content: str) -> Tuple[List[str], List[str]]:
    """Return (lines with endings, line texts), numbered like str.splitlines()."""
    raw = (content or "").replace("\r\n", "\n").splitlines(keepends=True)
    return raw, [line.splitlines()[0] for line in raw]


def _git_changes(old: str, new: str) -> Optional[Tuple[Set[int], Set[int]]]:
    """Return the zero-based changed line indexes reported by git, or None."""
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for name, content in (("old", old), ("new", new)):
            path = os.path.join(folder, name)
            with open(path, "w", encoding="utf-8", newline="",
                      errors="surrogatepass") as f:
                f.write((content or "").replace("\r\n", "\n"))
            paths.append(path)
        try:
            # The flags stop user-level git settings from altering the output.
            result = subprocess.run(
                ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false",
                 "diff", "--no-index", "--text", "--no-color", "--no-ext-diff",
                 "--no-textconv", "--unified=0", "--inter-hunk-context=0",
                 "--ws-error-highlight=none", *paths],
                capture_output=True,
            )
        except OSError:
            return None
    if result.returncode not in (0, 1):
        return None
    removed: Set[int] = set()
    added: Set[int] = set()
    for match in re.finditer(
        rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", result.stdout, re.M
    ):
        old_start, old_count, new_start, new_count = (
            int(value) if value is not None else 1 for value in match.groups()
        )
        removed.update(range(old_start - 1, old_start - 1 + old_count))
        added.update(range(new_start - 1, new_start - 1 + new_count))
    return removed, added


def _is_complete(old_raw, new_raw, removed: Set[int], added: Set[int]) -> bool:
    """Prove a change set: without the changed lines both versions are identical."""
    return (
        [line for i, line in enumerate(old_raw) if i not in removed]
        == [line for i, line in enumerate(new_raw) if i not in added]
    )


@lru_cache(maxsize=256)
def compute_source_changes(
    old: str, new: str, context_lines: int = 3
) -> SourceChanges:
    """Compute the authoritative, verified change set between two versions."""
    old_raw, old_lines = _split_lines(old)
    new_raw, new_lines = _split_lines(new)

    changes = _git_changes(old, new)
    if changes is None or not _is_complete(old_raw, new_raw, *changes):
        # Git is unavailable or numbers lines differently: use difflib.
        removed, added = set(), set()
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, old_raw, new_raw, autojunk=False
        ).get_opcodes():
            if tag != "equal":
                removed.update(range(i1, i2))
                added.update(range(j1, j2))
    else:
        removed, added = changes
    if not _is_complete(old_raw, new_raw, removed, added):
        raise CoverageError("Could not compute a complete diff between versions.")

    # Walk both versions together; None marks an unchanged line.
    rows: List[Tuple[Optional[Position], str]] = []
    blocks: List[List[Position]] = []
    i = j = 0
    while i < len(old_lines) or j < len(new_lines):
        block: List[Position] = []
        while i in removed:
            block.append(("-", i))
            i += 1
        while j in added:
            block.append(("+", j))
            j += 1
        if block:
            blocks.append(block)
            rows.extend(
                (p, p[0] + (old_lines if p[0] == "-" else new_lines)[p[1]])
                for p in block
            )
        else:
            rows.append((None, " " + new_lines[j]))
            i += 1
            j += 1

    hunks: List[str] = []
    keep = set()
    for index, (position, _) in enumerate(rows):
        if position:
            keep.update(range(max(0, index - context_lines),
                              min(len(rows), index + context_lines + 1)))
    current: List[str] = []
    for index, (_, line) in enumerate(rows):
        if index in keep:
            current.append(line)
        elif current:
            hunks.append("\n".join(current))
            current = []
    if current:
        hunks.append("\n".join(current))
    return SourceChanges(hunks, blocks, old_lines, new_lines)


def _squash(text: str) -> str:
    return " ".join(text.split())


def _diff_rows(diff_text: str) -> List[str]:
    return (diff_text or "").splitlines()


def assign_positions(
    diffs: List[Dict[str, Any]], source: SourceChanges
) -> List[Dict[int, Position]]:
    """Map each diff's changed rows to source positions: {row index: position}."""
    exact: Dict[Tuple[str, str], List[Position]] = {}
    loose: Dict[Tuple[str, str], List[Position]] = {}
    for block in source.blocks:
        for position in block:
            text = source.text(position)
            exact.setdefault((position[0], text), []).append(position)
            loose.setdefault((position[0], _squash(text)), []).append(position)

    assigned: List[Dict[int, Position]] = [{} for _ in diffs]
    claimed: Set[Position] = set()
    ambiguous = []
    for diff_index, diff in enumerate(diffs):
        for row_index, row in enumerate(_diff_rows(diff.get("diff_text", ""))):
            if row[:1] not in ("-", "+"):
                continue
            key = (row[0], row[1:])
            options = exact.get(key) or loose.get((row[0], _squash(row[1:])))
            if not options:
                continue
            if len(options) == 1:
                assigned[diff_index][row_index] = options[0]
                claimed.add(options[0])
            else:
                ambiguous.append((diff_index, row_index, row[0], options))

    # Repeated lines (e.g. blank ones) go to the unclaimed copy nearest their diff.
    for diff_index, row_index, side, options in ambiguous:
        anchors = [p[1] for p in assigned[diff_index].values() if p[0] == side]
        line_range = diffs[diff_index].get(
            "old_line_range" if side == "-" else "new_line_range"
        )
        if not anchors and line_range:
            anchors = [line_range[0] - 1, line_range[1] - 1]
        own = set(assigned[diff_index].values())
        best = min(options, key=lambda p: (
            p in own,
            p in claimed,
            min((abs(p[1] - a) for a in anchors), default=0),
            p[1],
        ))
        assigned[diff_index][row_index] = best
        claimed.add(best)
    return assigned


def _line_range(positions: List[Position], side: str) -> Optional[List[int]]:
    indexes = [index for s, index in positions if s == side]
    return [min(indexes) + 1, max(indexes) + 1] if indexes else None


def _recovered_entry(
    positions: List[Position],
    source: SourceChanges,
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> Dict[str, Any]:
    old_text = "\n".join(source.text(p) for p in positions if p[0] == "-")
    new_text = "\n".join(source.text(p) for p in positions if p[0] == "+")
    if not (old_text + new_text).strip():
        reason_type, reason_text = "Non-substantive", BLANK_REASON
    elif _squash(old_text) == _squash(new_text):
        reason_type, reason_text = "Non-substantive", REFLOW_REASON
    else:
        reason_type, reason_text = "Pending Analysis", "Pending..."
    return {
        "old_version_id": old_version["version_id"],
        "new_version_id": new_version["version_id"],
        "diff_text": "\n".join(p[0] + source.text(p) for p in positions),
        "reason_type": reason_type,
        "reason_text": reason_text,
        "old_content_snippet": old_text,
        "new_content_snippet": new_text,
        "old_line_range": _line_range(positions, "-"),
        "new_line_range": _line_range(positions, "+"),
        "old_commit_hash": old_version.get("commit_hash"),
        "old_date": old_version.get("date"),
        "new_commit_hash": new_version.get("commit_hash"),
        "new_date": new_version.get("date"),
    }


def ensure_transition_coverage(
    diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Return the diffs completed so that together they own every source change.

    Existing entries are never removed. A missing blank line joins the entry that
    owns the text next to it; any other missing change becomes a new entry, which
    has no ``diff_id`` yet. Each entry gets ``old_changed_lines`` and
    ``new_changed_lines``, the 1-based lines it accounts for.
    """
    source = compute_source_changes(
        old_version.get("content") or "", new_version.get("content") or ""
    )
    completed = [dict(diff) for diff in diffs]
    assigned = assign_positions(completed, source)
    owner: Dict[Position, int] = {}
    for diff_index, rows in enumerate(assigned):
        for position in rows.values():
            owner.setdefault(position, diff_index)

    extra: Dict[int, List[Position]] = {}
    recovered: List[List[Position]] = []
    for block in source.blocks:
        missing = []
        for side in ("-", "+"):
            run = [p for p in block if p[0] == side]
            for offset, position in enumerate(run):
                if position in owner:
                    continue
                neighbour = None
                if not source.text(position).strip():
                    # Prefer the text above the blank line, then the text below.
                    for candidate in run[:offset][::-1] + run[offset + 1:]:
                        if source.text(candidate).strip():
                            neighbour = owner.get(candidate)
                            if neighbour is not None:
                                break
                if neighbour is None:
                    missing.append(position)
                else:
                    extra.setdefault(neighbour, []).append(position)
        # Separate entries for passages that other entries sit between.
        groups: List[List[Position]] = []
        previous: Dict[str, int] = {}
        for position in missing:
            side, index = position
            if groups and previous.get(side, index - 1) == index - 1:
                groups[-1].append(position)
            else:
                groups.append([position])
            previous[side] = index
        recovered.extend(groups)

    for diff_index, diff in enumerate(completed):
        rows = _diff_rows(diff.get("diff_text", ""))
        for row_index, position in assigned[diff_index].items():
            rows[row_index] = position[0] + source.text(position)
        additions = extra.get(diff_index, [])
        positions = set(assigned[diff_index].values()) | set(additions)
        if additions:
            # Keep unmatched rows, then list the owned lines in source order.
            unmatched = [
                row for index, row in enumerate(rows)
                if index not in assigned[diff_index]
            ]
            ordered = sorted(positions, key=lambda p: (p[0] == "+", p[1]))
            rows = unmatched + [p[0] + source.text(p) for p in ordered]
        diff["diff_text"] = "\n".join(rows)
        _set_changed_lines(diff, positions)
        _complete_one_sided_snippet(diff, positions, source)

    for positions in recovered:
        entry = _recovered_entry(positions, source, old_version, new_version)
        _set_changed_lines(entry, set(positions))
        completed.append(entry)

    verify_transition_coverage(completed, old_version, new_version)
    return completed


def _set_changed_lines(diff: Dict[str, Any], positions: Set[Position]) -> None:
    for side, key in (("-", "old_changed_lines"), ("+", "new_changed_lines")):
        diff[key] = sorted(index + 1 for s, index in positions if s == side)


def _complete_one_sided_snippet(
    diff: Dict[str, Any], positions: Set[Position], source: SourceChanges
) -> None:
    """Give a pure addition or deletion its whole text, not only one paragraph."""
    sides = {side for side, index in positions if source.text((side, index)).strip()}
    if len(sides) != 1:
        return
    side = sides.pop()
    owned = sorted(p for p in positions if p[0] == side)
    prefix = "old" if side == "-" else "new"
    diff[f"{prefix}_content_snippet"] = "\n".join(
        source.text(p) for p in owned).strip()
    diff[f"{prefix}_line_range"] = _line_range(owned, side)


def verify_transition_coverage(
    diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> None:
    """Raise CoverageError unless the diffs show every changed line's exact text."""
    source = compute_source_changes(
        old_version.get("content") or "", new_version.get("content") or ""
    )
    covered: Set[Position] = set()
    for diff in diffs:
        shown = Counter(
            row for row in _diff_rows(diff.get("diff_text", ""))
            if row[:1] in ("-", "+")
        )
        for side, key, lines in (
            ("-", "old_changed_lines", source.old_lines),
            ("+", "new_changed_lines", source.new_lines),
        ):
            for number in diff.get(key) or []:
                if not 1 <= number <= len(lines):
                    continue
                row = side + lines[number - 1]
                if shown[row]:
                    shown[row] -= 1
                    covered.add((side, number - 1))
    missing = [p for block in source.blocks for p in block if p not in covered]
    if missing:
        side, index = missing[0]
        raise CoverageError(
            f"v{old_version.get('version_id')} -> v{new_version.get('version_id')}: "
            f"{len(missing)} changed line(s) are not in any diff, first: "
            f"{side}{index + 1}: {source.text(missing[0])!r}"
        )


def ensure_state_coverage(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Complete a whole state's diffs, including states saved by older versions.

    Existing diff IDs are kept because reviewer feedback refers to them; entries
    that had to be restored get new IDs at the end.
    """
    versions = sorted(state.get("versions") or [], key=lambda v: v["version_id"])
    diffs = state.get("diffs") or []
    by_transition: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = {}
    for diff in diffs:
        by_transition.setdefault(
            (diff["old_version_id"], diff["new_version_id"]), []
        ).append(diff)

    kept: Dict[Any, Dict[str, Any]] = {}
    restored: List[Dict[str, Any]] = []
    for old_version, new_version in zip(versions, versions[1:]):
        group = by_transition.get(
            (old_version["version_id"], new_version["version_id"]), []
        )
        completed = ensure_transition_coverage(group, old_version, new_version)
        for original, diff in zip(group, completed):
            kept[id(original)] = diff
        restored.extend(completed[len(group):])

    result = [kept.get(id(diff), diff) for diff in diffs]
    next_id = max((d.get("diff_id") or 0 for d in result), default=0) + 1
    for offset, diff in enumerate(restored):
        diff["diff_id"] = next_id + offset
    if restored:
        print(f"Restored {len(restored)} change(s) missing from the saved diffs.")
    return result + restored


_CHANGED_SPAN = re.compile(
    r'<span class="diff-line diff-(?:added|removed)[^"]*">'
    r'((?:[^<]|<span class="diff-token[^"]*">[^<]*</span>)*)</span>'
)


def html_shows_all_changes(html_diff: str, diff_text: str) -> bool:
    """Return whether rendered HTML displays every changed row of diff_text."""
    shown = Counter(
        html.unescape(re.sub(r"<[^>]+>", "", match.group(1)))
        for match in _CHANGED_SPAN.finditer(html_diff)
    )
    needed = Counter(
        row for row in _diff_rows(diff_text) if row[:1] in ("-", "+")
    )
    return not needed - shown
