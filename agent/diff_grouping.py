"""
Grouping rules that must not depend on how the LLM happened to split a diff.

- One sentence is never cut between two entries.
- A section that is entirely new (or entirely removed) is one entry.
- A dropped coordinated clause ("and ... deprecated.") is its own entry, apart
  from the rewording of the line it was attached to.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from agent.change_coverage import (
    Position,
    SourceChanges,
    assign_positions,
    compute_source_changes,
)

_SENTENCE_END = re.compile(r"[.!?:][\"'”’)\]`*_]*$")
# Lines that start a unit of their own, so no sentence runs into them.
_NEW_UNIT = re.compile(r"^\s*(?:[-*+•]\s|\d+[.)]\s|#|\.\.\s|\||:[\w-]+:\s)")
_RULE = re.compile(r"^\s*([=\-~^\"'`#*+])\1{2,}")
_CLAUSE_START = re.compile(r"^\s*(?:and|or|but)\s", re.I)
_COMMON_WORDS = {
    "and", "but", "the", "their", "they", "them", "this", "that", "these",
    "those", "will", "with", "from", "have", "been", "also", "are", "its",
    "can", "may", "should", "must", "would", "not", "for",
}


def _runs_on(line: str, following: str) -> bool:
    """Whether a sentence continues from one source line onto the next."""
    line, stripped = line.rstrip(), following.strip()
    return bool(
        line.strip() and stripped
        and not _SENTENCE_END.search(line)
        and not _NEW_UNIT.match(following)
        and not _RULE.match(line) and not _RULE.match(following)
    )


def _sections(lines: List[str]) -> List[Tuple[str, int, int]]:
    """Return (title, start, end) of every underlined or '#' section."""
    starts = []
    for index, line in enumerate(lines):
        if re.match(r"#{1,6}\s+\S", line):
            starts.append((line.lstrip("# ").strip(), index))
        elif (
            index + 1 < len(lines) and line.strip() and not _RULE.match(line)
            and _RULE.match(lines[index + 1])
            and len(lines[index + 1].rstrip()) >= len(line.strip())
            # A table border has several runs; a heading underline has one.
            and len(set(lines[index + 1].strip())) == 1
            and (index == 0 or not lines[index - 1].strip())
        ):
            starts.append((line.strip(), index))
    ends = [start for _, start in starts[1:]] + [len(lines)]
    return [(title, start, end) for (title, start), end in zip(starts, ends)]


def _section_groups(source: SourceChanges) -> List[Set[Position]]:
    """Positions of each wholly added or wholly removed section."""
    changed = {p for block in source.blocks for p in block}
    groups = []
    for side, lines, other in (
        ("+", source.new_lines, source.old_lines),
        ("-", source.old_lines, source.new_lines),
    ):
        other_titles = {title.casefold() for title, _, _ in _sections(other)}
        for title, start, end in _sections(lines):
            positions = {(side, i) for i in range(start, end) if lines[i].strip()}
            if title.casefold() not in other_titles and positions <= changed:
                groups.append({(side, i) for i in range(start, end)})
    return groups


def _entry(
    template: Dict[str, Any], positions: Set[Position], source: SourceChanges
) -> Dict[str, Any]:
    """Rebuild an entry so that it consists of exactly these source lines."""
    entry = dict(template)
    ordered = sorted(positions, key=lambda p: (p[0] == "+", p[1]))
    entry["diff_text"] = "\n".join(p[0] + source.text(p) for p in ordered)
    for side, prefix in (("-", "old"), ("+", "new")):
        indexes = [index for s, index in ordered if s == side]
        entry[f"{prefix}_content_snippet"] = "\n".join(
            source.text((side, i)) for i in indexes).strip()
        entry[f"{prefix}_line_range"] = (
            [indexes[0] + 1, indexes[-1] + 1] if indexes else None)
    entry["reason_type"] = "Pending Analysis"
    entry["reason_text"] = "Pending..."
    entry.pop("is_resolved_move", None)
    return entry


def merge_fragmented_diffs(
    diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Join entries that share a sentence or a wholly new or removed section."""
    source = compute_source_changes(
        old_version.get("content") or "", new_version.get("content") or "")
    owned = [set(rows.values()) for rows in assign_positions(diffs, source)]
    owner = {p: i for i, positions in enumerate(owned) for p in positions}
    parent = list(range(len(diffs)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    def join(first: int, second: int) -> None:
        a, b = sorted((root(first), root(second)))
        parent[b] = a

    for (side, index), first in owner.items():
        second = owner.get((side, index + 1))
        lines = source.old_lines if side == "-" else source.new_lines
        if second is not None and second != first and _runs_on(
                lines[index], lines[index + 1]):
            join(first, second)

    for section in _section_groups(source):
        members = [i for i, p in enumerate(owned) if p and p <= section]
        for member in members[1:]:
            join(members[0], member)

    groups: Dict[int, List[int]] = {}
    for index in range(len(diffs)):
        groups.setdefault(root(index), []).append(index)
    return [
        diffs[first] if len(members) == 1 else _entry(
            diffs[first], set().union(*(owned[i] for i in members)), source)
        for first, members in groups.items()
    ]


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower())} - _COMMON_WORDS


def _dropped_clause(
    positions: Set[Position], source: SourceChanges
) -> Optional[Position]:
    """
    Find a removed last line that is a whole clause of a reworded sentence:
    "... namespace / and their names will be deprecated." -> "... package."
    """
    old = sorted(i for side, i in positions if side == "-"
                 and source.old_lines[i].strip())
    new = sorted(i for side, i in positions if side == "+"
                 and source.new_lines[i].strip())
    if len(old) < 2 or not new or old[-1] != old[-2] + 1:
        return None
    clause = source.old_lines[old[-1]]
    if not (
        _CLAUSE_START.match(clause)
        and _SENTENCE_END.search(clause.rstrip())
        and _runs_on(source.old_lines[old[-2]], clause)
        and _SENTENCE_END.search(source.new_lines[new[-1]].rstrip())
        and _words(clause)
        and not _words(clause) & _words(
            " ".join(source.new_lines[i] for i in new))
    ):
        return None
    return ("-", old[-1])


def split_dropped_clauses(
    diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Report a removed clause apart from the rewording of its sentence."""
    source = compute_source_changes(
        old_version.get("content") or "", new_version.get("content") or "")
    result = []
    for diff, rows in zip(diffs, assign_positions(diffs, source)):
        positions = set(rows.values())
        clause = _dropped_clause(positions, source)
        if clause is None:
            result.append(diff)
        else:
            result.append(_entry(diff, positions - {clause}, source))
            result.append(_entry(diff, {clause}, source))
    return result
