import os
import difflib
import json
import time
import pickle
import threading
import re
from collections import Counter
from typing import List, Dict, Any, Optional, Tuple
from http.server import HTTPServer, BaseHTTPRequestHandler

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from agent.state import AgentState, RequirementVersion, DiffEntry
from agent.utils import render_html_report, open_in_browser, REASON_DEFINITIONS
from agent.metadata_fetcher import find_line_range
from agent.git_utils import (
    parse_github_url,
    fetch_file_history,
    save_extended_cache_metadata,
    get_local_git_remote,
    get_local_git_author,
    get_local_git_date,
    enrich_version_with_headers
)
from agent.diff_reconciler import resolve_transition_moves_and_hunks
from agent.diff_grouping import merge_fragmented_diffs, split_dropped_clauses
from agent.change_coverage import (
    REFLOW_REASON,
    UNCHANGED_REASON,
    compute_source_changes,
    ensure_state_coverage,
    ensure_transition_coverage,
)

# --- Analysis Models ---


class ChangeAnalysis(BaseModel):
    reason_type: str = Field(
        description=f"One of: {', '.join(REASON_DEFINITIONS.keys())}")
    reason_text: str = Field(description="Explanation for the change")


class SeparatedRequirement(BaseModel):
    requirement_name: str = Field(
        description="Short descriptive name or title summarizing this specific requirement or what it specifies."
    )
    old_content: str = Field(
        default="",
        description="The exact text of this requirement from the old version (from '-' or context lines), or empty string if newly added."
    )
    new_content: str = Field(
        default="",
        description="The exact text of this requirement from the new version (from '+' or context lines), or empty string if deleted."
    )
    diff_text: str = Field(
        description="The unified diff lines (lines starting with '-', '+', or ' ') representing specifically this requirement's change."
    )
    explanation: Optional[str] = Field(
        default="",
        description="Brief explanation of what this requirement addresses and why it is an independent requirement."
    )


class HunkSeparationResult(BaseModel):
    requirements: List[SeparatedRequirement] = Field(
        description="List of individual requirements separated by meaning from the diff."
    )


def _normalize_newlines(text: str) -> str:
    """Normalize line endings. A literal backslash-n is document text: keep it."""
    return (text or "").replace('\r\n', '\n')


def _unescape_llm_newlines(text: str) -> str:
    """Restore line breaks in LLM output that was escaped twice."""
    text = _normalize_newlines(text)
    if '\n' in text:
        return text
    return text.replace('\\r\\n', '\n').replace('\\n', '\n')


def _clean_hunk(hunk: str) -> str:
    """
    Cleans a unified diff hunk by stripping leading and trailing blank lines,
    WITHOUT stripping leading spaces from context lines (which start with ' ').
    Also normalizes line endings.
    """
    if not hunk:
        return ""
    hunk = _normalize_newlines(hunk)
    lines = hunk.splitlines()
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _hunk_has_changes(hunk: str) -> bool:
    """Return whether a hunk changes any non-whitespace content."""
    return bool(_diff_change_lines(hunk))


def _diff_change_lines(diff_text: str) -> List[str]:
    """Return non-empty added/deleted content lines from a parsed hunk."""
    return [
        line for line in diff_text.splitlines()
        if line.startswith(('+', '-'))
        and line[1:].strip()
    ]


def _canonicalize_diff_text(diff_text: str) -> str:
    """Keep diff order stable: deletions first, additions second, context last."""
    if not diff_text:
        return ""
    lines = diff_text.splitlines()
    removed = [l for l in lines if l.startswith('-')]
    added = [l for l in lines if l.startswith('+')]
    context = [l for l in lines if not (
        l.startswith('+') or l.startswith('-'))]
    return "\n".join(removed + added + context).strip()


def _build_unified_diff_from_contents(old_text: str, new_text: str) -> str:
    """Build a content diff so the displayed old and new sides cannot disagree."""
    old_lines = old_text.splitlines(keepends=True) if old_text else []
    new_lines = new_text.splitlines(keepends=True) if new_text else []
    if old_lines and not old_lines[-1].endswith("\n"):
        old_lines[-1] += "\n"
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] += "\n"

    generated_lines = difflib.unified_diff(old_lines, new_lines, n=0)
    content_lines = [
        line.rstrip("\r\n")
        for index, line in enumerate(generated_lines)
        if index >= 3
    ]
    return "\n".join(content_lines)


def _source_excerpt_for_diff(
    diff_text: str,
    content: str,
    side_prefix: str,
    context_lines: int = 2,
) -> str:
    """Return the complete paragraph(s) containing changed lines from one diff side."""
    source_lines = content.splitlines()
    matched_ranges = []
    for line in diff_text.splitlines():
        if line.startswith(("--- ", "+++ ")) or not line.startswith(side_prefix):
            continue
        text = line[1:]
        if not text.strip():
            continue
        line_range = find_line_range(text, content)
        if line_range:
            start, end = line_range
            while start > 1 and source_lines[start - 2].strip():
                start -= 1
            while end < len(source_lines) and source_lines[end].strip():
                end += 1
            matched_ranges.append((start, end))
    if not matched_ranges:
        return ""

    merged_ranges = []
    for start, end in sorted(matched_ranges):
        if merged_ranges and start <= merged_ranges[-1][1]:
            merged_ranges[-1] = (
                merged_ranges[-1][0], max(merged_ranges[-1][1], end)
            )
        else:
            merged_ranges.append((start, end))

    return "\n\n".join(
        "\n".join(
            f"{line_number}: {source_lines[line_number - 1]}"
            for line_number in range(start, end + 1)
        )
        for start, end in merged_ranges
    )


def _diff_is_supported_by_source_hunk(candidate_diff: str, source_hunk: str) -> bool:
    """Reject separator output that turns unchanged context into a reported change."""
    source_changes = {
        line for line in source_hunk.splitlines()
        if (line.startswith("-") and not line.startswith("--- "))
        or (line.startswith("+") and not line.startswith("+++ "))
    }
    candidate_changes = [
        line for line in candidate_diff.splitlines()
        if (line.startswith("-") and not line.startswith("--- "))
        or (line.startswith("+") and not line.startswith("+++ "))
    ]
    return bool(candidate_changes) and all(
        line in source_changes for line in candidate_changes
    )


def _recover_unassigned_diff_changes(
    source_hunk: str,
    requirements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Preserve source changes omitted by semantic separation."""
    source_changes = _diff_change_lines(source_hunk)
    remaining = Counter(source_changes)
    for requirement in requirements:
        for line in _diff_change_lines(requirement.get("diff_text", "")):
            if remaining[line]:
                remaining[line] -= 1

    recovered = []
    current_lines = []

    def flush_group():
        if not current_lines:
            return
        old_lines = [line[1:]
                     for line in current_lines if line.startswith("-")]
        new_lines = [line[1:]
                     for line in current_lines if line.startswith("+")]
        recovered.append({
            "requirement_name": "Unassigned diff content",
            "old_content": "\n".join(old_lines),
            "new_content": "\n".join(new_lines),
            "diff_text": "\n".join(current_lines),
            "explanation": (
                "Preserved source changes not assigned to a separated requirement."
            ),
        })
        current_lines.clear()

    for line in source_hunk.splitlines():
        if line in remaining and remaining[line]:
            current_lines.append(line)
            remaining[line] -= 1
        elif line.startswith(" ") and not line[1:].strip():
            flush_group()
        elif line.startswith(" ") and line[1:].strip():
            flush_group()
    flush_group()
    return recovered


def _keep_unique_source_changes(
    source_hunk: str,
    requirements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Reject overlapping model results so each source change is assigned once."""
    remaining = Counter(_diff_change_lines(source_hunk))
    retained = []
    for requirement in requirements:
        candidate = Counter(
            _diff_change_lines(requirement.get("diff_text", ""))
        )
        if not candidate or any(
            count > remaining[line] for line, count in candidate.items()
        ):
            continue
        retained.append(requirement)
        remaining.subtract(candidate)
    return retained


def _reconcile_source_changes(
    source_hunk: str,
    requirements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Keep each source change exactly once, restoring anything omitted."""
    reconciled = _keep_unique_source_changes(source_hunk, requirements)
    reconciled.extend(
        _recover_unassigned_diff_changes(source_hunk, reconciled)
    )
    line_positions = {}
    source_lines = set(_diff_change_lines(source_hunk))
    for index, line in enumerate(source_hunk.splitlines()):
        if line in source_lines:
            line_positions.setdefault(line, index)
    reconciled.sort(
        key=lambda requirement: min(
            (
                line_positions.get(line, len(line_positions))
                for line in _diff_change_lines(
                    requirement.get("diff_text", "")
                )
            ),
            default=len(line_positions),
        )
    )
    return reconciled


def _merge_mid_sentence_source_splits(
    requirements: List[Dict[str, Any]],
    old_content: str,
    new_content: str,
) -> List[Dict[str, Any]]:
    """Rejoin adjacent same-side results split at a non-sentence source boundary."""
    source_by_prefix = {
        "-": old_content.splitlines(),
        "+": new_content.splitlines(),
    }
    merged = []

    def source_range(
        requirement: Dict[str, Any],
        prefix: str,
    ) -> Optional[List[int]]:
        content = old_content if prefix == "-" else new_content
        return _changed_source_line_range(
            requirement.get("diff_text", ""), content, prefix
        )

    def continues_sentence(left_line: str, right_line: str) -> bool:
        left_text = left_line.rstrip()
        while left_text and left_text[-1] in "\"'”’)]}`*_":
            left_text = left_text[:-1].rstrip()
        if not left_text or left_text.endswith((".", "?", "!")):
            return False
        return bool(right_line.strip())

    for requirement in requirements:
        current = dict(requirement)
        current_changes = _diff_change_lines(current.get("diff_text", ""))
        current_prefixes = {line[0] for line in current_changes}
        if merged and len(current_prefixes) == 1:
            prefix = next(iter(current_prefixes))
            previous = merged[-1]
            previous_changes = _diff_change_lines(
                previous.get("diff_text", "")
            )
            previous_prefixes = {line[0] for line in previous_changes}
            if previous_prefixes == {prefix}:
                lines = source_by_prefix[prefix]
                previous_range = source_range(previous, prefix)
                current_range = source_range(current, prefix)
                if (
                    previous_range
                    and current_range
                    and previous_range[1] + 1 == current_range[0]
                    and current_range[1] <= len(lines)
                    and continues_sentence(
                        lines[previous_range[1] - 1],
                        lines[current_range[0] - 1],
                    )
                ):
                    previous["diff_text"] = "\n".join(
                        line for line in previous_changes + current_changes
                    )
                    previous["old_content"] = (
                        "\n".join(lines[
                            previous_range[0] - 1:current_range[1]
                        ])
                        if prefix == "-" else ""
                    )
                    previous["new_content"] = (
                        "\n".join(lines[
                            previous_range[0] - 1:current_range[1]
                        ])
                        if prefix == "+" else ""
                    )
                    previous["explanation"] = (
                        "Adjacent changed source fragments continue the same "
                        "sentence."
                    )
                    continue
        merged.append(current)

    return merged


def _recover_unassigned_transition_changes(
    source_hunks: List[str],
    transition_diffs: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Recover source change lines omitted across a complete version transition."""
    remaining = Counter(
        line
        for source_hunk in source_hunks
        for line in _diff_change_lines(source_hunk)
    )
    for diff in transition_diffs:
        for line in _diff_change_lines(diff.get("diff_text", "")):
            if remaining[line]:
                remaining[line] -= 1

    recovered = []
    current_lines = []

    def flush_group():
        if not current_lines:
            return
        recovered.append({
            "requirement_name": "Recovered source changes",
            "old_content": "\n".join(
                line[1:] for line in current_lines if line.startswith("-")
            ),
            "new_content": "\n".join(
                line[1:] for line in current_lines if line.startswith("+")
            ),
            "diff_text": "\n".join(current_lines),
            "explanation": (
                "Restored source changes omitted by requirement separation."
            ),
        })
        current_lines.clear()

    for source_hunk in source_hunks:
        for line in source_hunk.splitlines():
            if remaining[line]:
                current_lines.append(line)
                remaining[line] -= 1
            else:
                flush_group()
        flush_group()
    return recovered


def _reconcile_transition_source_changes(
    source_hunks: List[str],
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
    first_diff_id: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Keep each transition source change once and recover anything unassigned."""
    remaining = Counter(
        line
        for source_hunk in source_hunks
        for line in _diff_change_lines(source_hunk)
    )
    reconciled = []
    for diff in transition_diffs:
        retained_lines = []
        for line in (diff.get("diff_text") or "").splitlines():
            if (
                line.startswith(("-", "+"))
                and not line.startswith(("--- ", "+++ "))
                and remaining[line]
            ):
                retained_lines.append(line)
                remaining[line] -= 1

        if not retained_lines:
            continue

        diff["diff_text"] = _canonicalize_diff_text(
            "\n".join(retained_lines)
        )
        for prefix, snippet_key, range_key, version in (
            ("-", "old_content_snippet", "old_line_range", old_version),
            ("+", "new_content_snippet", "new_line_range", new_version),
        ):
            if any(line.startswith(prefix) for line in retained_lines):
                content = version.get("content", "")
                snippet = _source_requirement_text_for_diff(
                    diff["diff_text"], content, prefix
                )
                diff[snippet_key] = snippet or diff.get(snippet_key, "")
                diff[range_key] = find_line_range(
                    diff[snippet_key], content
                ) if diff[snippet_key] else None
            else:
                diff[snippet_key] = ""
                diff[range_key] = None
        reconciled.append(diff)

    next_diff_id = first_diff_id
    for recovered in _recover_unassigned_transition_changes(
        source_hunks, reconciled
    ):
        old_snippet = recovered["old_content"]
        new_snippet = recovered["new_content"]
        reconciled.append({
            "diff_id": next_diff_id,
            "old_version_id": old_version["version_id"],
            "new_version_id": new_version["version_id"],
            "diff_text": recovered["diff_text"],
            "reason_type": "Pending Analysis",
            "reason_text": "Pending...",
            "old_content_snippet": old_snippet,
            "new_content_snippet": new_snippet,
            "old_line_range": find_line_range(
                old_snippet, old_version.get("content", "")
            ) if old_snippet else None,
            "new_line_range": find_line_range(
                new_snippet, new_version.get("content", "")
            ) if new_snippet else None,
            "old_commit_hash": old_version.get("commit_hash"),
            "old_date": old_version.get("date"),
            "new_commit_hash": new_version.get("commit_hash"),
            "new_date": new_version.get("date"),
        })
        next_diff_id += 1

    return reconciled, next_diff_id


def _normalized_requirement_tokens(text: str) -> List[str]:
    """Normalize visible prose so moved text can match across RST markup edits."""
    text = re.sub(
        r":[A-Za-z0-9_-]+:`!?([^`]+)`",
        r"\1",
        text or "",
    )
    text = re.sub(
        r"`([^`<>]+?)\s*<https?://[^>]+>`_",
        r"\1",
        text,
    )
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"`([^`]+)`_?", r"\1", text)
    return _token_list(text)


def _contains_token_sequence(tokens: List[str], sequence: List[str]) -> bool:
    if len(sequence) < 8 or len(sequence) > len(tokens):
        return False
    return any(
        tokens[index:index + len(sequence)] == sequence
        for index in range(len(tokens) - len(sequence) + 1)
    )


def _merge_adjacent_pure_side_changes(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Merge a neighboring pure deletion and pure addition only when they complete the same source paragraph."""
    merged_indexes = set()
    merged = []

    for left_index, left in enumerate(transition_diffs):
        if left_index in merged_indexes:
            continue

        left_old = (left.get("old_content_snippet") or "").strip()
        left_new = (left.get("new_content_snippet") or "").strip()
        if bool(left_old) == bool(left_new):
            merged.append(left)
            continue

        partner_index = None
        for right_index in range(left_index + 1, len(transition_diffs)):
            right = transition_diffs[right_index]
            if right_index in merged_indexes:
                continue
            right_old = (right.get("old_content_snippet") or "").strip()
            right_new = (right.get("new_content_snippet") or "").strip()
            if bool(right_old) == bool(right_new):
                continue
            if bool(left_old) == bool(right_old):
                continue

            old_candidate = left_old if left_old else right_old
            new_candidate = left_new if left_new else right_new
            old_tokens = _normalized_requirement_tokens(old_candidate)
            new_tokens = _normalized_requirement_tokens(new_candidate)
            if not old_tokens or not new_tokens:
                continue
            overlap = difflib.SequenceMatcher(
                None,
                old_tokens,
                new_tokens,
                autojunk=False,
            ).ratio()
            if overlap >= 0.70:
                partner_index = right_index
                break

        if partner_index is None:
            merged.append(left)
            continue

        right = transition_diffs[partner_index]
        old_snippet = left_old or right_old
        new_snippet = left_new or right_new
        left_diff = left.get("diff_text", "")
        right_diff = right.get("diff_text", "")
        combined = dict(right)
        combined["diff_text"] = _canonicalize_diff_text(
            f"{left_diff}\n{right_diff}"
        )
        combined["old_content_snippet"] = old_snippet
        combined["new_content_snippet"] = new_snippet
        combined["old_line_range"] = find_line_range(
            old_snippet, old_version.get("content", "")
        ) if old_snippet else None
        combined["new_line_range"] = find_line_range(
            new_snippet, new_version.get("content", "")
        ) if new_snippet else None
        combined["reason_type"] = "Pending Analysis"
        combined["reason_text"] = "Pending..."
        merged.append(combined)
        merged_indexes.add(left_index)
        merged_indexes.add(partner_index)

    return merged


def _merge_adjacent_pure_deletions(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Rejoin deletion fragments that split one sentence across adjacent source rows."""
    old_content = old_version.get("content", "")
    source_lines = old_content.splitlines()

    def deleted_range(diff: Dict[str, Any]) -> Optional[List[int]]:
        changed_lines = _diff_change_lines(diff.get("diff_text", ""))
        if not changed_lines or any(
            not line.startswith("-") for line in changed_lines
        ):
            return None
        if (diff.get("new_content_snippet") or "").strip():
            return None
        return _changed_source_line_range(
            diff.get("diff_text", ""), old_content, "-"
        )

    def source_start(diff: Dict[str, Any]) -> float:
        line_range = deleted_range(diff) or diff.get("old_line_range")
        return line_range[0] if line_range else float("inf")

    ordered = sorted(transition_diffs, key=source_start)
    merged = []
    index = 0
    while index < len(ordered):
        current = ordered[index]
        current_range = deleted_range(current)
        next_index = index + 1
        while current_range and next_index < len(ordered):
            following = ordered[next_index]
            following_range = deleted_range(following)
            if (
                not following_range
                or current.get("old_version_id")
                != following.get("old_version_id")
                or current.get("new_version_id")
                != following.get("new_version_id")
                or current_range[1] + 1 != following_range[0]
            ):
                break

            last_line = source_lines[current_range[1] - 1].rstrip()
            next_line = source_lines[following_range[0] - 1].lstrip()
            if (
                not next_line
                or re.search(r"[.!?][\"'`)\]]*$", last_line)
                or not (next_line[0].islower() or next_line[0] in ",;:")
            ):
                break

            current_range = [
                current_range[0],
                following_range[1],
            ]
            combined = dict(current)
            combined["diff_text"] = _canonicalize_diff_text(
                "\n".join((
                    current.get("diff_text", ""),
                    following.get("diff_text", ""),
                ))
            )
            combined["old_content_snippet"] = "\n".join(
                source_lines[current_range[0] - 1:current_range[1]]
            )
            combined["new_content_snippet"] = ""
            combined["old_line_range"] = current_range
            combined["new_line_range"] = None
            combined["reason_type"] = "Pending Analysis"
            combined["reason_text"] = "Pending..."
            current = combined
            next_index += 1

        merged.append(current)
        index = next_index if next_index > index + 1 else index + 1

    return merged


def _merge_cross_hunk_moved_text(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Rejoin exact prose moved between hunks instead of reporting a false deletion."""
    removed_indexes = set()

    def changes(diff: Dict[str, Any], prefix: str) -> str:
        return "\n".join(
            line[1:]
            for line in (diff.get("diff_text") or "").splitlines()
            if line.startswith(prefix)
            and not line.startswith(("--- ", "+++ "))
        )

    for source_index, source in enumerate(transition_diffs):
        if source_index in removed_indexes:
            continue
        removed = changes(source, "-")
        added = changes(source, "+")
        if bool(removed.strip()) == bool(added.strip()):
            continue

        source_prefix = "-" if removed.strip() else "+"
        partner_prefix = "+" if source_prefix == "-" else "-"
        if source_prefix == "-":
            source_text = removed
            source_fallback = source.get("old_content_snippet", "")
        else:
            source_text = added
            source_fallback = source.get("new_content_snippet", "")
        source_tokens = _normalized_requirement_tokens(source_text)
        if len(source_tokens) < 8:
            source_tokens = _normalized_requirement_tokens(source_fallback)
        if len(source_tokens) < 8:
            continue

        matching_partners = []
        for partner_index, partner in enumerate(transition_diffs):
            if (
                partner_index == source_index
                or partner_index in removed_indexes
                or not changes(partner, partner_prefix).strip()
            ):
                continue
            partner_tokens = _normalized_requirement_tokens(
                changes(partner, partner_prefix)
            )
            if _contains_token_sequence(partner_tokens, source_tokens):
                matching_partners.append(partner_index)

        if len(matching_partners) != 1:
            continue

        partner = transition_diffs[matching_partners[0]]
        merged_diff_text = _canonicalize_diff_text(
            f"{source.get('diff_text', '')}\n{partner.get('diff_text', '')}"
        )
        old_content = old_version.get("content", "")
        new_content = new_version.get("content", "")
        old_snippet = _source_requirement_text_for_diff(
            merged_diff_text, old_content, "-"
        )
        new_snippet = _source_requirement_text_for_diff(
            merged_diff_text, new_content, "+"
        )
        partner.update({
            "diff_text": merged_diff_text,
            "old_content_snippet": old_snippet or source.get(
                "old_content_snippet", ""
            ) or partner.get("old_content_snippet", ""),
            "new_content_snippet": new_snippet or source.get(
                "new_content_snippet", ""
            ) or partner.get("new_content_snippet", ""),
        })
        partner["old_line_range"] = find_line_range(
            partner["old_content_snippet"], old_content
        ) if partner["old_content_snippet"] else None
        partner["new_line_range"] = find_line_range(
            partner["new_content_snippet"], new_content
        ) if partner["new_content_snippet"] else None
        removed_indexes.add(source_index)

    return [
        diff for index, diff in enumerate(transition_diffs)
        if index not in removed_indexes
    ]


def _transition_diff_order(diff: Dict[str, Any]) -> Tuple[float, float]:
    """Order a transition by its location in the new version, then the old one."""
    new_range = diff.get("new_line_range")
    old_range = diff.get("old_line_range")
    if new_range and len(new_range) == 2:
        return new_range[0], new_range[1]
    if old_range and len(old_range) == 2:
        return old_range[0], old_range[1]
    return (float("inf"), float("inf"))


def _source_passage_for_diff_side(
    diff_text: str,
    content: str,
    side_prefix: str,
    line_range: Optional[List[int]] = None,
) -> Tuple[str, int]:
    """Return the complete source passage containing one side's changed rows."""
    source_lines = content.splitlines()
    changed_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith(side_prefix)
        and not line.startswith(("--- ", "+++ "))
        and line[1:].strip()
    ]
    if not source_lines or not changed_lines:
        return "", 0

    range_start = max(0, line_range[0] - 1) if line_range else 0
    range_end = (
        min(len(source_lines), line_range[1])
        if line_range and len(line_range) == 2
        else len(source_lines)
    )
    indexes = []
    search_start = range_start
    for changed_line in changed_lines:
        exact = [
            index
            for index in range(search_start, range_end)
            if source_lines[index].rstrip() == changed_line.rstrip()
        ]
        if not exact:
            normalized = " ".join(changed_line.split())
            exact = [
                index
                for index in range(search_start, range_end)
                if " ".join(source_lines[index].split()) == normalized
            ]
        if not exact:
            if line_range:
                return _source_passage_for_diff_side(
                    diff_text,
                    content,
                    side_prefix,
                )
            return "", 0
        indexes.append(exact[0])
        search_start = exact[0] + 1

    if not indexes:
        return "", 0

    start = min(indexes)
    end = max(indexes)
    while start > 0 and source_lines[start - 1].strip():
        start -= 1
    while end + 1 < len(source_lines) and source_lines[end + 1].strip():
        end += 1
    return "\n".join(source_lines[start:end + 1]), start


def _diff_side_source_indexes(
    diff_text: str,
    passage: str,
    side_prefix: str,
) -> set:
    """Map changed diff rows to zero-based rows in their source passage."""
    passage_lines = passage.splitlines()
    changed_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith(side_prefix)
        and not line.startswith(("--- ", "+++ "))
        and line[1:].strip()
    ]
    indexes = set()
    search_start = 0
    for changed_line in changed_lines:
        exact = [
            index
            for index in range(search_start, len(passage_lines))
            if passage_lines[index].rstrip() == changed_line.rstrip()
        ]
        if not exact:
            normalized = " ".join(changed_line.split())
            exact = [
                index
                for index in range(search_start, len(passage_lines))
                if " ".join(passage_lines[index].split()) == normalized
            ]
        if exact:
            indexes.add(exact[0])
            search_start = exact[0] + 1
    return indexes


def _diff_contains_changed_source_units(
    diff_text: str,
    old_passage: str,
    new_passage: str,
) -> bool:
    """Return whether this diff owns a changed word or punctuation unit in context."""
    old_units, old_unit_lines = _visible_words_with_source_lines(
        old_passage, include_punctuation=True
    )
    new_units, new_unit_lines = _visible_words_with_source_lines(
        new_passage, include_punctuation=True
    )
    changed_old_lines = set()
    changed_new_lines = set()
    matcher = difflib.SequenceMatcher(
        None, old_units, new_units, autojunk=False
    )
    for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            changed_old_lines.update(old_unit_lines[old_start:old_end])
        if tag in ("insert", "replace"):
            changed_new_lines.update(new_unit_lines[new_start:new_end])

    return bool(
        changed_old_lines.intersection(
            _diff_side_source_indexes(diff_text, old_passage, "-")
        )
        or changed_new_lines.intersection(
            _diff_side_source_indexes(diff_text, new_passage, "+")
        )
    )


def _label_reflow_only_diffs(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Label line-wrap changes that do not own any changed source text."""
    retained = []
    old_content = old_version.get("content", "")
    new_content = new_version.get("content", "")

    for diff in transition_diffs:
        diff_text = diff.get("diff_text", "")
        old_passage, _ = _source_passage_for_diff_side(
            diff_text,
            old_content,
            "-",
            diff.get("old_line_range"),
        )
        new_passage, _ = _source_passage_for_diff_side(
            diff_text,
            new_content,
            "+",
            diff.get("new_line_range"),
        )
        if not old_passage or not new_passage:
            retained.append(diff)
            continue

        if _diff_contains_changed_source_units(
            diff_text, old_passage, new_passage
        ):
            retained.append(diff)
            continue

        old_changed = "\n".join(
            line[1:]
            for line in diff_text.splitlines()
            if line.startswith("-") and not line.startswith("--- ")
        )
        new_changed = "\n".join(
            line[1:]
            for line in diff_text.splitlines()
            if line.startswith("+") and not line.startswith("+++ ")
        )
        if (
            " ".join(old_changed.split())
            != " ".join(new_changed.split())
            and _is_reference_markup_only_change(
                old_changed,
                new_changed,
                old_content,
                new_content,
            )
        ):
            retained.append(diff)
            continue

        diff["reason_type"] = "Non-substantive"
        diff["reason_text"] = REFLOW_REASON
        retained.append(diff)

    return retained


def _label_noop_diffs(
    transition_diffs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop entries without changed text; label those whose text is unchanged."""
    retained = []
    for diff in transition_diffs:
        changed_lines = _diff_change_lines(diff.get("diff_text", ""))
        old_lines = [line[1:]
                     for line in changed_lines if line.startswith("-")]
        new_lines = [line[1:]
                     for line in changed_lines if line.startswith("+")]
        if not changed_lines:
            continue
        if old_lines == new_lines:
            diff["reason_type"] = "Non-substantive"
            diff["reason_text"] = UNCHANGED_REASON
        retained.append(diff)
    return retained


def _source_requirement_text_for_diff(
    diff_text: str,
    content: str,
    side_prefix: str,
) -> str:
    """Return one contiguous source passage for this entry's changed lines."""
    source_lines = content.splitlines()
    if not source_lines:
        return ""

    changed_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith(side_prefix)
        and not line.startswith(("--- ", "+++ "))
        and line[1:].strip()
    ]
    if not changed_lines:
        return ""

    matched_indexes = []
    search_start = 0
    for changed_line in changed_lines:
        normalized = " ".join(changed_line.split())
        matches = [
            index
            for index in range(search_start, len(source_lines))
            if " ".join(source_lines[index].split()) == normalized
        ]
        if not matches:
            matches = [
                index
                for index in range(len(source_lines))
                if " ".join(source_lines[index].split()) == normalized
            ]
        if matches:
            match = matches[0]
            matched_indexes.append(match)
            search_start = match + 1
            continue

        line_range = find_line_range(changed_line, content)
        if line_range:
            match = line_range[0] - 1
            matched_indexes.append(match)
            search_start = match + 1

    if not matched_indexes:
        return ""

    first_index = min(matched_indexes)
    paragraph_start = first_index
    paragraph_end = first_index
    while paragraph_start > 0 and source_lines[paragraph_start - 1].strip():
        paragraph_start -= 1
    while (
        paragraph_end + 1 < len(source_lines)
        and source_lines[paragraph_end + 1].strip()
    ):
        paragraph_end += 1

    passage_indexes = [
        index for index in matched_indexes
        if paragraph_start <= index <= paragraph_end
    ]
    return "\n".join(
        source_lines[min(passage_indexes):max(passage_indexes) + 1]
    )


def _source_context_for_diff(
    diff_text: str,
    content: str,
    side_prefix: str,
    line_range: Optional[List[int]],
    context_lines: int = 2,
    max_paragraph_lines: int = 20,
    comparison_lines: Optional[List[str]] = None,
    changed_line_numbers: Optional[List[int]] = None,
) -> List[Optional[Dict[str, Any]]]:
    """Return nearby source rows, marking only the changed rows for this diff."""
    source_lines = content.splitlines()
    if not source_lines:
        return []

    changed_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith(side_prefix)
        and not line.startswith(("--- ", "+++ "))
        and line[1:].strip()
    ]
    if line_range and len(line_range) == 2:
        search_start = max(0, line_range[0] - 1)
        search_end = min(len(source_lines), line_range[1])
        if search_start >= search_end:
            search_start, search_end = 0, len(source_lines)
    else:
        search_start, search_end = 0, len(source_lines)

    changed_indexes = set()
    next_search_start = search_start
    for changed_line in changed_lines:
        normalized_change = " ".join(changed_line.split())

        def find_candidates(start: int, end: int, normalized: bool = False):
            return [
                candidate
                for candidate in range(start, end)
                if (
                    " ".join(source_lines[candidate].split())
                    == normalized_change
                    if normalized
                    else source_lines[candidate].rstrip()
                    == changed_line.rstrip()
                )
            ]

        candidates = find_candidates(next_search_start, search_end)
        if not candidates and next_search_start > search_start:
            candidates = find_candidates(search_start, next_search_start)
        if not candidates:
            candidates = find_candidates(
                search_start, search_end, normalized=True
            )
        if not candidates:
            candidates = find_candidates(
                0, len(source_lines)
            ) or find_candidates(
                0, len(source_lines), normalized=True
            )
        if not candidates:
            continue

        anchor = search_start if line_range and len(
            line_range) == 2 else next_search_start
        forward_candidates = [
            candidate for candidate in candidates
            if candidate >= next_search_start
        ]
        match = min(
            forward_candidates or candidates,
            key=lambda candidate: abs(candidate - anchor),
        )
        changed_indexes.add(match)
        next_search_start = match + 1

    if changed_line_numbers:
        # Known positions are exact, unlike the text matches above.
        changed_indexes = {number - 1 for number in changed_line_numbers}

    anchor_indexes = set(changed_indexes)
    if not anchor_indexes and line_range and len(line_range) == 2:
        anchor_start = max(0, line_range[0] - 1)
        anchor_end = min(len(source_lines), line_range[1])
        anchor_indexes.update(range(anchor_start, anchor_end))
    if not anchor_indexes:
        return []

    context_ranges = []
    heading_gaps = {}
    for index in sorted(anchor_indexes):
        paragraph_start = index
        paragraph_end = index
        while paragraph_start > 0 and source_lines[paragraph_start - 1].strip():
            paragraph_start -= 1
        while paragraph_end + 1 < len(source_lines) and source_lines[paragraph_end + 1].strip():
            paragraph_end += 1

        if paragraph_end - paragraph_start + 1 > max_paragraph_lines:
            paragraph_start = max(0, index - context_lines)
            paragraph_end = min(
                len(source_lines) - 1, index + context_lines
            )
        else:
            paragraph_start = max(0, paragraph_start - context_lines)
            paragraph_end = min(
                len(source_lines) - 1, paragraph_end + context_lines
            )

        heading_start = None
        heading_end = None
        for candidate in range(
            index - 1, max(-1, index - 81), -1
        ):
            candidate_text = source_lines[candidate].strip()
            if re.match(r"#{1,6}\s+\S", candidate_text):
                heading_start = candidate
                heading_end = candidate
                break
            if candidate + 1 < len(source_lines):
                underline = source_lines[candidate + 1].strip()
                if (
                    candidate_text
                    and len(underline) >= len(candidate_text)
                    and len(underline) >= 2
                    and len(set(underline)) == 1
                    and underline[0] in "=-~^'\"`:+*#<>_"
                ):
                    heading_start = candidate
                    heading_end = candidate + 1
                    break
        if heading_start is not None:
            gap_end = max(heading_end + 1, paragraph_start)
            if gap_end > heading_end + 1:
                gap_start = heading_end + 1
                heading_gaps[gap_start] = min(
                    heading_gaps.get(gap_start, gap_end),
                    gap_end,
                )
            paragraph_start = min(paragraph_start, heading_start)
        context_ranges.append((paragraph_start, paragraph_end))

    merged_ranges = []
    for start, end in context_ranges:
        if merged_ranges and start <= merged_ranges[-1][1] + 1:
            merged_ranges[-1] = (
                merged_ranges[-1][0], max(merged_ranges[-1][1], end)
            )
        else:
            merged_ranges.append((start, end))

    context_rows: List[Optional[Dict[str, Any]]] = []
    for start, end in merged_ranges:
        if context_rows:
            context_rows.append(None)
        index = start
        while index <= end:
            if index in heading_gaps:
                # Never elide a changed row that lies between heading and paragraph.
                gap_end = min(
                    [heading_gaps[index]]
                    + [i for i in changed_indexes if i >= index]
                )
                if gap_end > index:
                    context_rows.append({
                        "text": "",
                        "is_current_diff": False,
                        "is_context_gap": True,
                    })
                    index = gap_end
                    continue
            context_rows.append({
                "line_number": index + 1,
                "text": source_lines[index],
                "is_current_diff": index in changed_indexes,
            })
            index += 1

    if comparison_lines:
        token_pattern = re.compile(r"[^\W_]+|_|[^\w\s]", re.UNICODE)
        source_tokens = []
        token_lines = []
        for line_index, line in enumerate(source_lines):
            line_tokens = token_pattern.findall(line)
            source_tokens.extend(line_tokens)
            token_lines.extend([line_index] * len(line_tokens))

        anchor_index = (
            max(0, (line_range[0] + line_range[1] - 2) // 2)
            if line_range and len(line_range) == 2
            else min(anchor_indexes)
        )
        comparison_indexes = set()
        for comparison_line in comparison_lines:
            target_tokens = token_pattern.findall(comparison_line)
            if len(target_tokens) < 2:
                continue
            matches = [
                start
                for start in range(len(source_tokens) - len(target_tokens) + 1)
                if source_tokens[start:start + len(target_tokens)]
                == target_tokens
            ]
            if not matches:
                continue
            match_start = min(
                matches,
                key=lambda start: abs(token_lines[start] - anchor_index),
            )
            match_end = match_start + len(target_tokens) - 1
            comparison_indexes.update(
                range(token_lines[match_start], token_lines[match_end] + 1)
            )

        group = []
        previous_index = None
        for comparison_index in sorted(comparison_indexes):
            if (
                previous_index is not None
                and comparison_index != previous_index + 1
            ):
                if context_rows:
                    context_rows.append(None)
                context_rows.extend(
                    {
                        "line_number": index + 1,
                        "text": source_lines[index],
                        "is_current_diff": False,
                        "is_comparison_only": True,
                    }
                    for index in group
                )
                group = []
            group.append(comparison_index)
            previous_index = comparison_index
        if group:
            if context_rows:
                context_rows.append(None)
            context_rows.extend(
                {
                    "line_number": index + 1,
                    "text": source_lines[index],
                    "is_current_diff": False,
                    "is_comparison_only": True,
                }
                for index in group
            )
    return context_rows


def _restore_reflowed_continuation(
    old_text: str,
    new_text: str,
    old_content: str,
    new_content: str,
    old_range: Optional[List[int]],
    new_range: Optional[List[int]],
) -> Tuple[str, str, Optional[List[int]], Optional[List[int]]]:
    """Retain a source line on both sides when a line-wrap shift obscured it."""
    old_lines = old_content.splitlines()
    new_lines = new_content.splitlines()
    if not old_range or not new_range:
        return old_text, new_text, old_range, new_range

    old_span = old_range[1] - old_range[0] + 1
    new_span = new_range[1] - new_range[0] + 1
    if abs(old_span - new_span) != 1:
        return old_text, new_text, old_range, new_range

    if old_span < new_span:
        short_content, short_range = old_content, old_range
        long_range = new_range
        short_text, long_lines = old_text, new_lines
        short_is_old = True
    else:
        short_content, short_range = new_content, new_range
        long_range = old_range
        short_text, long_lines = new_text, old_lines
        short_is_old = False

    short_source_lines = short_content.splitlines()
    short_index = short_range[1]
    long_index = long_range[0] - 1 + (short_range[1] - short_range[0] + 1)
    if short_index >= len(short_source_lines) or long_index >= len(long_lines):
        return old_text, new_text, old_range, new_range

    adjacent_line = short_source_lines[short_index]
    wrapped_line = long_lines[long_index]
    adjacent_norm = _normalize_for_similarity(adjacent_line)
    wrapped_norm = _normalize_for_similarity(wrapped_line)
    if not adjacent_norm or not wrapped_norm:
        return old_text, new_text, old_range, new_range
    if difflib.SequenceMatcher(None, adjacent_norm, wrapped_norm).ratio() < 0.75:
        return old_text, new_text, old_range, new_range

    expanded_text = f"{short_text.rstrip()}\n{adjacent_line}"
    if short_is_old:
        old_text = expanded_text
        old_range = find_line_range(old_text, old_content)
    else:
        new_text = expanded_text
        new_range = find_line_range(new_text, new_content)
    return old_text, new_text, old_range, new_range


def _rst_link_fragments(
    text: str,
    reference_targets: Dict[str, str],
) -> List[Dict[str, str]]:
    """Extract visible labels and source markup for inline RST references."""
    links = []
    patterns = (
        (
            "direct",
            re.compile(r"`([^`<>]+?)\s*<(https?://[^>]+)>`_"),
        ),
        (
            "alias",
            re.compile(r"`([^`<>]+)`_"),
        ),
        (
            "role",
            re.compile(r":[A-Za-z0-9_-]+:`!?([^`<>]+?)(?:\s*<([^>]+)>)?`"),
        ),
    )
    for kind, pattern in patterns:
        for match in pattern.finditer(text or ""):
            label = " ".join(match.group(1).split())
            if not label:
                continue
            destination = (
                match.group(2)
                if kind == "direct"
                else reference_targets.get(label.casefold(), "")
                if kind == "alias"
                else match.group(2) if match.lastindex and match.lastindex > 1
                else ""
            )
            links.append({
                "kind": kind,
                "label": label,
                "normalized_label": label.casefold(),
                "destination": (destination or "").rstrip(".,"),
                "markup": match.group(0),
            })
    return links


def _normalized_link_destination(destination: str) -> str:
    destination = (destination or "").rstrip(".,")
    path = re.sub(r"[?#].*$", "", destination)
    name = path.rstrip("/").rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".html") else name


def _same_rst_link_destination(
    old_link: Dict[str, str],
    new_link: Dict[str, str],
) -> bool:
    old_destination = old_link.get("destination", "")
    new_destination = new_link.get("destination", "")
    if not old_destination or not new_destination:
        return True
    if old_destination == new_destination:
        return True
    if {old_link.get("kind"), new_link.get("kind")} == {"direct", "role"}:
        return (
            _normalized_link_destination(old_destination)
            == _normalized_link_destination(new_destination)
        )
    return False


def _rst_reference_targets(content: str) -> Dict[str, str]:
    return {
        " ".join(match.group(1).split()).casefold(): match.group(2).rstrip(".,")
        for line in (content or "").splitlines()
        if (match := re.match(r"\s*\.\.\s+_([^:]+):\s*(\S+)", line))
    }


def _reference_markup_line_indexes(
    text: str,
    links: List[Dict[str, str]],
) -> Dict[int, List[Tuple[int, int]]]:
    line_offsets = []
    offset = 0
    for line in text.splitlines(keepends=True):
        line_offsets.append((offset, offset + len(line.rstrip("\r\n"))))
        offset += len(line)

    covered = {}
    search_from = 0
    for link in links:
        start = text.find(link["markup"], search_from)
        if start < 0:
            start = text.find(link["markup"])
        if start < 0:
            continue
        end = start + len(link["markup"])
        search_from = end
        for index, (line_start, line_end) in enumerate(line_offsets):
            overlap_start = max(start, line_start)
            overlap_end = min(end, line_end)
            if overlap_start < overlap_end:
                covered.setdefault(index, []).append((
                    overlap_start - line_start,
                    overlap_end - line_start,
                ))
    return covered


def _is_reference_only_line(
    line: str,
    spans: List[Tuple[int, int]],
) -> bool:
    covered = [False] * len(line)
    for start, end in spans:
        for index in range(max(start, 0), min(end, len(line))):
            covered[index] = True
    remainder = "".join(
        character
        for index, character in enumerate(line)
        if not covered[index]
    )
    return not any(character.isalnum() for character in remainder)


def _visible_words_with_source_lines(
    text: str,
    include_punctuation: bool = False,
) -> Tuple[List[str], List[int]]:
    patterns = (
        re.compile(r"`([^`<>]+?)\s*<(?:https?://)?[^>]+>`_"),
        re.compile(r"`([^`<>]+)`_"),
        re.compile(r":[A-Za-z0-9_-]+:`!?([^`<>]+?)(?:\s*<[^>]+>)?`"),
        re.compile(r"``([^`]+)``"),
    )
    matches = sorted(
        (
            (match.start(), match.end(), match.group(1))
            for pattern in patterns
            for match in pattern.finditer(text or "")
        ),
        key=lambda item: (item[0], -(item[1] - item[0])),
    )
    visible_chars = []
    source_line_by_char = []
    cursor = 0

    def append_source_fragment(fragment: str, source_start: int) -> None:
        visible_chars.extend(fragment)
        source_line_by_char.extend(
            (text or "").count("\n", 0, source_start + offset)
            for offset in range(len(fragment))
        )

    for start, end, label in matches:
        if start < cursor:
            continue
        append_source_fragment((text or "")[cursor:start], cursor)
        label_start = start + (text or "")[start:end].find(label)
        append_source_fragment(label, label_start)
        cursor = end
    append_source_fragment((text or "")[cursor:], cursor)

    visible_text = "".join(visible_chars)
    words = []
    word_lines = []
    token_pattern = r"\w+|[^\w\s]" if include_punctuation else r"\w+"
    for match in re.finditer(token_pattern, visible_text):
        words.append(match.group(0).casefold())
        word_lines.append(source_line_by_char[match.start()])
    return words, word_lines


def _semantic_changed_source_lines(
    old_text: str,
    new_text: str,
    old_diff_text: str,
    new_diff_text: str,
) -> Tuple[List[str], List[str]]:
    old_words, old_word_lines = _visible_words_with_source_lines(old_text)
    new_words, new_word_lines = _visible_words_with_source_lines(new_text)
    old_changed_indexes = set()
    new_changed_indexes = set()
    matcher = difflib.SequenceMatcher(
        None, old_words, new_words, autojunk=False
    )
    for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            old_changed_indexes.update(
                old_word_lines[old_start:old_end]
            )
        if tag in ("insert", "replace"):
            new_changed_indexes.update(
                new_word_lines[new_start:new_end]
            )

    def changed_payloads(diff_text: str, prefix: str) -> List[str]:
        return [
            line[1:]
            for line in diff_text.splitlines()
            if line.startswith(prefix)
            and not line.startswith(("--- ", "+++ "))
            and line[1:].strip()
        ]

    def retain_changed_rows(
        source_text: str,
        changed_indexes: set,
        diff_text: str,
        prefix: str,
    ) -> List[str]:
        available = Counter(changed_payloads(diff_text, prefix))
        retained = []
        for line_index, line in enumerate((source_text or "").splitlines()):
            if line_index not in changed_indexes or not available[line]:
                continue
            retained.append(line)
            available[line] -= 1
        return retained

    return (
        retain_changed_rows(
            old_text, old_changed_indexes, old_diff_text, "-"
        ),
        retain_changed_rows(
            new_text, new_changed_indexes, new_diff_text, "+"
        ),
    )


def _changed_source_line_range(
    diff_text: str,
    content: str,
    side_prefix: str,
) -> Optional[List[int]]:
    source_lines = content.splitlines()
    changed_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith(side_prefix)
        and not line.startswith(("--- ", "+++ "))
        and line[1:].strip()
    ]
    matched_indexes = []
    next_start = 0
    for changed_line in changed_lines:
        exact = [
            index for index in range(next_start, len(source_lines))
            if source_lines[index].rstrip() == changed_line.rstrip()
        ]
        if not exact:
            normalized = " ".join(changed_line.split())
            exact = [
                index for index, source_line in enumerate(source_lines)
                if " ".join(source_line.split()) == normalized
            ]
        if exact:
            matched_indexes.append(exact[0])
            next_start = exact[0] + 1
    if not matched_indexes:
        return None
    return [min(matched_indexes) + 1, max(matched_indexes) + 1]


def _split_inline_rst_reference_line_changes(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
    first_new_diff_id: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Create a reference-only diff while retaining complete source rows."""
    old_targets = _rst_reference_targets(old_version.get("content", ""))
    new_targets = _rst_reference_targets(new_version.get("content", ""))
    split_diffs = []
    reference_entries = []

    for diff in transition_diffs:
        lines = (diff.get("diff_text") or "").splitlines()
        old_indexes = [
            index for index, line in enumerate(lines)
            if line.startswith("-") and not line.startswith("--- ")
        ]
        new_indexes = [
            index for index, line in enumerate(lines)
            if line.startswith("+") and not line.startswith("+++ ")
        ]
        old_text = "\n".join(lines[index][1:] for index in old_indexes)
        new_text = "\n".join(lines[index][1:] for index in new_indexes)
        old_links = _rst_link_fragments(old_text, old_targets)
        new_links = _rst_link_fragments(new_text, new_targets)
        matched_old = []
        matched_new = []
        used_new = set()

        for old_link in old_links:
            for new_index, new_link in enumerate(new_links):
                if new_index in used_new:
                    continue
                if (
                    old_link["normalized_label"] != new_link["normalized_label"]
                    or old_link["markup"] == new_link["markup"]
                    or not _same_rst_link_destination(old_link, new_link)
                ):
                    continue
                matched_old.append(old_link)
                matched_new.append(new_link)
                used_new.add(new_index)
                break

        if not matched_old:
            split_diffs.append(diff)
            continue

        old_spans = _reference_markup_line_indexes(old_text, matched_old)
        new_spans = _reference_markup_line_indexes(new_text, matched_new)
        old_selected = {
            old_indexes[index] for index in old_spans
            if index < len(old_indexes)
        }
        new_selected = {
            new_indexes[index] for index in new_spans
            if index < len(new_indexes)
        }
        if not old_selected and not new_selected:
            split_diffs.append(diff)
            continue

        semantic_old_lines, semantic_new_lines = (
            _semantic_changed_source_lines(
                diff.get("old_content_snippet") or old_text,
                diff.get("new_content_snippet") or new_text,
                diff["diff_text"],
                diff["diff_text"],
            )
        )
        if not semantic_old_lines and not semantic_new_lines:
            split_diffs.append(diff)
            continue

        semantic_old_counts = Counter(semantic_old_lines)
        semantic_new_counts = Counter(semantic_new_lines)
        semantic_old_diff_lines = []
        semantic_new_diff_lines = []
        reference_old_diff_lines = []
        reference_new_diff_lines = []

        for index in old_indexes:
            payload = lines[index][1:]
            semantic_changed = semantic_old_counts[payload] > 0
            if semantic_changed:
                semantic_old_diff_lines.append(lines[index])
                semantic_old_counts[payload] -= 1
            if index in old_selected:
                reference_old_diff_lines.append(lines[index])
            elif not semantic_changed:
                semantic_old_diff_lines.append(lines[index])
        for index in new_indexes:
            payload = lines[index][1:]
            semantic_changed = semantic_new_counts[payload] > 0
            if semantic_changed:
                semantic_new_diff_lines.append(lines[index])
                semantic_new_counts[payload] -= 1
            if index in new_selected:
                reference_new_diff_lines.append(lines[index])
            elif not semantic_changed:
                semantic_new_diff_lines.append(lines[index])

        if not semantic_old_diff_lines and not semantic_new_diff_lines:
            split_diffs.append(diff)
            continue

        reference_lines = (
            reference_old_diff_lines + reference_new_diff_lines
        )
        semantic_lines = semantic_old_diff_lines + semantic_new_diff_lines
        reference_text = "\n".join(reference_lines)
        reference_old = "\n".join(
            line[1:] for line in reference_old_diff_lines
        )
        reference_new = "\n".join(
            line[1:] for line in reference_new_diff_lines
        )
        reference_entries.append({
            "diff_id": first_new_diff_id + len(reference_entries),
            "old_version_id": diff.get("old_version_id"),
            "new_version_id": diff.get("new_version_id"),
            "diff_text": reference_text,
            "reason_type": "Non-substantive",
            "reason_text": (
                "The reference markup changed while retaining its visible "
                "label and destination."
            ),
            "old_content_snippet": reference_old,
            "new_content_snippet": reference_new,
            "old_line_range": _changed_source_line_range(
                reference_text, old_version.get("content", ""), "-"
            ),
            "new_line_range": _changed_source_line_range(
                reference_text, new_version.get("content", ""), "+"
            ),
            "old_commit_hash": diff.get("old_commit_hash"),
            "old_date": diff.get("old_date"),
            "new_commit_hash": diff.get("new_commit_hash"),
            "new_date": diff.get("new_date"),
        })

        diff["diff_text"] = "\n".join(semantic_lines)
        if _diff_change_lines(diff["diff_text"]):
            diff["old_content_snippet"] = "\n".join(
                line[1:] for line in semantic_old_diff_lines
                if line.startswith("-") and not line.startswith("--- ")
            )
            diff["new_content_snippet"] = "\n".join(
                line[1:] for line in semantic_new_diff_lines
                if line.startswith("+") and not line.startswith("+++ ")
            )
            diff["old_line_range"] = _changed_source_line_range(
                diff["diff_text"], old_version.get("content", ""), "-"
            )
            diff["new_line_range"] = _changed_source_line_range(
                diff["diff_text"], new_version.get("content", ""), "+"
            )
            diff["reference_markup_split"] = True
            split_diffs.append(diff)

    if not reference_entries:
        return transition_diffs, first_new_diff_id

    split_diffs.extend(reference_entries)
    return split_diffs, first_new_diff_id + len(reference_entries)


def _split_heading_formatting_changes(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
    first_new_diff_id: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Separate heading-decoration edits from changes to heading text."""

    def is_underline(text: str) -> bool:
        underline = text.strip()
        return (
            len(underline) >= 3
            and len(set(underline)) == 1
            and not underline[0].isalnum()
            and not underline[0].isspace()
        )

    inline_heading_pattern = re.compile(
        r"^\s*(#{1,6}|([^\w\s])\2{1,5})\s+(.+?)\s*$"
    )

    def find_heading_underlines(
        diff_text: str,
        content: str,
        prefix: str,
        line_range: Optional[List[int]],
    ):
        source_lines = content.splitlines()
        matches = []
        next_source_index = 0
        range_start = max(0, line_range[0] - 1) if line_range else 0
        range_end = (
            min(len(source_lines), line_range[1])
            if line_range and len(line_range) == 2
            else len(source_lines)
        )
        for diff_index, line in enumerate(diff_text.splitlines()):
            if (
                not line.startswith(prefix)
                or line.startswith(("--- ", "+++ "))
            ):
                continue
            payload = line[1:]
            source_indexes = [
                index for index in range(
                    max(next_source_index, range_start), range_end
                )
                if source_lines[index].rstrip() == payload.rstrip()
            ]
            if not source_indexes:
                normalized = " ".join(payload.split())
                source_indexes = [
                    index
                    for index, source_line in enumerate(source_lines)
                    if " ".join(source_line.split()) == normalized
                ]
            if not source_indexes:
                continue
            source_index = source_indexes[0]
            next_source_index = source_index + 1
            source_line = source_lines[source_index].strip()
            inline_heading = inline_heading_pattern.fullmatch(source_line)
            if inline_heading:
                title = inline_heading.group(3).strip()
                kind = "inline"
            elif (
                source_index > 0
                and is_underline(source_line)
                and source_lines[source_index - 1].strip()
            ):
                title = source_lines[source_index - 1].strip()
                kind = "underline"
            else:
                continue
            matches.append({
                "diff_index": None,
                "line_index": diff_index,
                "line": line,
                "source_index": source_index,
                "title": title,
                "kind": kind,
            })
        return matches

    old_decorations = []
    new_decorations = []
    for diff_index, diff in enumerate(transition_diffs):
        for match in find_heading_underlines(
            diff.get("diff_text", ""),
            old_version.get("content", ""),
            "-",
            diff.get("old_line_range"),
        ):
            match["diff_index"] = diff_index
            old_decorations.append(match)
        for match in find_heading_underlines(
            diff.get("diff_text", ""),
            new_version.get("content", ""),
            "+",
            diff.get("new_line_range"),
        ):
            match["diff_index"] = diff_index
            new_decorations.append(match)

    paired_decorations = []
    used_new_indexes = set()
    for old_match in old_decorations:
        old_title = " ".join(old_match["title"].casefold().split())
        candidates = []
        for new_index, new_match in enumerate(new_decorations):
            if new_index in used_new_indexes:
                continue
            if old_match["kind"] != new_match["kind"]:
                continue
            new_title = " ".join(new_match["title"].casefold().split())
            if old_match["kind"] == "inline" and old_title != new_title:
                continue
            title_similarity = difflib.SequenceMatcher(
                None, old_title, new_title, autojunk=False
            ).ratio()
            diff_distance = abs(
                old_match["diff_index"] - new_match["diff_index"]
            )
            if diff_distance == 0 or (
                diff_distance == 1 and title_similarity >= 0.5
            ):
                candidates.append((
                    title_similarity,
                    -diff_distance,
                    -abs(old_match["source_index"] -
                         new_match["source_index"]),
                    new_index,
                ))
        if candidates:
            new_index = max(candidates)[-1]
            used_new_indexes.add(new_index)
            paired_decorations.append((
                old_match,
                new_decorations[new_index],
            ))

    if not paired_decorations:
        return transition_diffs, first_new_diff_id

    removed_lines = {}
    formatting_diffs = []
    for old_match, new_match in paired_decorations:
        removed_lines.setdefault(old_match["diff_index"], set()).add(
            old_match["line_index"]
        )
        removed_lines.setdefault(new_match["diff_index"], set()).add(
            new_match["line_index"]
        )
        formatting_diff_text = "\n".join((
            old_match["line"],
            new_match["line"],
        ))
        formatting_diffs.append({
            "diff_id": first_new_diff_id + len(formatting_diffs),
            "old_version_id": old_version.get("version_id"),
            "new_version_id": new_version.get("version_id"),
            "diff_text": formatting_diff_text,
            "reason_type": "Non-substantive",
            "reason_text": (
                "The changed line only alters heading decoration, so this is "
                "a formatting-only edit."
            ),
            "old_content_snippet": old_match["line"][1:],
            "new_content_snippet": new_match["line"][1:],
            "old_line_range": [
                old_match["source_index"] + 1,
                old_match["source_index"] + 1,
            ],
            "new_line_range": [
                new_match["source_index"] + 1,
                new_match["source_index"] + 1,
            ],
            "old_commit_hash": transition_diffs[
                old_match["diff_index"]
            ].get("old_commit_hash"),
            "old_date": transition_diffs[
                old_match["diff_index"]
            ].get("old_date"),
            "new_commit_hash": transition_diffs[
                new_match["diff_index"]
            ].get("new_commit_hash"),
            "new_date": transition_diffs[
                new_match["diff_index"]
            ].get("new_date"),
        })

    retained_diffs = []
    for diff_index, diff in enumerate(transition_diffs):
        removed = removed_lines.get(diff_index, set())
        if not removed:
            retained_diffs.append(diff)
            continue
        remaining_lines = [
            line
            for line_index, line in enumerate(
                (diff.get("diff_text") or "").splitlines()
            )
            if line_index not in removed
        ]
        diff["diff_text"] = "\n".join(remaining_lines)
        if not _diff_change_lines(diff["diff_text"]):
            continue
        old_content = old_version.get("content", "")
        new_content = new_version.get("content", "")
        diff["old_content_snippet"] = (
            _source_requirement_text_for_diff(
                diff["diff_text"], old_content, "-"
            )
        )
        diff["new_content_snippet"] = (
            _source_requirement_text_for_diff(
                diff["diff_text"], new_content, "+"
            )
        )
        diff["old_line_range"] = _changed_source_line_range(
            diff["diff_text"], old_content, "-"
        )
        diff["new_line_range"] = _changed_source_line_range(
            diff["diff_text"], new_content, "+"
        )
        retained_diffs.append(diff)

    retained_diffs.extend(formatting_diffs)
    return retained_diffs, first_new_diff_id + len(formatting_diffs)


def _heading_at_source_line(
    source_lines: List[str],
    line_index: int,
) -> Optional[Tuple[str, int, int]]:
    """Return heading text and its zero-based source range, independent of markup."""
    if not 0 <= line_index < len(source_lines):
        return None

    text = source_lines[line_index].strip()
    inline_heading = re.fullmatch(
        r"(?:#{1,6}|([^\w\s])\1{1,5})\s+(.+?)\s*#*\s*",
        text,
    )
    if inline_heading:
        return inline_heading.group(2).strip(), line_index, line_index

    def is_underline(value: str) -> bool:
        underline = value.strip()
        return (
            len(underline) >= 3
            and len(set(underline)) == 1
            and not underline[0].isalnum()
            and not underline[0].isspace()
        )

    if is_underline(text):
        if line_index == 0:
            return None
        title = source_lines[line_index - 1].strip()
        if title and any(character.isalnum() for character in title):
            return title, line_index - 1, line_index

    if line_index + 1 < len(source_lines) and is_underline(
        source_lines[line_index + 1]
    ):
        if text and any(character.isalnum() for character in text):
            return text, line_index, line_index + 1
    return None


def _is_whole_section_removal(
    diff: Dict[str, Any],
    old_content: str,
    new_content: str,
) -> bool:
    """
    Return whether the diff removes a complete section (heading and all of its
    body) and nothing is written in its place.
    """
    removed = {number - 1 for number in diff.get("old_changed_lines") or []}
    if not removed or diff.get("new_changed_lines"):
        return False

    # An addition within the same edit would be a replacement, not a removal.
    source = compute_source_changes(old_content, new_content)
    for block in source.blocks:
        if any(side == "-" and index in removed for side, index in block) and any(
            side == "+" and source.text((side, index)).strip()
            for side, index in block
        ):
            return False

    old_lines, new_lines = source.old_lines, source.new_lines
    headings = [
        heading for index in range(len(old_lines))
        if (heading := _heading_at_source_line(old_lines, index))
        and heading[1] == index
    ]
    new_titles = {
        heading[0].casefold()
        for index in range(len(new_lines))
        if (heading := _heading_at_source_line(new_lines, index))
    }
    for position, (title, start, end) in enumerate(headings):
        next_start = (
            headings[position + 1][1]
            if position + 1 < len(headings) else len(old_lines)
        )
        body = [i for i in range(end + 1, next_start) if old_lines[i].strip()]
        if (
            body
            and title.casefold() not in new_titles
            and {start, *body} <= removed
        ):
            return True
    return False


def _section_title_for_range(
    content: str,
    line_range: Optional[List[int]],
) -> str:
    """Find the nearest preceding text heading for a source range."""
    if not line_range or len(line_range) != 2:
        return ""
    source_lines = content.splitlines()
    start_index = max(0, line_range[0] - 1)
    for line_index in range(start_index, -1, -1):
        heading = _heading_at_source_line(source_lines, line_index)
        if heading and heading[1] <= start_index:
            return " ".join(heading[0].casefold().split())
    return ""


def _merge_heading_body_changes(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Keep a changed heading with its immediately following changed body passage."""
    merged_indexes = set()
    merged_diffs = []
    versions = {
        "-": old_version,
        "+": new_version,
    }

    for heading_index, heading_diff in enumerate(transition_diffs):
        if heading_index in merged_indexes:
            continue
        heading_lines = _diff_change_lines(
            heading_diff.get("diff_text", "")
        )
        if not heading_lines:
            continue
        prefixes = {line[0] for line in heading_lines}
        if len(prefixes) != 1:
            continue
        prefix = next(iter(prefixes))
        version = versions[prefix]
        content = version.get("content", "")
        heading_range = heading_diff.get(
            "old_line_range" if prefix == "-" else "new_line_range"
        ) or _changed_source_line_range(
            heading_diff.get("diff_text", ""), content, prefix
        )
        if not heading_range:
            continue
        source_lines = content.splitlines()
        heading = _heading_at_source_line(
            source_lines, heading_range[0] - 1
        )
        if not heading:
            continue
        _, heading_start, heading_end = heading

        candidates = []
        for body_index, body_diff in enumerate(transition_diffs):
            if body_index == heading_index or body_index in merged_indexes:
                continue
            if (
                heading_diff.get("old_version_id")
                != body_diff.get("old_version_id")
                or heading_diff.get("new_version_id")
                != body_diff.get("new_version_id")
            ):
                continue
            body_lines = _diff_change_lines(
                body_diff.get("diff_text", "")
            )
            if not body_lines or any(line[0] != prefix for line in body_lines):
                continue
            body_range = body_diff.get(
                "old_line_range" if prefix == "-" else "new_line_range"
            ) or _changed_source_line_range(
                body_diff.get("diff_text", ""), content, prefix
            )
            if not body_range or body_range[0] <= heading_end + 1:
                continue
            gap = source_lines[heading_end + 1:body_range[0] - 1]
            if any(line.strip() for line in gap):
                continue
            if _heading_at_source_line(source_lines, body_range[0] - 1):
                continue
            candidates.append((body_range[0], body_index, body_range))

        if not candidates:
            continue
        _, body_index, body_range = min(candidates)
        body_diff = transition_diffs[body_index]
        combined = dict(heading_diff)
        rows = []
        for diff, line_range in (
            (heading_diff, heading_range),
            (body_diff, body_range),
        ):
            start_index = max(0, line_range[0] - 1)
            end_index = min(len(source_lines), line_range[1])
            search_start = start_index
            for line in (diff.get("diff_text") or "").splitlines():
                if (
                    not line.startswith(prefix)
                    or line.startswith(("--- ", "+++ "))
                ):
                    continue
                payload = line[1:]
                match_index = next(
                    (
                        index
                        for index in range(search_start, end_index)
                        if source_lines[index].rstrip() == payload.rstrip()
                    ),
                    None,
                )
                if match_index is None:
                    normalized = " ".join(payload.split())
                    match_index = next(
                        (
                            index
                            for index in range(search_start, end_index)
                            if " ".join(source_lines[index].split())
                            == normalized
                        ),
                        None,
                    )
                if match_index is not None:
                    rows.append((match_index, line))
                    search_start = match_index + 1
        combined["diff_text"] = "\n".join(
            line for _, line in sorted(rows, key=lambda row: row[0])
        )
        combined_range = [
            min(heading_start, body_range[0] - 1) + 1,
            max(heading_end, body_range[1] - 1) + 1,
        ]
        combined["old_content_snippet"] = (
            "\n".join(source_lines[combined_range[0] - 1:combined_range[1]])
            if prefix == "-" else ""
        )
        combined["new_content_snippet"] = (
            "\n".join(source_lines[combined_range[0] - 1:combined_range[1]])
            if prefix == "+" else ""
        )
        combined["old_line_range"] = combined_range if prefix == "-" else None
        combined["new_line_range"] = combined_range if prefix == "+" else None
        combined["reason_type"] = "Pending Analysis"
        combined["reason_text"] = "Pending..."
        merged_diffs.append((heading_index, body_index, combined))
        merged_indexes.update((heading_index, body_index))

    if not merged_diffs:
        return transition_diffs

    insertions = {
        min(heading_index, body_index): diff
        for heading_index, body_index, diff in merged_diffs
    }
    output = []
    for index, diff in enumerate(transition_diffs):
        if index in insertions:
            output.append(insertions[index])
        if index not in merged_indexes:
            output.append(diff)
    return output


def _pair_same_section_replacements(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Pair a deleted and added passage when both replace content in one section."""
    old_content = old_version.get("content", "")
    new_content = new_version.get("content", "")
    deleted = []
    added = []

    for index, diff in enumerate(transition_diffs):
        changed_lines = _diff_change_lines(diff.get("diff_text", ""))
        prefixes = {line[0] for line in changed_lines}
        if prefixes == {"-"}:
            line_range = diff.get("old_line_range") or _changed_source_line_range(
                diff.get("diff_text", ""), old_content, "-"
            )
            section = _section_title_for_range(old_content, line_range)
            if section:
                deleted.append((index, diff, section))
        elif prefixes == {"+"}:
            line_range = diff.get("new_line_range") or _changed_source_line_range(
                diff.get("diff_text", ""), new_content, "+"
            )
            section = _section_title_for_range(new_content, line_range)
            if section:
                added.append((index, diff, section))

    def content_words(diff: Dict[str, Any]) -> set:
        return {
            token.casefold()
            for token in re.findall(
                r"\w+", diff.get("diff_text", "")
            )
            if len(token) > 2 and token.casefold() not in {
                "the", "and", "for", "with", "that", "this", "from",
                "are", "was", "were", "will", "can", "may", "should",
                "must", "not", "but", "into", "when", "then", "only",
                "all", "any", "its", "their", "they", "than", "also",
            }
        }

    possible_matches = {}
    for old_index, old_diff, old_section in deleted:
        old_words = content_words(old_diff)
        for new_index, new_diff, new_section in added:
            if old_section != new_section:
                continue
            new_words = content_words(new_diff)
            shared_words = old_words & new_words
            if len(shared_words) < 2:
                continue
            pair = (old_index, new_index)
            score = len(shared_words) / max(
                1, len(old_words | new_words)
            )
            possible_matches[pair] = score
    best_for_deleted = {}
    best_for_added = {}
    for (old_index, new_index), score in possible_matches.items():
        best_for_deleted.setdefault(old_index, []).append((score, new_index))
        best_for_added.setdefault(new_index, []).append((score, old_index))

    def unique_best(options: List[Tuple[float, int]]) -> Optional[int]:
        best_score = max(score for score, _ in options)
        best = [index for score, index in options if score == best_score]
        return best[0] if len(best) == 1 else None

    unique_pairs = []
    for old_index, options in best_for_deleted.items():
        new_index = unique_best(options)
        if new_index is None:
            continue
        matching_old = unique_best(best_for_added[new_index])
        if matching_old == old_index:
            unique_pairs.append((old_index, new_index))

    if not unique_pairs:
        return transition_diffs

    paired_indexes = set()
    replacements = {}
    for old_index, new_index in unique_pairs:
        old_diff = transition_diffs[old_index]
        new_diff = transition_diffs[new_index]
        old_text = "\n".join(
            line for line in old_diff.get("diff_text", "").splitlines()
            if line.startswith("-")
        )
        new_text = "\n".join(
            line for line in new_diff.get("diff_text", "").splitlines()
            if line.startswith("+")
        )
        combined = dict(new_diff)
        combined["diff_text"] = "\n".join((old_text, new_text))
        combined["old_content_snippet"] = old_diff.get(
            "old_content_snippet", ""
        )
        combined["new_content_snippet"] = new_diff.get(
            "new_content_snippet", ""
        )
        combined["old_line_range"] = old_diff.get("old_line_range")
        combined["reason_type"] = "Pending Analysis"
        combined["reason_text"] = "Pending..."
        replacements[min(old_index, new_index)] = combined
        paired_indexes.update((old_index, new_index))

    output = []
    for index, diff in enumerate(transition_diffs):
        if index in replacements:
            output.append(replacements[index])
        if index not in paired_indexes:
            output.append(diff)
    return output


def _changed_token_inventory(diffs: List[Dict[str, Any]]) -> Counter:
    return Counter(
        (line[0], token)
        for diff in diffs
        for line in (diff.get("diff_text") or "").splitlines()
        if line.startswith(("-", "+")) and line[1:].strip()
        for token in re.findall(r"\w+|[^\w\s]", line[1:])
    )


def _separate_rst_reference_changes(
    transition_diffs: List[Dict[str, Any]],
    old_version: Dict[str, Any],
    new_version: Dict[str, Any],
    first_new_diff_id: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Keep RST named-target definitions separate from prose requirement changes."""
    definition_pattern = re.compile(
        r"^\s*\.\.\s+(?:_[^:]+:|\|[^|]+\|\s+replace::)"
    )
    removed_definitions = []
    added_definitions = []
    retained = []

    def split_snippet(text: str, prefix: str) -> str:
        output = []
        for line in (text or "").splitlines():
            if definition_pattern.match(line):
                continue
            else:
                output.append(line)
        return "\n".join(output)

    for diff in transition_diffs:
        retained_lines = []
        for line in (diff.get("diff_text") or "").splitlines():
            if (
                line.startswith(("-", "+"))
                and definition_pattern.match(line[1:])
            ):
                (added_definitions if line.startswith("+")
                 else removed_definitions).append(line)
            else:
                retained_lines.append(line)

        diff["diff_text"] = "\n".join(retained_lines)
        diff["old_content_snippet"] = split_snippet(
            diff.get("old_content_snippet"), "-"
        )
        diff["new_content_snippet"] = split_snippet(
            diff.get("new_content_snippet"), "+"
        )
        if _diff_change_lines(diff["diff_text"]):
            retained.append(diff)

    reference_changes = removed_definitions + added_definitions
    if not reference_changes:
        return transition_diffs, first_new_diff_id

    old_content = "\n".join(
        line[1:] for line in removed_definitions
    )
    new_content = "\n".join(
        line[1:] for line in added_definitions
    )
    reference_diff = {
        "diff_id": first_new_diff_id,
        "old_version_id": old_version["version_id"],
        "new_version_id": new_version["version_id"],
        "diff_text": "\n".join(reference_changes),
        "reason_type": "Non-substantive",
        "reason_text": (
            "The change only updates reStructuredText reference definitions; "
            "it does not alter requirement content."
        ),
        "old_content_snippet": old_content,
        "new_content_snippet": new_content,
        "old_line_range": find_line_range(
            old_content, old_version.get("content", "")
        ) if old_content else None,
        "new_line_range": find_line_range(
            new_content, new_version.get("content", "")
        ) if new_content else None,
        "old_commit_hash": old_version.get("commit_hash"),
        "old_date": old_version.get("date"),
        "new_commit_hash": new_version.get("commit_hash"),
        "new_date": new_version.get("date"),
    }
    return retained + [reference_diff], first_new_diff_id + 1


def _grammar_word(token: str) -> bool:
    grammar_words = {
        "a", "an", "the", "is", "are", "was", "were", "has", "have", "had",
        "its", "it's", "that", "which", "can", "may", "or", "and", "to", "of",
        "in", "on", "for", "by", "from", "with", "as", "at", "be", "been",
        "this", "these", "those", "when", "where", "then", "than", "if"
    }
    return token in grammar_words


def _token_list(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_]+", (text or "").lower())


def _replaces_enumeration_with_new_term(old_text: str, new_text: str) -> bool:
    """Avoid treating a replacement of specific alternatives as mere editing."""
    old_tokens = set(_token_list(old_text))
    new_tokens = set(_token_list(new_text))
    return bool(
        (new_tokens - old_tokens)
        and (old_tokens - new_tokens).intersection({"and", "or"})
    )


def _is_summarization_shortening_change(old_text: str, new_text: str) -> bool:
    """Return True for compacting text while preserving essential meaning."""
    old_text = (old_text or "").strip()
    new_text = (new_text or "").strip()
    if not old_text or not new_text:
        return False

    old_tokens = _normalized_requirement_tokens(old_text)
    new_tokens = _normalized_requirement_tokens(new_text)
    if not old_tokens or not new_tokens:
        return False

    if len(new_tokens) >= len(old_tokens):
        return False

    old_set = set(old_tokens)
    new_set = set(new_tokens)
    shared = old_set & new_set
    if not shared:
        return False

    if _replaces_enumeration_with_new_term(old_text, new_text):
        # Replacing an enumeration with a new umbrella term may broaden scope.
        # Leave that distinction to semantic classification, not the shortening heuristic.
        return False

    overlap = len(shared) / max(1, len(old_set))
    length_reduction = (len(old_tokens) - len(new_tokens)
                        ) / max(1, len(old_tokens))
    return overlap >= 0.7 and length_reduction >= 0.15


def _normalize_reference_markup(
    text: str,
    reference_document: str = "",
) -> Tuple[str, Counter]:
    """Normalize reference syntax and retain each visible label's destination."""
    reference_targets = {}
    visible_references = []
    for line in (reference_document or "").splitlines():
        target = re.match(r"\s*\.\.\s+_([^:]+):\s*(\S+)", line)
        if target:
            reference_targets[" ".join(target.group(1).split()).casefold()] = (
                target.group(2).rstrip(".,")
            )

    lines = []
    for line in (text or "").splitlines():
        target = re.match(r"\s*\.\.\s+_([^:]+):\s*(\S+)", line)
        if target:
            reference_targets[" ".join(target.group(1).split()).casefold()] = (
                target.group(2).rstrip(".,")
            )
        else:
            lines.append(line)
    text = "\n".join(lines)

    def replace_inline_link(match):
        label = " ".join(match.group(1).split())
        visible_references.append((
            label.casefold(),
            match.group(2).rstrip(".,"),
        ))
        return label

    text = re.sub(
        r"`([^`<>]+?)\s*<(https?://[^>]+)>`_",
        replace_inline_link,
        text,
    )

    def replace_named_link(match):
        label = " ".join(match.group(1).split())
        visible_references.append((
            label.casefold(),
            reference_targets.get(label.casefold(), ""),
        ))
        return label

    text = re.sub(r"`([^`<>]+)`_", replace_named_link, text)
    text = re.sub(
        r":(?:mod|class|func|meth|attr|pep):`!?([^`<>]+?)(?:\s*<[^>]+>)?`",
        r"\1",
        text,
    )
    text = re.sub(r"``([^`]+)``", r"\1", text)
    return " ".join(text.split()), Counter(visible_references)


def _is_reference_markup_only_change(
    old_text: str,
    new_text: str,
    old_document: str = "",
    new_document: str = "",
) -> bool:
    """Recognize reference/link syntax conversions with unchanged visible prose."""
    if not old_text or not new_text or old_text == new_text:
        return False
    old_visible, old_references = _normalize_reference_markup(
        old_text, old_document
    )
    new_visible, new_references = _normalize_reference_markup(
        new_text, new_document
    )
    return bool(old_visible) and old_visible == new_visible and (
        old_references == new_references
    )


def _normalize_for_similarity(text: str) -> str:
    """Lowercase, compress whitespace, and strip punctuation for robust similarity checks."""
    if not text:
        return ""
    text = _normalize_newlines(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def _is_punctuation_or_grammar_only_change(old_text: str, new_text: str) -> bool:
    """Only return True for obviously trivial punctuation or grammar cleanup.

    This is intentionally narrow. Semantically meaningful rewording should be left to the
    LLM, not forced into a typo bucket by string heuristics.
    """
    old_text = (old_text or "").strip()
    new_text = (new_text or "").strip()
    if not old_text or not new_text:
        return False

    old_norm = _normalize_for_similarity(old_text)
    new_norm = _normalize_for_similarity(new_text)
    if old_norm == new_norm:
        return True

    # Pure punctuation/whitespace-only changes are trivial.
    old_plain = re.sub(r"[^a-z0-9\s]", " ", old_norm)
    new_plain = re.sub(r"[^a-z0-9\s]", " ", new_norm)
    if old_plain == new_plain:
        return True

    old_words = old_norm.split()
    new_words = new_norm.split()
    if not old_words or not new_words:
        return False

    # Very small sentence rewrites can count as typo-like only if the text is otherwise
    # virtually identical and the number of changed tokens is extremely small.
    if len(old_words) == len(new_words):
        delta = sum(1 for a, b in zip(old_words, new_words) if a != b)
        if delta <= 1:
            return True

    # Allow only a tiny number of article/tense/punctuation-level ("a"/"an", "has"/"have")
    # corrections in otherwise same-length text.
    grammar_words = {
        "a", "an", "the", "is", "are", "was", "were", "has", "have", "had",
        "its", "it's", "that", "which", "can", "may"
    }
    if len(old_words) == len(new_words):
        changed = [(a, b) for a, b in zip(old_words, new_words) if a != b]
        if len(changed) <= 2:
            for a, b in changed:
                if a in grammar_words and b in grammar_words:
                    return True

    return False


def _is_typo_like_change(old_text: str, new_text: str) -> bool:
    """Return True only for explicit grammar/syntax cleanup with essentially no semantic change.

    This function is intentionally conservative. Broader rewording belongs to the LLM.
    """
    old_text = (old_text or "").strip()
    new_text = (new_text or "").strip()
    if not old_text or not new_text:
        return False

    old_norm = _normalize_for_similarity(old_text)
    new_norm = _normalize_for_similarity(new_text)
    if old_norm == new_norm:
        return True

    old_words = old_norm.split()
    new_words = new_norm.split()
    if not old_words or not new_words:
        return False

    if len(old_words) == len(new_words):
        changed = [(a, b) for a, b in zip(old_words, new_words) if a != b]
        if len(changed) <= 2:
            if all(_grammar_word(a) or _grammar_word(b) for a, b in changed):
                return True

    if re.sub(r"[^a-z0-9\s]", " ", old_norm) == re.sub(r"[^a-z0-9\s]", " ", new_norm):
        return True

    return False


def _looks_like_boilerplate_addition(diff_text: str, new_text: str = "") -> bool:
    """Detect obvious boilerplate or formatting-only insertions.

    This should trigger only for clearly non-substantive additions such as metadata,
    punctuation-only lines, or stray marker/comment-like text with no requirement content.
    """
    if not diff_text:
        return False
    cleaned = re.sub(r"^[\-\+ ]+", "", diff_text, flags=re.M)
    if not cleaned:
        return False
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return True
    if new_text:
        compact_new = re.sub(r"[^A-Za-z0-9]", " ", new_text).strip()
        if not compact_new:
            return True
    return False


def _is_non_substantive_change(old_text: str, new_text: str, diff_text: str = "") -> bool:
    """Recognize only clearly non-substantive changes.

    This function should not act as a broad umbrella for minor rewording. It is only for
    empty, punctuation-only, or boilerplate/metadata-only updates.
    """
    old_text = (old_text or "").strip()
    new_text = (new_text or "").strip()
    if not old_text and not new_text:
        return True

    if old_text and new_text and _is_punctuation_or_grammar_only_change(old_text, new_text):
        return True

    if diff_text:
        cleaned = re.sub(r"^[\-\+ ]+", "", diff_text, flags=re.M)
        if cleaned and not re.search(r"[A-Za-z0-9]", cleaned):
            return True

    return False


def separate_diff_into_requirements(
    diff_text: str,
    old_content_full: str = "",
    new_content_full: str = "",
    domain: str = "",
    llm: Optional[ChatOpenAI] = None
) -> List[Dict[str, Any]]:
    """
    Separates a diff hunk into multiple distinct requirements based on meaning.
    Each returned requirement is limited to one contiguous source passage.
    If the hunk only contains one requirement, returns a single item list.
    """
    stripped_diff = diff_text.strip()
    if not stripped_diff:
        return []

    fallback_result = [{
        "requirement_name": "Requirement Change",
        "old_content": "",
        "new_content": "",
        "diff_text": stripped_diff,
        "explanation": "Extracted directly from diff hunk"
    }]

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return fallback_result

    if llm is None:
        try:
            llm = ChatOpenAI(model="gpt-6-luna", api_key=api_key)
        except Exception as e:
            print(
                f"Warning: Could not initialize LLM for requirement separation: {e}")
            return fallback_result

    parser = JsonOutputParser(pydantic_object=HunkSeparationResult)

    prompt_messages = [
        ("system", """You are an expert requirements engineering analyst.
Your task is to analyze a diff between two versions of a requirement specification document and separate it into atomic, individual requirements based on their MEANING.

### CRITICAL SEPARATION GUIDELINES:
1. **Separate by Meaning within One Contiguous Source Passage, NOT Strictly by Rows or Paragraphs**:
   - Do NOT separate strictly by rows, lines, or paragraphs.
   - Do not split a cohesive change merely because it wraps across adjacent source lines.
   - A requirement is defined by its semantic meaning: an individual capability, condition, constraint, behavioral rule, definition, or design mandate.
   - Keep together only text from one contiguous source passage. A requirement spanning non-adjacent paragraphs or code blocks must be represented by separate entries, even if they concern one broader topic.
   - Every returned requirement must map to one continuous source range in each version. Never combine text taken from separate, non-adjacent paragraphs, headings, or locations into one requirement, even if those passages discuss the same topic.
   - For additions, edits, and deletions alike, a changed section heading that labels a single proposal or requirement belongs with its associated body text; never return the heading as a title-only requirement separate from that body. Keep the heading and its body together when they form one continuous section passage. Split the body only when it contains multiple independent requirements, and do not duplicate changed heading lines across entries.
   - Conversely, a single paragraph or bulleted list may contain multiple distinct requirements that each state an independent rule, condition, or constraint. Separate them into individual requirements!
   - Never cut a sentence between two entries: all changed lines that carry one sentence belong to the same requirement.
   - A new (or removed) section that argues one proposal is ONE requirement, including its explanatory paragraphs, tables and examples.
   - Exception: when a sentence is reworded AND a clause stating its own action or plan is dropped from it (e.g. "...re-exported to the namespace / and the old names will be deprecated." becomes "...re-exported in the package."), return two requirements: the reworded line, and the removed clause.
2. **Cohesive Single Changes**:
   - If the diff block represents only ONE single requirement (e.g. a single rule, behavior modification, or typo fix), do NOT split it artificially. Return it as exactly 1 requirement.
3. **Multiple Requirements in One Bulk Diff**:
   - Git diff often catches a big bulk of text in one diff. If the diff block adds, modifies, or deletes multiple distinct requirements, you MUST separate it into distinct requirements, one entry for each requirement.
   - Also separate independent edits within one diff hunk: changes to different sentences, paragraphs, or list bullets are separate changes even when adjacent or in the same section/topic. In particular, do not combine a wording edit in one paragraph with an edit to a neighboring list bullet into one requirement.
   - Keep together only the lines that form the same changed requirement or list item; do not aggregate separate edits merely because they occur close together in the source.
   - Treat a paragraph sentence and a neighboring list bullet as separate changes even when Git presents their deletions and additions as one uninterrupted block.
   - In a list of alternatives or rejected proposals, separate each independently changed proposal or technical claim instead of returning one catch-all entry for the whole section.
   - Split adjacent paragraphs into separate diffs when each states an independent requirement. Do not separate a section heading from its associated body paragraph: a heading plus the body that states the proposal it names is one requirement. A title-only entry is not valid when the title has an associated changed body.
   - Do not merge two adjacent paragraphs merely because they belong to the same overall section or have related terminology.
   - A formatting-only sentence and a later sentence that rephrases an obligation or prose requirement are separate diffs. Separate independent sentence changes unless they are two versions of the same single sentence.
   - A changed sentence remains one requirement when phrases, citations, or clauses are moved or reordered within it across versions. Do not report a removed phrase separately if the same phrase reappears in the rewritten sentence.
   - When separate sentences in one paragraph have different change types, split them even if wrapping or citation edits connect them in the diff.
   - Keep changed parts of one sentence together even when unchanged context lines occur between their changed blocks. Use those context lines to understand the full sentence, but include them as changes only if they themselves changed.
   - Separate source-markup-only edits (for example, converting inline URLs into named RST references and adding their target definitions) from substantive prose edits when both occur in one hunk. Keep related target-definition changes together as one non-substantive entry; do not merge them into a prose change just because they are nearby.
   - If one changed passage contains independent non-substantive edits and a separate meaningful change, classify them as separate requirements. Identify the specific source lines for each; do not let the markup edit absorb the substantive change.
   - Split a paragraph when distinct sentences have different change reasons (for example, a substantive correction in one sentence and a later shortened sentence). A technical name replacement and a separate explanation for choosing the new name are also separate changes.
   - Do not combine independent changed paragraphs or sentences merely because they share a section, motivation, or topic. Keep each distinct prose change separate, including an adjacent punctuation/grammar correction when another sentence has a substantive wording change.
   - When multiple changes are separated into entries, preserve their source order. Never summarize several independent changes into one entry.
   - When multiple distinct headings each introduce a proposal, option, or requirement, return one requirement per heading with its associated body. Do not combine separately titled sections just because they share a diff hunk.
4. **Diff Formatting**:
   - For each requirement, `diff_text` MUST contain the diff lines specifically relevant to that requirement. EVERY line MUST start with '-' (for deleted/old lines) or '+' (for added/new lines). No line should lack a prefix.
   - Do not emit a requirement whose only changes are empty or whitespace-only '+'/'-' lines. Blank-line artifacts are not diffs.
   - Across all returned requirements, account for every non-empty added/deleted line in the input diff exactly once. Do not silently omit source changes.
   - Treat the input diff as an ordered inventory: do not repeat a changed line (unless it is part of the context for another change). The union of returned changed lines must preserve the input order and multiplicity.
   - Every added/deleted line in `diff_text` must be copied verbatim from the input diff. Never remove, abbreviate, normalize, or replace inline references, URLs, markup, punctuation, or symbols. Do not create fragments from the middle of a source line; split only at complete source-line boundaries.
   - `old_content`: exact text of this requirement as it appears in the old version, preserving original line breaks verbatim (empty string if newly added).
   - `new_content`: exact text of this requirement as it appears in the new version, preserving original line breaks verbatim (empty string if deleted).
   - Do not fill an empty side by fuzzy-matching a different changed block. Pair old and new text only when the diff and contiguous source context show they are the same requirement; otherwise keep the missing side empty and leave unrelated source changes for a separate entry.
   - IMPORTANT: Do NOT reformat, rewrap, or merge lines in old_content or new_content. Copy them exactly as they appear in the source document.
   - Include all of the requirement's old and new text. A phrase that was on its own line in one version and is wrapped into a changed line in the other version still belongs to both sides if it appears in both source versions; do not make unchanged words look newly added or deleted.
   - Compare complete changed passages, not individual rows, when deciding which words actually changed. Reflowed lines, moved citations, and text that appears unchanged elsewhere in the corresponding passage are not new or deleted content.
   - Keep `diff_text` limited to complete changed source lines, in source order. Do not copy unchanged source-context lines as additions or deletions. If a changed source line contains both a reference and prose, retain the whole line in its original form.
5. **NEVER pair unrelated deletions with unrelated additions**:
   - If a '-' block (deleted text) and a '+' block (added text) discuss DIFFERENT topics, capabilities, or concepts, they are NOT a modification of each other. They MUST be output as two SEPARATE requirements: one with only '-' lines (a deletion/removal) and one with only '+' lines (a new addition).
   - A '-' block and '+' block represent an in-place MODIFICATION only when the new text is a direct replacement, rephrasing, correction, or extension of the old text — i.e., they address the SAME subject matter.
   - Example of WRONG pairing: '-The METADATA version does not need to be incremented.' + '+Static analysis tools may require updating.' — these are about completely different subjects and MUST be separated.
   - Example of CORRECT pairing: '-The backend MUST validate fields.' + '+The backend MUST validate all listed fields.' — these address the same rule.
6. **Keep each metadata field together**:
   - A metadata field and all of its wrapped or indented continuation lines form one cohesive item. Keep them together when the field is changed; do not treat individual values or continuation lines as separate requirements just because Git places them on separate lines or hunks.
   - For example, a header field containing multiple dated links (such as `Post-History:`) remains one metadata item.
"""),
        ("user", """Document / Domain: {domain}

Here is the diff block:
```diff
{diff_text}
```

The following source excerpts contain the complete paragraph(s) around the change.
They include unchanged text for context; that text is NOT itself a change.
Use the excerpts to understand the full requirement and copy exact source wording,
but include a line in old_content/new_content as changed only when the original
diff block supports it. Never turn unchanged context into a '+' or '-' line.
Each returned requirement must use one contiguous numbered source range per version.
If the changed lines come from separate ranges, return separate requirements. Do not combine source lines from different, non-adjacent passages into one diff.

Old-version source context:
```text
{old_source_context}
```

New-version source context:
```text
{new_source_context}
```

Carefully separate this diff into individual requirements according to their meaning.
{format_instructions}
""")
    ]

    prompt = ChatPromptTemplate.from_messages(prompt_messages)
    chain = prompt | llm | parser

    try:
        result = chain.invoke({
            "domain": domain or "Requirement Document",
            "diff_text": stripped_diff,
            "old_source_context": _source_excerpt_for_diff(
                stripped_diff, old_content_full, "-"
            ),
            "new_source_context": _source_excerpt_for_diff(
                stripped_diff, new_content_full, "+"
            ),
            "format_instructions": parser.get_format_instructions()
        })

        reqs = result.get("requirements", []) if isinstance(
            result, dict) else []
        if not reqs:
            return fallback_result

        cleaned_reqs = []
        for r in reqs:
            req_diff = _unescape_llm_newlines(r.get("diff_text", "")).strip()
            old_c = _unescape_llm_newlines(r.get("old_content", "")).strip()
            new_c = _unescape_llm_newlines(r.get("new_content", "")).strip()
            req_name = _unescape_llm_newlines(
                r.get("requirement_name", "Requirement")).strip()
            explanation = _unescape_llm_newlines(r.get("explanation", "")).strip()

            # Skip empty entries with no diff lines
            if not old_c and not new_c and not _hunk_has_changes(req_diff):
                continue

            # TODO: remove if got good results without it
            # # Helper: build a proper unified diff from old_content / new_content
            # def _build_diff_from_contents(old_text: str, new_text: str) -> str:
            #     """Generate a clean unified diff from old and new content strings."""
            #     old_lines = old_text.splitlines(
            #         keepends=True) if old_text else []
            #     new_lines = new_text.splitlines(
            #         keepends=True) if new_text else []
            #     # Ensure every line ends with \n so difflib works correctly
            #     if old_lines and not old_lines[-1].endswith('\n'):
            #         old_lines[-1] += '\n'
            #     if new_lines and not new_lines[-1].endswith('\n'):
            #         new_lines[-1] += '\n'
            #     diff_result = list(difflib.unified_diff(
            #         old_lines, new_lines, n=0))
            #     # Strip the ---/+++/@@ header lines, keep only +/- content lines
            #     content_lines = []
            #     for dl in diff_result:
            #         dl_stripped = dl.rstrip('\r\n')
            #         if dl_stripped.startswith('---') or dl_stripped.startswith('+++') or dl_stripped.startswith('@@'):
            #             continue
            #         content_lines.append(dl_stripped)
            #     return "\n".join(content_lines)

            # Validate that LLM-returned diff_text has proper +/- prefixes on every line
            def _is_valid_diff_format(diff_str: str) -> bool:
                """Check that every non-empty line starts with +, -, or space (context)."""
                lines = diff_str.splitlines()
                if not lines:
                    return False
                has_any_change = any(l.startswith(
                    '+') or l.startswith('-') for l in lines)
                if not has_any_change:
                    return False
                for line in lines:
                    if line and not line[0] in ('+', '-', ' '):
                        return False
                return True

            # Rebuild from both content sides so a valid-looking but incomplete LLM diff
            # cannot omit the removed side of a modification.
            if old_c or new_c:
                req_diff = _build_unified_diff_from_contents(old_c, new_c)
                if not req_diff or not _diff_is_supported_by_source_hunk(
                    req_diff, stripped_diff
                ):
                    continue
            elif req_diff and _is_valid_diff_format(req_diff):
                if not _diff_is_supported_by_source_hunk(
                    req_diff, stripped_diff
                ):
                    continue
            else:
                req_diff = req_diff or stripped_diff

            if old_c or new_c:
                source_old = _source_requirement_text_for_diff(
                    req_diff, old_content_full, "-"
                )
                source_new = _source_requirement_text_for_diff(
                    req_diff, new_content_full, "+"
                )
                if source_old or source_new:
                    source_diff = _build_unified_diff_from_contents(
                        source_old, source_new
                    )
                    if source_diff and _diff_is_supported_by_source_hunk(
                        source_diff, stripped_diff
                    ):
                        old_c, new_c, req_diff = (
                            source_old, source_new, source_diff
                        )
            else:
                source_old = _source_requirement_text_for_diff(
                    req_diff, old_content_full, "-"
                )
                source_new = _source_requirement_text_for_diff(
                    req_diff, new_content_full, "+"
                )
                source_diff = _build_unified_diff_from_contents(
                    source_old, source_new
                )
                if source_diff and _diff_is_supported_by_source_hunk(
                    source_diff, stripped_diff
                ):
                    old_c, new_c, req_diff = (
                        source_old, source_new, source_diff
                    )

            cleaned_reqs.append({
                "requirement_name": req_name,
                "old_content": old_c,
                "new_content": new_c,
                "diff_text": req_diff,
                "explanation": explanation
            })

        cleaned_reqs = _reconcile_source_changes(
            stripped_diff, cleaned_reqs
        )
        return cleaned_reqs if cleaned_reqs else fallback_result

    except Exception as e:
        print(
            f"Warning: Semantic requirement separation encountered error ({e}). Using raw hunk fallback.")
        return fallback_result

# --- Nodes ---


def load_files_node(state: AgentState) -> Dict[str, Any]:
    """Loads requirement files from the specified paths OR Git URL."""
    print("--- Loading Files ---")

    domain_or_url = state.get('domain', '')
    versions: List[RequirementVersion] = []
    files = state.get('file_paths', [])
    domain = domain_or_url

    # 1. Fetch versions (either from GitHub or fallback to local files)
    if 'github.com' in domain_or_url:
        print(f"Detected GitHub URL: {domain_or_url}")
        try:
            git_info = parse_github_url(domain_or_url)
            versions = fetch_file_history(
                git_info['repo_url'],
                git_info['file_path'],
                git_info['branch']
            )
            domain = git_info['file_path']
            files = [domain_or_url]
        except Exception as e:
            print(f"Error fetching from Git: {e}")
            versions = []
    else:
        # Fallback to local files
        if not files:
            req_dir = os.path.join(os.getcwd(), 'requirements')
            if os.path.exists(req_dir):
                files = [os.path.join(req_dir, f) for f in sorted(
                    os.listdir(req_dir)) if f.endswith('.txt')]

        for idx, file_path in enumerate(files):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                versions.append({
                    "version_id": idx + 1,
                    "content": content,
                    "filename": os.path.basename(file_path),
                    "commit_hash": None,
                    "date": None,
                    "authors": []
                })

    # 2. Enrich versions and state with metadata
    # Count lines per version
    for idx, v in enumerate(versions):
        v['num_lines'] = len(v['content'].splitlines()
                             ) if v.get('content') else 0

        # If local files, try to extract git info
        if not v.get('commit_hash') and files:
            if idx < len(files):
                file_path = files[idx]
                if os.path.exists(file_path):
                    author = get_local_git_author(file_path)
                    date = get_local_git_date(file_path)
                    if author and author not in ("Cached", "Unknown"):
                        v['authors'] = [author]
                    if date:
                        v['date'] = date
        # Enrich with document headers (PEP headers)
        v = enrich_version_with_headers(v)
        # Remove per-version headers to avoid redundancy; they'll be stored at document level later
        if 'headers' in v:
            v.pop('headers')

    # Determine document-level headers from the latest version (if any)
    document_headers = versions[-1].get('headers') if versions else {}

    # Check if there is cached metadata
    cached_jobs = {}
    cached_pop = None
    if 'github.com' in domain_or_url:
        try:
            git_info = parse_github_url(domain_or_url)
            safe_filename = git_info['file_path'].replace(
                '/', '_').replace('\\', '_')
            versions_dir = os.path.join(os.getcwd(), 'versions', safe_filename)
            metadata_path = os.path.join(versions_dir, 'metadata.json')
            if os.path.exists(metadata_path):
                import json
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                cached_jobs = meta.get('authors_jobs', {})
                cached_pop = meta.get('document_popularity')
        except Exception:
            pass

    # Extract unique authors
    authors_set = set()
    for v in versions:
        v_auths = v.get('authors')
        if v_auths:
            for auth in v_auths:
                if auth and auth not in ("Cached", "Unknown"):
                    authors_set.add(auth)
    authors = list(authors_set)

    # Resolve author jobs
    from agent.metadata_fetcher import fetch_author_jobs, fetch_document_popularity

    # Use cached if possible
    authors_jobs = {}
    missing_authors = []
    for author in authors:
        if author in cached_jobs:
            authors_jobs[author] = cached_jobs[author]
        else:
            missing_authors.append(author)

    if missing_authors:
        fetched_jobs = fetch_author_jobs(missing_authors, domain)
        authors_jobs.update(fetched_jobs)
    else:
        authors_jobs.update(cached_jobs)

    # Resolve document popularity
    if cached_pop is not None:
        doc_pop = cached_pop
    else:
        doc_pop = fetch_document_popularity(domain_or_url)

    # Apply jobs to versions
    for v in versions:
        v_auths = v.get('authors', [])
        if v_auths:
            jobs_list = [authors_jobs.get(auth, "Unknown") for auth in v_auths]
            if len(set(jobs_list)) == 1:
                v['author_job'] = jobs_list[0]
            else:
                v['author_job'] = ", ".join(
                    f"{auth}: {job}" for auth, job in zip(v_auths, jobs_list))
        else:
            v['author_job'] = None

    # Save back to cache if git
    if 'github.com' in domain_or_url:
        try:
            git_info = parse_github_url(domain_or_url)
            safe_filename = git_info['file_path'].replace(
                '/', '_').replace('\\', '_')
            versions_dir = os.path.join(os.getcwd(), 'versions', safe_filename)
            save_extended_cache_metadata(versions_dir, authors_jobs, doc_pop)
        except Exception:
            pass

    return {
        "versions": versions,
        "domain": domain,
        "file_paths": files,
        "total_authors": len(authors),
        "authors_jobs": authors_jobs,
        "document_popularity": doc_pop,
        "document_headers": document_headers,
        "document_authors": authors
    }


def compute_diffs_node(state: AgentState) -> Dict[str, Any]:
    """Computes granular diffs between sequential versions by separating diffs into individual requirements by meaning."""
    print("--- Computing Diffs & Retrieving Requirements ---")
    versions = state['versions']
    diffs: List[DiffEntry] = []

    # Sort by version_id
    sorted_versions = sorted(versions, key=lambda v: v['version_id'])

    global_diff_id = 1

    # Initialize LLM for semantic requirement separation if available
    llm = None
    if os.environ.get("OPENAI_API_KEY"):
        try:
            llm = ChatOpenAI(model="gpt-6-luna",
                             api_key=os.environ.get("OPENAI_API_KEY"))
        except Exception as e:
            print(
                f"Warning: Could not initialize ChatOpenAI in compute_diffs_node: {e}")

    total_transitions = len(sorted_versions) - 1
    for i in range(total_transitions):
        old_v = sorted_versions[i]
        new_v = sorted_versions[i+1]
        transition_diff_start = len(diffs)
        print(
            f"  [Diff {i+1}/{total_transitions}] Comparing v{old_v['version_id']} -> v{new_v['version_id']}...")

        # Hunks come from the version contents and are proven to be complete.
        hunks = compute_source_changes(
            old_v.get('content') or '', new_v.get('content') or ''
        ).hunks
        valid_hunks = [_clean_hunk(h)
                       for h in hunks if _hunk_has_changes(h)]
        transition_source_hunks = list(valid_hunks)

        # --- Move / Relocation Detection (cross-hunk) ---
        resolved_moves, valid_hunks = resolve_transition_moves_and_hunks(
            valid_hunks=valid_hunks,
            old_content=old_v.get('content', ''),
            new_content=new_v.get('content', ''),
        )
        valid_hunks = [_clean_hunk(h)
                       for h in valid_hunks if _hunk_has_changes(h)]

        if resolved_moves:
            print(
                f"    Detected {len(resolved_moves)} relocated requirement(s) across hunks.")
        for move in resolved_moves:
            diffs.append({
                "diff_id": global_diff_id,
                "old_version_id": old_v['version_id'],
                "new_version_id": new_v['version_id'],
                "diff_text": _normalize_newlines(move['diff_text']),
                "reason_type": move['reason_type'],
                "reason_text": move['reason_text'],
                "old_content_snippet": _normalize_newlines(move['old_content']),
                "new_content_snippet": _normalize_newlines(move['new_content']),
                "old_line_range": move['old_line_range'],
                "new_line_range": move['new_line_range'],
                "old_commit_hash": old_v.get('commit_hash'),
                "old_date": old_v.get('date'),
                "new_commit_hash": new_v.get('commit_hash'),
                "new_date": new_v.get('date'),
                "is_resolved_move": True
            })
            global_diff_id += 1

        for h_idx, hunk_cleaned in enumerate(valid_hunks):
            if len(valid_hunks) > 1:
                print(
                    f"    Separating requirements in hunk {h_idx+1}/{len(valid_hunks)}...")

            # Preserve the complete hunk and its context for semantic separation.
            sub_hunks = _presplit_hunk_by_structure(hunk_cleaned)

            for sub_hunk in sub_hunks:
                if not _hunk_has_changes(sub_hunk):
                    continue

                # Separate each sub-hunk into individual requirements by meaning
                separated_reqs = separate_diff_into_requirements(
                    diff_text=sub_hunk,
                    old_content_full=old_v.get('content', ''),
                    new_content_full=new_v.get('content', ''),
                    domain=state.get('domain', ''),
                    llm=llm
                )

                separated_reqs = _reconcile_source_changes(
                    sub_hunk, separated_reqs
                )
                separated_reqs = _merge_mid_sentence_source_splits(
                    separated_reqs,
                    old_v.get("content", ""),
                    new_v.get("content", ""),
                )
                for req in separated_reqs:
                    req_diff_text = _normalize_newlines(
                        req.get('diff_text', '').strip() or sub_hunk)
                    old_snippet = _normalize_newlines(
                        req.get('old_content', '').strip())
                    new_snippet = _normalize_newlines(
                        req.get('new_content', '').strip())

                    # Ignore empty requirements with no diff lines
                    if not old_snippet and not new_snippet and not _hunk_has_changes(req_diff_text):
                        continue

                    old_lr = find_line_range(
                        snippet=old_snippet,
                        content=old_v.get('content', ''),
                        diff_text=req_diff_text,
                        diff_mode="old",
                    )
                    new_lr = find_line_range(
                        snippet=new_snippet,
                        content=new_v.get('content', ''),
                        diff_text=req_diff_text,
                        diff_mode="new",
                    )
                    old_snippet, new_snippet, old_lr, new_lr = (
                        _restore_reflowed_continuation(
                            old_snippet,
                            new_snippet,
                            old_v.get('content', ''),
                            new_v.get('content', ''),
                            old_lr,
                            new_lr,
                        )
                    )
                    rebuilt_diff = _build_unified_diff_from_contents(
                        old_snippet, new_snippet
                    )
                    if rebuilt_diff and Counter(
                        _diff_change_lines(rebuilt_diff)
                    ) == Counter(_diff_change_lines(req_diff_text)):
                        req_diff_text = rebuilt_diff
                    diffs.append({
                        "diff_id": global_diff_id,
                        "old_version_id": old_v['version_id'],
                        "new_version_id": new_v['version_id'],
                        "separation_name": req.get('requirement_name', ''),
                        "separation_explanation": req.get('explanation', ''),
                        "diff_text": req_diff_text,
                        "reason_type": "Pending Analysis",
                        "reason_text": "Pending...",
                        "old_content_snippet": old_snippet,
                        "new_content_snippet": new_snippet,
                        "old_line_range": old_lr,
                        "new_line_range": new_lr,
                        "old_commit_hash": old_v.get('commit_hash'),
                        "old_date": old_v.get('date'),
                        "new_commit_hash": new_v.get('commit_hash'),
                        "new_date": new_v.get('date')
                    })
                    global_diff_id += 1

        transition_diffs, global_diff_id = _reconcile_transition_source_changes(
            transition_source_hunks,
            diffs[transition_diff_start:],
            old_v,
            new_v,
            global_diff_id,
        )
        transition_diffs = merge_fragmented_diffs(
            transition_diffs, old_v, new_v
        )
        transition_diffs = _merge_cross_hunk_moved_text(
            transition_diffs,
            old_v,
            new_v,
        )
        transition_diffs = _merge_adjacent_pure_side_changes(
            transition_diffs,
            old_v,
            new_v,
        )
        transition_diffs = _merge_adjacent_pure_deletions(
            transition_diffs,
            old_v,
        )
        transition_diffs, global_diff_id = _separate_rst_reference_changes(
            transition_diffs,
            old_v,
            new_v,
            global_diff_id,
        )
        transition_diffs, global_diff_id = (
            _split_inline_rst_reference_line_changes(
                transition_diffs,
                old_v,
                new_v,
                global_diff_id,
            )
        )
        transition_diffs, global_diff_id = (
            _split_heading_formatting_changes(
                transition_diffs,
                old_v,
                new_v,
                global_diff_id,
            )
        )
        transition_diffs = _merge_heading_body_changes(
            transition_diffs,
            old_v,
            new_v,
        )
        transition_diffs = _pair_same_section_replacements(
            transition_diffs,
            old_v,
            new_v,
        )
        transition_diffs = _label_reflow_only_diffs(
            transition_diffs,
            old_v,
            new_v,
        )
        transition_diffs = _label_noop_diffs(transition_diffs)
        transition_diffs = split_dropped_clauses(transition_diffs, old_v, new_v)
        # Must stay the last step that touches content: nothing may be lost after it.
        transition_diffs = ensure_transition_coverage(
            transition_diffs, old_v, new_v
        )
        transition_diffs.sort(key=_transition_diff_order)
        for offset, diff in enumerate(transition_diffs, start=1):
            diff["diff_id"] = transition_diff_start + offset
        diffs[transition_diff_start:] = transition_diffs
        global_diff_id = transition_diff_start + len(transition_diffs) + 1

    return {"diffs": diffs}


def _presplit_hunk_by_structure(hunk_text: str) -> List[str]:
    """
    Preserve the complete hunk so semantic separation can join changed blocks
    belonging to one sentence across unchanged context lines.
    """
    cleaned_hunk = _clean_hunk(hunk_text)
    if not _hunk_has_changes(cleaned_hunk):
        return []

    lines = cleaned_hunk.splitlines()
    heading_starts = []
    for index, line in enumerate(lines[:-1]):
        if not line.startswith("+") or not line[1:].strip():
            continue
        underline = lines[index + 1]
        if underline.startswith("+") and re.fullmatch(
            r"\+-{3,}",
            underline,
        ):
            heading_starts.append(index)

    if not heading_starts:
        return [cleaned_hunk]

    blocks = []
    if heading_starts[0] > 0:
        preamble = "\n".join(lines[:heading_starts[0]])
        if _hunk_has_changes(preamble):
            blocks.append(preamble)

    for position, start in enumerate(heading_starts):
        end = (
            heading_starts[position + 1]
            if position + 1 < len(heading_starts)
            else len(lines)
        )
        block = "\n".join(lines[start:end])
        if _hunk_has_changes(block):
            blocks.append(block)

    return blocks or [cleaned_hunk]


def analyze_changes_node(state: AgentState) -> Dict[str, Any]:
    """Uses LLM to analyze the reasons for changes."""
    print("--- Analyzing Changes ---")

    # Check for API Key
    if not os.environ.get("OPENAI_API_KEY"):
        try:
            from dotenv import load_dotenv
            load_dotenv()
            load_dotenv(os.path.join(os.getcwd(), ".env"))
        except Exception:
            pass

    if not os.environ.get("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY not found. Skipping analysis.")
        return {}

    llm = ChatOpenAI(model="gpt-6-luna",
                     api_key=os.environ.get("OPENAI_API_KEY"))
    parser = JsonOutputParser(pydantic_object=ChangeAnalysis)

    # Build Reason Types list for prompt
    reasons_prompt_list = "\n".join(
        [f"- {k}: {v}" for k, v in REASON_DEFINITIONS.items()])

    prompt_messages = [
        ("system", """You are an expert business analyst specializing in requirement evolution. 
        Your goal is to accurately classify changes between document versions.

        ### CLASSIFICATION GUIDELINES & LESSONS:
        1. **LLM-first reasoning**:
           - Use the actual text and document context as the primary source of truth.
           - Do NOT treat a missing old snippet or a tiny insertion as automatically implying a new requirement.
           - Heuristics are only a fallback for obvious cases such as empty add/delete diffs, clearly boilerplate-only insertions, or purely punctuation-only cleanup.

        2. **Metadata / front-matter is not a requirement**:
           - Header metadata and document boilerplate are not substantive requirements, even when they are added or updated.
           - Examples of metadata/front-matter that are usually **Non-substantive**: `Title:`, `Author:`, `Sponsor:`, `PEP-Delegate:`, `Status:`, `Type:`, `Topic:`, `Created:`, `Post-History:`, `Discussions-To:`, `Python-Version:`, `Resolution:`, `Abstract`, `Motivation`, section headers, RST directives like `.. _name:`, `.. canonical-doc::`, and other editorial document metadata.
           - `+Discussions-To: https://discuss.python.org/t/104883` is metadata, not a new requirement; it should be classified as **Non-substantive** unless it accompanies a real behavioral requirement change.
           - `+Status: Draft` / `+Status: Accepted` / `+Created: ...` / `+Topic: Packaging` / `+Author: ...` are all metadata changes, not new requirements.
           - A small metadata change such as adding a link to a discussion thread is usually **Non-substantive** even if the line looks like a new field.
           - Only classify as **New** if the added text introduces an actual requirement, instruction, rule, or constraint that changes the specification's behavior or obligations.

        3. **New vs. Meaning vs. Clarification**:
           - **New**: A requirement, instruction, rule, constraint, or capability is newly introduced to the specification. It has NO predecessor statement or rule in the old version (e.g. adding new instructions for static analysis tools, or a new rule permitting a behavior that was not previously specified).
             * This is only correct when the added text actually introduces a new requirement.
             * If the text is editorial, grammar-only, a sentence fragment, or boilerplate/formatting, it is usually **Non-substantive** or **Typo**, not New.
             * Never convert a tiny insertion into 'New' just because the old snippet is empty; inspect the actual text.
           - **Meaning**: The requirement meaning, intention, or behavioral mandate is CHANGED from an existing requirement in the previous version (says something substantively different, e.g., a rule changed, command name changed, constraint tightened or relaxed). Requires an existing requirement in the old version!
           - **Clarification**: Rephrasing or adding explanatory detail to an EXISTING requirement to improve understanding, remove ambiguity, or explain its relevance WITHOUT changing the underlying obligation. This includes restating existing content in different words, adding a timeline or applicability explanation for an existing policy, and listing additional examples or supported items that clarify the scope of the existing capability. Requires an existing requirement in the old version!
           - When a sentence's meaning is preserved and its words or clauses are rearranged to make the requirement easier to understand or less ambiguous, classify it as **Clarification**. Do not downgrade that intentional clarity improvement to **Non-substantive** merely because the obligation is unchanged. Pure editorial polish, citation/link markup conversion, and formatting changes that do not clarify meaning are **Non-substantive**.
           - Before calling added text **New**, check whether an equivalent requirement or meaning already appears elsewhere in the old document. A restatement or elaboration of an existing requirement is **Clarification**, not **New**.
           - A timing, status, or applicability note that only explains when or how an existing requirement is relevant is a **Clarification**, not **New**, unless it creates a new obligation.
           - A newly introduced suggestion, alternative design, or future feature proposal is **New** if no equivalent proposal existed before; its location in a rationale/alternatives section does not make it a clarification.

        4. **Generalization vs. Typo / Clarification**:
           - **Mistake takes precedence over Generalization when a technical term is corrected.** Generalization applies only when the old wording was accurate but too narrow. If the old wording names a different or incorrect technical concept and the new wording corrects it—even if the corrected term is broader—classify as **Mistake**. For example, correcting `namespace package` to `package` is a terminology correction, not a generalization, when the old term was factually wrong in context.
           - **Generalization**: When specific items, types, examples, or narrow terminology (e.g., "list items or strings", "files and directories", "PNG or JPEG") are replaced by a broader, more generic term (e.g., "entries", "resources", "images"), classify as 'Generalization', NEVER 'Typo', 'Clarification', or 'Summarization/shortening'. For example, changing "list items or strings" to "entries" replaces a specific enumeration with an umbrella term; it broadens scope and is a Generalization, not a shorter restatement.
           - Removing a restrictive qualification, implementation-specific limitation, or other detail that narrowed where a statement applied is also Generalization when the remaining statement has broader scope, even if the change is deletion-only.
           - Distinguish broader wording from a changed requirement: if the previous wording was accurate but narrower and the replacement covers a wider scope while preserving the same core intent, use **Generalization**, not **Meaning**. A less explicit replacement is not automatically a Meaning change just because some previously named details are omitted.
           - Extending an existing feature to support an additional file format, module, API, or implementation variant is **Generalization**: the supported scope is broadened while the core requirement remains.
           - If a revised proposal keeps the core idea but removes narrower implementation or deprecation details, classify it as **Generalization**. When the remaining statement is broader, not as **Meaning** solely because those details disappeared.
           - Do not call a correction of a factually incorrect term a Generalization merely because the replacement sounds broader. If the old term names a distinct, incorrect concept and the new term names the intended concept, classify it as **Mistake**. If the same mistaken term is corrected consistently at multiple occurrences, apply this same classification to each corresponding correction.
           - Removing explicit examples or named API/implementation cases is **Generalization** when the surrounding statement remains and describes the same capability at a broader level. Do not call it Meaning merely because examples were removed; use Summarization/shortening only when the examples were redundant and the scope did not broaden.

        5. **Clarification vs. Typo vs. Non-substantive**:
           - **Typo**: Use this for any spelling, grammar, or sentence-syntax correction that does not change the requirement meaning. This includes adding a missing word needed for grammatical syntax, removing an erroneous/redundant word that made the old sentence ungrammatical, article fixes, punctuation-only changes, tense changes, and plural/singular agreement. Examples: 'a' -> 'an'; removing the extra "adds" from "uses adds a ..."; correcting "or" to "nor" after "neither"; expanding "you'd" to "you would" without changing its meaning.
           - Grammar repairs are Typo even when the inserted or removed word is not itself a conventional function word, and even when the LLM's first impression is that the wording is merely editorial or formatting.
           - Rewording that actually improves clarity by explaining meaning or removing ambiguity, without a grammatical bug, is 'Clarification'. Merely polishing already-correct editorial prose or changing citation/link syntax is not clarification.
           - **Non-substantive** is for formatting, metadata, editorial polish, or markup-only changes that do not alter the requirement or make it clearer. Do not classify a genuine grammar repair as Non-substantive just because it has no behavioral effect.
           - A sentence that has been paraphrased, reordered, or extended with explanatory details is **Clarification** only if the change adds useful explanation or improves understanding while retaining the same obligation; otherwise classify purely editorial changes as **Non-substantive**.
           - If a clearly misspelled word or identifier is corrected to its evident intended spelling without changing the underlying requirement, classify as **Typo**.

        6. **New vs. Clarification**:
           - Adding a new instruction, guidance paragraph, or requirement (no predecessor in the old version) is 'New', NEVER 'Clarification'. Do NOT classify newly added instructions as 'Clarification' just because they explain or clarify how to use the feature.
           - A new line or comment that adds no real requirement content and only touches formatting/boilerplate should be 'Non-substantive'.

        7. **Choose the reason from the actual relationship between versions**:
           - If one complete, independently meaningful requirement is removed and no equivalent requirement replaces it, use **Deletion**, even when it was not redundant or obsolete and even when surrounding prose remains.
           - If a restrictive qualification, named case, or explicit extension of the same requirement is removed while the core requirement remains and now covers a broader scope, use **Generalization**, not **Meaning** or **Deletion**.
           - If the obligation remains the same but wording/order is changed to make the requirement easier to understand or less ambiguous, use **Clarification**, not **Non-substantive**.
           - Use **Meaning** only when an existing requirement's obligation or intent actually changes. Do not use it just because an omitted detail makes a surviving statement less explicit.
           - Use **Non-substantive** when only source markup/formatting changes and the rendered prose and requirement are unchanged.
           - When a sentence adds an explanatory descriptor alongside non-substantive changes, split it.

        8. **Mistake vs. Deletion / Meaning / Clarification**:
           - If a statement was substantively false or logically inconsistent in the previous version and is corrected, it is a 'Mistake' correction. Replacing an inaccurate claim is a mistake correction; merely rewording an accurate claim is not.
           - This includes a heading or label that inaccurately names a concept which the accompanying explanation already describes correctly; classify the correction as **Mistake**, not **Clarification**.
           - Treat technically distinct terms as distinct concepts: correcting an inaccurate use of one term to another is a **Mistake**. Apply the same rule to repeated corrections of that terminology.
           - Treat technically distinct concepts as distinct: correcting a statement that called one kind of software construct by the name of another is a 'Mistake' when the old terminology was factually wrong, not a 'Generalization'.
           - If the same technically inaccurate term is corrected in multiple places across the document, classify each correction as **Mistake**. Repetition indicates a factual document-wide correction rather than ordinary editorial wording.
           - When this same factual terminology error is corrected in several places, keep the classification consistent across those occurrences; repetition does not turn the correction into a Generalization.
           - 'Mistake' is only for substantive logical or factual errors, not grammar, punctuation, syntax, or article issues.
           - Use **Deletion** when a complete, independently meaningful requirement sentence or rule is removed and no equivalent requirement remains, even if surrounding paragraph text stays. Removing only a clause/detail from a surviving requirement is not Deletion unless that removal eliminates the entire requirement.

        9. **Summarization/shortening vs. Clarification / Generalization**:
           - If redundant or repeated detail is removed, or multiple lines/rows are condensed without changing meaning or scope, classify as 'Summarization/shortening', NOT 'Clarification'.
           - A sentence rewritten in fewer words with the same meaning is **Summarization/shortening**, even if it is only one sentence or occurs alongside link/reference markup changes. Classify the prose change, not the accompanying markup conversion.
           - If removed explanatory text was a restriction or limitation and the remaining statement now applies more broadly, classify as 'Generalization', not 'Summarization/shortening'.
           - If an explicit further explanation is removed while the core requirement remains and the result is a broader, less-qualified statement, use **Generalization**, not **Meaning**. Reserve **Meaning** for a changed obligation or intent.
           - Use 'Non-substantive' for a link or reference markup conversions and routine editorial polish that neither changes the rendered requirement nor explains it more clearly. Keep a separate prose edit even when it shares a paragraph with markup conversion.

        10. **Content Only (Ignore Location and Relocation)**:
           - The location, line numbers, or movement of a requirement within the document is completely uninteresting. Focus ONLY on the semantic content and wording of the requirement. NEVER write in the reason that "the requirement was relocated", "moved within the document", "relocated to another section", etc.
           - If a requirement was moved or reorganized but its wording and meaning remain unchanged, classify as 'Non-substantive' with the reason: "The wording and meaning of the requirement remain unchanged."
           - If the requirement content, wording, or phrasing changed, classify and explain based strictly on what changed in the requirement's content (e.g., 'Clarification', 'Meaning', 'Typo', 'Mistake', 'Generalization'), detailing the substance of the modification without any reference to relocation or document layout.

        11. **Examples of metadata that are not substantive requirements**:
           - `+Discussions-To: https://discuss.python.org/t/104883` -> **Non-substantive**
           - `+Status: Accepted` -> **Non-substantive**
           - `+Topic: Packaging` -> **Non-substantive**
           - `+Author: Jane Doe <jane@example.com>` -> **Non-substantive**
           - `+Post-History: ...` -> **Non-substantive**
           - `+Resolution: ...` -> **Non-substantive**
           - `+Title: ...` -> **Non-substantive** unless the title itself changes the comprehended requirement, which is rare and usually editorial
           - `+.. canonical-doc:: ...` -> **Non-substantive**
           - `+Abstract` or a section heading change with no content change -> **Non-substantive**; a heading that corrects a false or inconsistent description is **Mistake**.

        12. **Examples of genuine new requirements**:
           - `+The implementation MUST reject duplicate names.` -> **New**
           - `+The backend SHALL write the file atomically.` -> **New**
           - `+This protocol now permits overriding the default timeout.` -> **New**
           - Only use **New** when the added text imposes a new obligation, rule, or behavior.

        13. **Critical reminder**:
           - If the added line is metadata, boilerplate, front matter, or document header text, do not label it as **New**. Use **Non-substantive**.
           - The word "example" alone does not make a change **Demonstration**. Adding "is another example" to the end of an existing requirement/bullet, without adding an illustrative case, scenario, or visualization, is a minor **Clarification**. Use **Demonstration** only when the change actually adds example content or a visualization.
           - When snippets are empty or incomplete, treat them as unavailable, not proof that the requirement is new or deleted. Reconstruct the changed wording from the `-` and `+` lines in `diff_text` and verify it against the full-document context. Do not invent changes that are not present in the diff.

        **Removed text is judged by what replaces it in this diff.** If a complete requirement or section is removed and this diff adds nothing in its place, classify it as **Deletion**, even if other parts of the new document mention the same topic (for example, stating that there are no plans for it, or that it is left to a future decision). Those statements are separate diffs. Use **Meaning** only when a new behavior on the same topic is defined instead of the removed one.

        **Dropping an action is not Generalization.** If an action, obligation, plan or consequence is no longer stated (something will no longer be deprecated, removed, warned about, required or supported), the classification is **Meaning** when the rest of the requirement survives, and **Deletion** when the whole requirement is gone. **Generalization** is only for removing a limit on what the SAME behaviour applies to.

        **Correcting a term is a Mistake.** Replacing a technical term with the term for a different concept (for example "namespace" with "package") is **Mistake**.

        14. Classify removal of any complete requirement with no equivalent replacement as **Deletion**, whether or not it was redundant. Do not classify a removed requirement as Meaning unless it was replaced by a substantively different requirement.

        15. If a changed sentence is shorter but preserves its meaning, prefer **Summarization/shortening** over **Clarification** or **Non-substantive**. If the removed detail broadens the stated scope, prefer **Generalization** instead.
        """),
        ("user", f"""Analyze the changes for this specific requirement between two document versions.

        Requirement Old Content Snippet (from previous version):
        {{old_snippet}}

        Requirement New Content Snippet (in current version):
        {{new_snippet}}

        Requirement Diff:
        {{diff_text}}

        Full Document Context (Old Version):
        {{old_text}}

        Full Document Context (New Version):
        {{new_text}}

        Identify the PRIMARY reason for the requirement's change.
        
        CRITICAL RULES:
        1. Treat the `-` and `+` lines in the diff as primary evidence. An empty or partial old/new snippet is unavailable context, not proof that text was absent; compare the changed lines with the full old and new documents.
        2. If the change is only wording, grammar, punctuation, or editorial cleanup that does not add a new requirement, classify as 'Typo' or 'Non-substantive', not 'New'.
        3. Use 'Clarification' only when wording or added detail actually improves understanding or removes ambiguity. Pure editorial polish and RST/Markdown citation or reference-markup conversions that leave the requirement unchanged are 'Non-substantive'.
        3a. A citation/reference edit is purely Non-substantive only when the visible prose and its relationship to the cited claim are unchanged. Moving a citation into a sentence to make the source of a claim explicit can be a Clarification.
        4. If a requirement is newly added and actually introduces a new substantive rule, use 'New'.
        5. If the old snippet is empty but the text is merely a grammar/editorial fix or boilerplate, classify as 'Typo' or 'Non-substantive'.
        6. A timeline, applicability explanation, repeated explanation of existing content, or added examples/supported items that elaborate an existing requirement without changing its obligation are 'Clarification'. A changed obligation or behavior is 'Meaning'.
        7. A heading or label that corrects an objectively inaccurate description is 'Mistake'. Correcting an evident misspelling in a word or identifier is 'Typo'.
        7a. Correcting a factually incorrect technical term for a distinct concept is 'Mistake', not 'Generalization' or 'Clarification'.
        8. If both snippets exist and the change is only a small grammar fix (article, tense, comma, punctuation, syntax), use 'Typo'.
        9. If there is no real rule/behavior change and the edit is formatting-only, reference-markup conversion, or already-grammatical editorial polish that does not clarify meaning, choose 'Non-substantive'. If it fixes spelling, grammar, or sentence syntax, choose 'Typo'.
        10. Only use 'New' when there is a genuine newly introduced requirement, suggestion, alternative design, or future feature proposal with no equivalent predecessor.
        11. Do not classify a change as "Demonstration" just because it contains the word "example". For instance, appending "is another example" to an existing bullet without adding an illustrative case is a minor "Clarification". "Demonstration" requires actual example content or a visualization.
        12. Before classifying, ensure the diff entry contains only one independent change. Separate edits to different requirements, but keep a single sentence together when wording/citations are reordered within it.
        13. A shorter replacement is not automatically "Summarization/shortening": if specific alternatives, examples, or a restrictive qualification are removed while the core capability remains broader, classify it as "Generalization", not "Meaning".
        14. Removing redundant detail while preserving the original scope is "Summarization/shortening"; removing a restriction that broadens scope is "Generalization".
        15. A complete independently meaningful sentence or rule that is removed with no equivalent remaining is "Deletion", even if its surrounding paragraph remains.
        16. A pure module/identifier rename or markup conversion with no explanatory wording change is "Non-substantive". Adding a descriptor that explains the kind or role of an existing identifier (for example, identifying `zipfile` as a module) is "Clarification". A separate sentence explaining the reason for a rename may also be "Clarification".
        17. Correcting a technically false name for a distinct concept (for example, confusing a namespace with a package) is "Mistake"; apply it consistently to repeated occurrences.
        15. For grammar, classify deletion of an erroneous word and corrections such as "or" -> "nor" after "neither" as "Typo", unless its surrounding line wrapping also changed and has more meaningful change reason.
        16. Check that the reason type matches the explanation: e.g. if the explanation describes only editorial, formatting, or reference-markup changes and says the requirement is unchanged, use "Non-substantive", not "Clarification". Use "Clarification" only when the edit actually makes existing meaning clearer.
        17. Do not classify a less explicit rewrite as "Meaning" solely because specific details were removed. If that removal broadens the scope while preserving the core intent, use "Generalization"; reserve "Meaning" for a substantive change to the requirement's intent or behavior.
        18. A shorter sentence with the same meaning is "Summarization/shortening"; removal of further explanation that broadens the remaining statement is "Generalization".
        18a. A concise paraphrase of a sentence that preserves the same fact and scope is "Summarization/shortening", even if clause order or the grammatical subject changes. Do not classify it as Non-substantive merely because it appears beside reference-markup edits.
        19. Correcting a technically inaccurate term for a distinct concept is "Mistake" when a true concept name replaces a false one. Do not use "Mistake" merely because the wording is less specific or more general.
        20. Deletion requires removal of a whole requirement with no equivalent replacement. If part of a surviving requirement is removed, choose Generalization when this broadens scope, Summarization/shortening when scope is unchanged, and Meaning only when its obligation/intent changes.
        21. Removing a narrower implementation/deprecation detail while retaining a broader proposal is "Generalization" when the core direction is unchanged. If the topic or requirement is removed entirely with no replacement, use "Deletion".
        22. Extending a supported-module, file-format, API, or implementation list to include an additional item is "Generalization", not "Clarification" or "New".
        23. Replacing a name or label while preserving the same requirement may be "Non-substantive" if it does not alter scope or behavior. Use "Typo" for an evident misspelling or syntax correction, and "Meaning" only if the renamed identifier denotes a substantively different obligation or capability.
        24. If a technically inaccurate term is corrected consistently in multiple places, use "Mistake" across those occurrences.
        25. Keep a section heading with the associated body paragraph that states its proposal or requirement; never create a heading-only diff when its body is part of the same changed passage. Separate independently meaningful requirements within a body, but do not duplicate heading changes.
        26. Keep a pure deletion and a pure addition together only when they complete or rewrite the same requirement or paragraph in-place; do not merge unrelated requirements.
        27. A pure removal of part of an existing requirement is not automatically "Deletion"; use "Meaning" when the requirement survives with a slightly changed statement.
        28. If a separate prose sentence remains after markup-only edits have been split away, classify that prose on its own. When its clauses are reorganized to clarify the same claim or requirement, use "Clarification"; use "Summarization/shortening" only for redundant wording removed without improving clarity. Do not let nearby link or formatting changes affect its classification.
        29. Apply this precedence when categories appear to overlap:
            - Correcting a factually false statement or inaccurate technical term is "Mistake", even if the corrected term is broader. "Generalization" applies only when the old wording was accurate but narrower and the new wording expands its scope.
            - Removing an accurate restriction or explicit case while retaining a broader version of the same requirement is "Generalization", including deletion-only edits and additions to supported-item lists.
            - Reordering or reconstructing a sentence to make the same existing requirement clearer is "Clarification"; a change that only alters formatting, punctuation, or markup is "Non-substantive" (or "Typo" for a grammar correction).
            - Use "Deletion" when a complete independently meaningful requirement, rule, actionable sentence, or section is removed and has no equivalent replacement. A separate, unrelated addition elsewhere is not a replacement. This remains "Deletion" even if unrelated prose in the same paragraph survives. Do not use "Deletion" for a removed phrase or qualification when the same requirement survives.
            - Use "Meaning" only when an existing requirement remains but its obligation or intent changes; do not use it for a wholly removed independent requirement.
            - A change that only alters some visual decoration (such as a repeated-symbol underline or Markdown heading marker) is "Non-substantive"; classify changed text according to its meaning.
        
        Possible reason types:
        {reasons_prompt_list}
        
        {{feedback_section}}
        
        {{format_instructions}}
        """)
    ]

    prompt = ChatPromptTemplate.from_messages(prompt_messages)

    chain = prompt | llm | parser

    versions = {v['version_id']: v['content'] for v in state['versions']}
    updated_diffs = []

    # Check for feedback
    feedback = state.get('user_feedback')
    feedback_section = ""
    # legacy global feedback support
    if feedback and isinstance(feedback, str) and feedback != "approve":
        feedback_section = f"IMPORTANT: The user rejected a previous analysis with the following feedback/correction:\n'{feedback}'\nPlease adjust your analysis to respect this feedback."

    for diff in state['diffs']:
        # Logic for determining if we should analyze or skip
        should_analyze = False
        specific_reason = None
        specific_explanation = None

        # 1. Existing Feedback Check
        if isinstance(feedback, dict):
            # Check for structured feedback
            specific_reason = feedback.get(f"reason_{diff['diff_id']}")
            specific_explanation = feedback.get(
                f"explanation_{diff['diff_id']}")

            if specific_reason or specific_explanation:
                should_analyze = True

        # 2. Logic
        old_s = diff.get('old_content_snippet', '').strip()
        new_s = diff.get('new_content_snippet', '').strip()
        norm_old = " ".join(old_s.split())
        norm_new = " ".join(new_s.split())
        curr_reason_text = str(diff.get('reason_text', ''))
        curr_reason_lower = curr_reason_text.lower()

        if diff.get('is_resolved_move'):
            # Check if content actually changed or if it was an exact text move
            if norm_old and norm_new and norm_old != norm_new:
                # Content changed - analyze with LLM based on content
                should_analyze = True
            else:
                # Content identical: wording and meaning are unchanged, no relocation reason
                diff['reason_type'] = "Non-substantive"
                diff['reason_text'] = "The wording and meaning of the requirement remain unchanged."
                should_analyze = False
        elif diff.get('reason_type') == "Pending Analysis":
            should_analyze = True
        elif feedback == 'retry':
            # Legacy global retry
            should_analyze = True
        elif "relocated" in curr_reason_lower or "relocation" in curr_reason_lower:
            # Existing reason incorrectly mentions relocation: re-evaluate based on content
            if norm_old and norm_new and norm_old == norm_new:
                diff['reason_type'] = "Non-substantive"
                diff['reason_text'] = "The wording and meaning of the requirement remain unchanged."
                should_analyze = False
            else:
                should_analyze = True

        if not should_analyze:
            # Even if skipped, ensure no lingering "relocated" reason text
            if "relocated" in str(diff.get('reason_text', '')).lower():
                if norm_old and norm_new and norm_old == norm_new:
                    diff['reason_type'] = "Non-substantive"
                    diff['reason_text'] = "The wording and meaning of the requirement remain unchanged."
                else:
                    diff['reason_text'] = "Rephrasing and wording adjustments to the requirement."
            updated_diffs.append(diff)
            continue

        print(
            f"Analyzing diff {diff['diff_id']} (Reason: {specific_reason}, Exp: {specific_explanation})...")

        old_text = versions.get(diff['old_version_id'], "")
        new_text = versions.get(diff['new_version_id'], "")

        current_feedback_section = ""
        if specific_reason or specific_explanation:
            current_feedback_section = "IMPORTANT: The user rejected the previous analysis.\n"
            if specific_reason:
                current_feedback_section += f"- The user SPECIFIED the reason type must be: '{specific_reason}'.\n"
                current_feedback_section += "CRITICAL: You MUST output this exact reason type, even if you disagree or if it contradicts the definitions. Do not argue. Your task is to explain why this chosen type is correct.\n"
            if specific_explanation:
                current_feedback_section += f"- User Explanation/Context: '{specific_explanation}'.\n"
            current_feedback_section += (
                "Use the user's explanation as guidance, but base the result on the diff and document context. "
                "Write a concise reason explanation in your own words; do not copy the user's wording verbatim. "
                "Please adjust your analysis to strictly reflect this feedback."
            )
        elif feedback_section:
            # Fallback to global feedback
            current_feedback_section = feedback_section

        try:
            result = chain.invoke({
                "old_text": old_text,
                "new_text": new_text,
                "diff_text": diff['diff_text'],
                "old_snippet": diff.get('old_content_snippet', '') or "(Unavailable; use diff deletions and full old context)",
                "new_snippet": diff.get('new_content_snippet', '') or "(Unavailable; use diff additions and full new context)",
                "feedback_section": current_feedback_section,
                "format_instructions": parser.get_format_instructions()
            })

            diff['reason_type'] = result['reason_type']
            rt = result.get('reason_text', '').strip()

            # Sanitize any accidental references to relocation in the LLM output
            if "relocated" in rt.lower() or "relocation" in rt.lower():
                if norm_old and norm_new and norm_old == norm_new:
                    diff['reason_type'] = "Non-substantive"
                    rt = "The wording and meaning of the requirement remain unchanged."
                else:
                    cleaned_rt = re.sub(
                        r'(?i)\bthe requirement (?:text )?was relocated with\s*', '', rt)
                    cleaned_rt = re.sub(
                        r'(?i)\bthe requirement (?:text )?was relocated\b[^\.\n]*[\.\n]?', '', cleaned_rt)
                    cleaned_rt = re.sub(
                        r'(?i)\brelocated within the document\b[^\.\n]*[\.\n]?', '', cleaned_rt)
                    cleaned_rt = re.sub(
                        r'(?i)\brelocated to\b[^\.\n]*[\.\n]?', '', cleaned_rt)
                    cleaned_rt = cleaned_rt.strip()
                    if cleaned_rt:
                        cleaned_rt = cleaned_rt[0].upper() + cleaned_rt[1:]
                        rt = cleaned_rt
                    else:
                        rt = "Rephrasing and wording adjustments to the requirement."

            # Conservative safeguards only for obviously empty/boilerplate cases.
            if not specific_reason:
                d_diff = diff.get('diff_text', '')
                d_lines = [l for l in d_diff.splitlines() if l.strip()]
                has_minus = any(l.startswith('-') for l in d_lines)
                has_plus = any(l.startswith('+') for l in d_lines)
                old_val = diff.get('old_content_snippet', '').strip()
                new_val = diff.get('new_content_snippet', '').strip()

                # 1. Pure addition: no old content and no '-' lines
                if not old_val and not has_minus and has_plus and _looks_like_boilerplate_addition(d_diff, new_val):
                    diff['reason_type'] = "Non-substantive"
                    rt = "The added text is boilerplate or formatting-only and does not introduce a new requirement."

                # 2. Pure deletion: no new content and no '+' lines
                elif not new_val and not has_plus and has_minus:
                    # Deletion is for an entire redundant requirement.
                    # Partial removal or a changed surviving requirement must
                    # remain available to semantic LLM/classification reasoning.
                    if diff['reason_type'] != 'Deletion' and _is_whole_section_removal(
                        diff,
                        versions.get(diff["old_version_id"], ""),
                        versions.get(diff["new_version_id"], ""),
                    ):
                        diff['reason_type'] = "Deletion"
                        rt = "A whole section was removed and nothing was written in its place."

                # 3. Tiny grammar/article/punctuation correction.
                elif old_val and new_val and _is_typo_like_change(old_val, new_val):
                    if diff['reason_type'] in ('Clarification', 'Meaning', 'Mistake', 'Generalization', 'New', 'Non-substantive'):
                        diff['reason_type'] = "Typo"
                        rt = "Corrected grammar, punctuation, or wording syntax without changing the requirement's meaning."

                # 4. Shortening/summarization that preserves meaning.
                elif old_val and new_val and _is_summarization_shortening_change(old_val, new_val):
                    if diff['reason_type'] in ('Clarification'):
                        diff['reason_type'] = "Summarization/shortening"
                        rt = "Condensed or shortened the requirement wording without changing its substantive meaning."

                if (
                    old_val
                    and new_val
                    and _is_reference_markup_only_change(
                        old_val,
                        new_val,
                        versions.get(diff["old_version_id"], ""),
                        versions.get(diff["new_version_id"], ""),
                    )
                ):
                    diff['reason_type'] = "Non-substantive"
                    rt = (
                        "Only the reference/link markup changed; the visible "
                        "prose and destination remain the same."
                    )

            diff['reason_text'] = rt
        except Exception as e:
            print(f"Error analyzing diff {diff['diff_id']}: {e}")
            diff['reason_type'] = "Error"
            diff['reason_text'] = f"Analysis failed: {str(e)}"

        updated_diffs.append(diff)

    # Clear feedback after using it so we don't get stuck in a loop if we proceed
    # Actually, in the graph flow, if we loop back, we might want to keep it ONE time.
    # But usually, if we re-analyze, the next human review will reset it or provide new feedback.
    # We will clear it in the 'feedback' node reset or just assume state update handles it.
    # In LangGraph, we return the DIFFS update. We probably shouldn't clear 'user_feedback' here
    # explicitly unless we return it as None.
    # Let's return it as None to "consume" the feedback.

    # Calculate execution time
    start_time = state.get('start_time')
    if start_time:
        elapsed = time.time() - start_time
        print(f"--- Analysis Completed in {elapsed:.2f} seconds ---")

    return {"diffs": updated_diffs, "user_feedback": None}


def generate_json_node(state: AgentState) -> Dict[str, Any]:
    """Generate JSON output adhering to the new schema.

    The output contains:
    1. Top‑level document metadata (authors, headers, etc.)
    2. A ``versions`` dictionary keyed by version ID with minimal metadata
    3. A ``diffs`` list that references version IDs but does not duplicate
       full document information.

    Every changed line of every version transition is in some diff; states saved
    by older versions are completed first.
    """
    state = {**state, "diffs": ensure_state_coverage(state)}

    # Build a dictionary of versions keyed by version_id with minimal metadata
    versions_dict = {
        v['version_id']: {
            "version_id": v['version_id'],
            "commit_hash": v.get('commit_hash'),
            "date": v.get('date'),
            "num_lines": v.get('num_lines'),
            "content": v.get('content')
        }
        for v in state['versions']
    }

    # Build diffs list without redundant version information
    json_diffs = []
    for d in state['diffs']:
        old_v = versions_dict.get(d['old_version_id'])
        new_v = versions_dict.get(d['new_version_id'])
        json_diffs.append({
            "diff_id": d['diff_id'],
            "reason_type": d.get('reason_type'),
            "reason_text": d.get('reason_text'),
            "old_version": {
                "version_id": d['old_version_id'],
                "content": old_v.get('content') if old_v else "",
                "commit_hash": d.get('old_commit_hash'),
                "date": d.get('old_date'),
                "num_lines": old_v.get('num_lines') if old_v else None,
                "line_range": d.get('old_line_range'),
                "changed_lines": d['old_changed_lines'],
            },
            "new_version": {
                "version_id": d['new_version_id'],
                "content": new_v.get('content') if new_v else "",
                "commit_hash": d.get('new_commit_hash'),
                "date": d.get('new_date'),
                "num_lines": new_v.get('num_lines') if new_v else None,
                "line_range": d.get('new_line_range'),
                "changed_lines": d['new_changed_lines'],
            },
            "diff": d['diff_text'],
            "old_content_snippet": d.get('old_content_snippet', ''),
            "new_content_snippet": d.get('new_content_snippet', ''),
        })

    json_output = {
        "domain": state.get("domain", "Unknown Domain"),
        "number_of_versions": len(state['versions']),
        "document_metadata": {
            "num_lines_latest": state['versions'][-1].get('num_lines') if state['versions'] else 0,
            "total_authors": state.get("total_authors", 0),
            "document_popularity": state.get("document_popularity"),
            "authors_jobs": state.get("authors_jobs", {}),
            "headers": state.get("document_headers", {}),
            "authors": state.get("document_authors", []),
        },
        "versions": versions_dict,
        "diffs": json_diffs,
    }

    # Determine a safe base filename from the domain
    domain = state.get("domain", "Unknown Domain")
    base_name = os.path.basename(domain)
    name_root, _ = os.path.splitext(base_name)
    safe_name = "".join(c for c in name_root if c.isalnum()
                        or c in ('-', '_')).strip()
    if not safe_name:
        safe_name = "analysis"

    # Write JSON output
    reviewer = state.get("reviewer")
    if reviewer:
        outputs_dir = os.path.join(
            os.getcwd(), "dataset_reviewers", reviewer, "outputs")
    else:
        outputs_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(outputs_dir, exist_ok=True)
    output_filename = os.path.join(outputs_dir, f"output_{safe_name}.json")
    with open(output_filename, "w") as f:
        json.dump(json_output, f, indent=2)

    # Persist full state as pickle for later reuse
    if reviewer:
        states_dir = os.path.join(
            os.getcwd(), "dataset_reviewers", reviewer, "states")
    else:
        states_dir = os.path.join(os.getcwd(), "states")
    os.makedirs(states_dir, exist_ok=True)
    pickle_filename = os.path.join(states_dir, f"{safe_name}.pkl")
    state_to_save = dict(state)
    state_to_save["auto_open"] = True
    state_to_save["is_final"] = False
    with open(pickle_filename, "wb") as f:
        pickle.dump(state_to_save, f)

    return {"json_output": json_output, "diffs": state["diffs"]}


def generate_html_node(state: AgentState) -> Dict[str, Any]:
    print("--- Generating HTML ---")
    state = {**state, "diffs": ensure_state_coverage(state)}

    domain = state.get("domain", "Unknown")
    is_final = state.get("is_final", False)

    # Generate filename: report_{basename}.html
    base_name = os.path.basename(domain)
    name_root, _ = os.path.splitext(base_name)
    safe_name = "".join(c for c in name_root if c.isalnum()
                        or c in ('-', '_')).strip()
    if not safe_name:
        safe_name = "analysis"

    reviewer = state.get("reviewer")
    if is_final:
        if reviewer:
            reports_dir = os.path.join(
                os.getcwd(), "dataset_reviewers", reviewer, "final_reports")
        else:
            reports_dir = os.path.join(os.getcwd(), "final_reports")
        output_filename = os.path.join(
            reports_dir, f"final_report_{safe_name}.html")
    else:
        if reviewer:
            reports_dir = os.path.join(
                os.getcwd(), "dataset_reviewers", reviewer, "reports")
        else:
            reports_dir = os.path.join(os.getcwd(), "reports")
        output_filename = os.path.join(reports_dir, f"report_{safe_name}.html")

    versions_map = {v['version_id']: v for v in state['versions']}
    enriched_diffs = []
    for d in state['diffs']:
        d_enriched = dict(d)
        old_v = versions_map.get(d['old_version_id'])
        new_v = versions_map.get(d['new_version_id'])
        if old_v:
            d_enriched['old_author'] = ", ".join(
                old_v.get('authors', [])) if old_v.get('authors') else None
            d_enriched['old_author_job'] = old_v.get('author_job')
            d_enriched['old_num_lines'] = old_v.get('num_lines')
        if new_v:
            d_enriched['new_author'] = ", ".join(
                new_v.get('authors', [])) if new_v.get('authors') else None
            d_enriched['new_author_job'] = new_v.get('author_job')
            d_enriched['new_num_lines'] = new_v.get('num_lines')
        old_line_range = d.get('old_line_range')
        if (
            not old_line_range
            and old_v
            and d.get('old_content_snippet', '').strip()
        ):
            old_line_range = find_line_range(
                d['old_content_snippet'], old_v.get('content', '')
            )
        new_line_range = d.get('new_line_range')
        if (
            not new_line_range
            and new_v
            and d.get('new_content_snippet', '').strip()
        ):
            new_line_range = find_line_range(
                d['new_content_snippet'], new_v.get('content', '')
            )
        d_enriched['old_context'] = _source_context_for_diff(
            d.get('diff_text', ''),
            old_v.get('content', '') if old_v else '',
            '-',
            old_line_range,
            comparison_lines=[
                line[1:]
                for line in _diff_change_lines(d.get('diff_text', ''))
                if line.startswith('+')
            ],
            changed_line_numbers=d['old_changed_lines'],
        )
        d_enriched['new_context'] = _source_context_for_diff(
            d.get('diff_text', ''),
            new_v.get('content', '') if new_v else '',
            '+',
            new_line_range,
            comparison_lines=[
                line[1:]
                for line in _diff_change_lines(d.get('diff_text', ''))
                if line.startswith('-')
            ],
            changed_line_numbers=d['new_changed_lines'],
        )
        enriched_diffs.append(d_enriched)

    document_metadata = {
        "num_lines_latest": state['versions'][-1].get('num_lines') if state['versions'] else 0,
        "total_authors": state.get("total_authors", 0),
        "document_popularity": state.get("document_popularity"),
        "authors_jobs": state.get("authors_jobs", {}),
        "headers": state.get("document_headers", {}),
        "document_authors": state.get("document_authors", [])
    }

    html_path = render_html_report(
        domain=domain,
        num_versions=len(state['versions']),
        diffs=enriched_diffs,
        reason_types=list(REASON_DEFINITIONS.keys()),
        output_path=output_filename,
        is_final=is_final,
        document_metadata=document_metadata
    )

    # Auto-open (can be suppressed by setting auto_open=False in state, e.g. in batch runs)
    if state.get("auto_open") is not False:
        open_in_browser(html_path)

    return {"html_path": html_path, "diffs": state["diffs"]}


def feedback_node(state: AgentState) -> Dict[str, Any]:
    print("\n--- Waiting for User Feedback via HTML ---")
    print("Check the opened HTML file. Feedback server running at http://localhost:8000")

    feedback_data = {}
    event = threading.Event()

    class FeedbackHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == '/submit':
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode('utf-8'))

                feedback_data.update(data)

                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps(
                    {'status': 'received'}).encode('utf-8'))

                # Signal completion
                event.set()

        def do_OPTIONS(self):
            self.send_response(200)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.end_headers()

        def log_message(self, format, *args):
            return  # Silence logs

    server_address = ('localhost', 8000)
    httpd = HTTPServer(server_address, FeedbackHandler)

    # Run server in a separate thread
    server_thread = threading.Thread(target=httpd.serve_forever)
    server_thread.daemon = True
    server_thread.start()

    try:
        # Loop until event is set
        while not event.is_set():
            event.wait(1.0)
    except KeyboardInterrupt:
        print("\nUser interrupted. Shutting down server...")
        httpd.shutdown()
        return {"user_feedback": "approve"}

    httpd.shutdown()

    action = feedback_data.get('action', 'approve')

    print(f"User action: {action}")

    # Return feedback data directly (including action type like 'finish')
    return {"user_feedback": feedback_data}
