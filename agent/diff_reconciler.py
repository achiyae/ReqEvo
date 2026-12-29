"""
Diff Reconciler Module for ReqEvo.

Detects requirements that were moved/relocated across diff hunks within a
version transition (V_k -> V_{k+1}), eliminates false pairings caused by Git diff
proximity, and cleans hunks before semantic separation.
"""

import difflib
import re
from typing import List, Dict, Any, Tuple, Optional
from agent.metadata_fetcher import find_line_range


def _normalize_text(text: str) -> str:
    """Normalize whitespace and line endings for comparison."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return "\n".join(lines)


def _token_normalize(text: str) -> str:
    """Normalize text to words for semantic similarity."""
    return " ".join(text.strip().split())


def extract_diff_blocks(hunk_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extracts contiguous deletion (-) blocks and addition (+) blocks from a diff hunk.
    Returns:
        (deleted_blocks, added_blocks)
        Each block is a dict: {
            'raw_lines': List[str],      # including '+' or '-' prefix
            'text': str,                 # lines with prefix removed
            'norm_text': str             # normalized text for matching
        }
    """
    hunk_text = hunk_text.replace('\r\n', '\n')
    lines = hunk_text.splitlines()
    deleted_blocks = []
    added_blocks = []

    current_del = []
    current_add = []

    def _flush_del():
        nonlocal current_del
        if current_del:
            text = "\n".join(l[1:] for l in current_del)
            norm = _normalize_text(text)
            if len(norm) >= 15:  # Ignore trivial tokens like '{' or single words
                deleted_blocks.append({
                    'raw_lines': list(current_del),
                    'text': text,
                    'norm_text': norm
                })
            current_del = []

    def _flush_add():
        nonlocal current_add
        if current_add:
            text = "\n".join(l[1:] for l in current_add)
            norm = _normalize_text(text)
            if len(norm) >= 15:
                added_blocks.append({
                    'raw_lines': list(current_add),
                    'text': text,
                    'norm_text': norm
                })
            current_add = []

    for line in lines:
        if line.startswith('@@') or line.startswith('---') or line.startswith('+++'):
            continue
        if line.startswith('-'):
            _flush_add()
            current_del.append(line)
        elif line.startswith('+'):
            _flush_del()
            current_add.append(line)
        else:
            # Context line (starts with ' ' or empty)
            _flush_del()
            _flush_add()

    _flush_del()
    _flush_add()

    return deleted_blocks, added_blocks


def resolve_transition_moves_and_hunks(
    valid_hunks: List[str],
    old_content: str,
    new_content: str
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Scans all hunks in a single version transition (V_k -> V_{k+1}).
    Identifies moved blocks (text added in one location and deleted in another).
    
    Returns:
        resolved_moves: List of pre-constructed requirement dicts for moved blocks.
        cleaned_hunks: List of hunks with moved blocks stripped out.
    """
    if not valid_hunks:
        return [], []

    # 1. Extract all deletion blocks and addition blocks with hunk pointers
    hunk_del_blocks: List[List[Dict[str, Any]]] = []
    hunk_add_blocks: List[List[Dict[str, Any]]] = []

    for h in valid_hunks:
        del_b, add_b = extract_diff_blocks(h)
        hunk_del_blocks.append(del_b)
        hunk_add_blocks.append(add_b)

    matched_pairs: List[Tuple[int, int, Dict[str, Any], Dict[str, Any]]] = []
    used_del = set()  # (hunk_idx, block_idx)
    used_add = set()  # (hunk_idx, block_idx)

    # Pass 1: Exact normalized text matches across different locations
    for d_h_idx, d_blocks in enumerate(hunk_del_blocks):
        for d_idx, d_b in enumerate(d_blocks):
            if (d_h_idx, d_idx) in used_del:
                continue
            for a_h_idx, a_blocks in enumerate(hunk_add_blocks):
                for a_idx, a_b in enumerate(a_blocks):
                    if (a_h_idx, a_idx) in used_add or d_h_idx == a_h_idx:
                        continue
                    # Must have identical normalized text
                    if d_b['norm_text'] == a_b['norm_text']:
                        matched_pairs.append((d_h_idx, a_h_idx, d_b, a_b))
                        used_del.add((d_h_idx, d_idx))
                        used_add.add((a_h_idx, a_idx))
                        break
                if (d_h_idx, d_idx) in used_del:
                    break

    # Pass 2: High-similarity fuzzy matches (Sequencematcher ratio >= 0.88 for moved & slightly edited blocks)
    for d_h_idx, d_blocks in enumerate(hunk_del_blocks):
        for d_idx, d_b in enumerate(d_blocks):
            if (d_h_idx, d_idx) in used_del:
                continue
            best_ratio = 0.0
            best_match = None
            best_a_coords = None

            d_tok = _token_normalize(d_b['text'])
            if len(d_tok) < 40:  # Only for substantive text blocks
                continue

            for a_h_idx, a_blocks in enumerate(hunk_add_blocks):
                if d_h_idx == a_h_idx:
                    continue
                for a_idx, a_b in enumerate(a_blocks):
                    if (a_h_idx, a_idx) in used_add:
                        continue
                    a_tok = _token_normalize(a_b['text'])
                    if len(a_tok) < 40:
                        continue

                    ratio = difflib.SequenceMatcher(None, d_tok, a_tok).ratio()
                    if ratio >= 0.88 and ratio > best_ratio:
                        best_ratio = ratio
                        best_match = a_b
                        best_a_coords = (a_h_idx, a_idx)

            if best_match and best_a_coords:
                matched_pairs.append((d_h_idx, best_a_coords[0], d_b, best_match))
                used_del.add((d_h_idx, d_idx))
                used_add.add(best_a_coords)

    resolved_moves: List[Dict[str, Any]] = []

    # 2. Build resolved requirement objects for each matched move
    for d_h_idx, a_h_idx, d_b, a_b in matched_pairs:
        old_snippet = d_b['text'].strip()
        new_snippet = a_b['text'].strip()

        old_lr = find_line_range(old_snippet, old_content, diff_mode="old")
        new_lr = find_line_range(new_snippet, new_content, diff_mode="new")

        # Build clean unified diff for the move: '-' lines followed by '+' lines
        diff_lines = []
        for l in d_b['raw_lines']:
            diff_lines.append(l)
        for l in a_b['raw_lines']:
            diff_lines.append(l)
        move_diff = "\n".join(diff_lines)

        # Check if text is identical or modified
        if d_b['norm_text'] == a_b['norm_text']:
            reason_type = "Non-substantive"
            reason_text = "The wording and meaning of the requirement remain unchanged."
            is_resolved_move = True
        else:
            reason_type = "Pending Analysis"
            reason_text = "Pending..."
            is_resolved_move = False

        # Extract title / summary from first line
        first_line = new_snippet.splitlines()[0].strip() if new_snippet else old_snippet.splitlines()[0].strip()
        req_name = first_line[:60] + ("..." if len(first_line) > 60 else "")

        resolved_moves.append({
            "requirement_name": req_name,
            "old_content": old_snippet,
            "new_content": new_snippet,
            "diff_text": move_diff,
            "old_line_range": old_lr,
            "new_line_range": new_lr,
            "reason_type": reason_type,
            "reason_text": reason_text,
            "is_resolved_move": is_resolved_move
        })

    # 3. Clean hunks: remove matched lines from the original hunks
    cleaned_hunks: List[str] = []

    # Map of lines to remove per hunk
    del_lines_to_remove: Dict[int, List[List[str]]] = {}
    add_lines_to_remove: Dict[int, List[List[str]]] = {}

    for d_h_idx, a_h_idx, d_b, a_b in matched_pairs:
        del_lines_to_remove.setdefault(d_h_idx, []).append(d_b['raw_lines'])
        add_lines_to_remove.setdefault(a_h_idx, []).append(a_b['raw_lines'])

    for h_idx, raw_hunk in enumerate(valid_hunks):
        h_lines = raw_hunk.splitlines()

        # Remove deleted blocks belonging to this hunk
        for raw_lines in del_lines_to_remove.get(h_idx, []):
            h_lines = _remove_subsequence(h_lines, raw_lines)

        # Remove added blocks belonging to this hunk
        for raw_lines in add_lines_to_remove.get(h_idx, []):
            h_lines = _remove_subsequence(h_lines, raw_lines)

        # Check if the hunk still has any '+' or '-' lines
        has_changes = any(l.startswith('+') or l.startswith('-') for l in h_lines)
        if has_changes:
            # Strip trailing/leading empty lines without stripping context line leading spaces
            while h_lines and not h_lines[0]:
                h_lines.pop(0)
            while h_lines and not h_lines[-1]:
                h_lines.pop()
            if h_lines:
                cleaned_hunks.append("\n".join(h_lines))

    return resolved_moves, cleaned_hunks


def _remove_subsequence(full_list: List[str], sub_list: List[str]) -> List[str]:
    """Removes the first occurrence of sub_list from full_list."""
    if not sub_list or len(sub_list) > len(full_list):
        return full_list

    n = len(sub_list)
    for i in range(len(full_list) - n + 1):
        if full_list[i:i+n] == sub_list:
            return full_list[:i] + full_list[i+n:]

    # Fallback: remove line by line if contiguous match not exact
    res = list(full_list)
    for s in sub_list:
        if s in res:
            res.remove(s)
    return res


def reconcile_separated_diffs(
    diffs: List[Dict[str, Any]],
    old_content: str,
    new_content: str
) -> List[Dict[str, Any]]:
    """
    Post-separation validation and reconciliation pass across diffs for a transition:
    1. Checks if any diff still has old deleted lines that belong to a moved block
       already handled by a relocation diff, and removes them.
    2. Separates false adjacent pairs where old_content and new_content are completely
       unrelated requirements.
    3. Re-verifies line ranges using find_line_range.
    """
    reconciled = []
    
    # Collect all moved snippets
    moved_snippets = set()
    for d in diffs:
        if d.get('is_resolved_move') or (
            d.get('old_content_snippet', '').strip() 
            and d.get('new_content_snippet', '').strip() 
            and _normalize_text(d['old_content_snippet']) == _normalize_text(d['new_content_snippet'])
        ):
            snippet = d.get('old_content_snippet', '').strip() or d.get('old_content', '').strip()
            if snippet:
                moved_snippets.add(_normalize_text(snippet))

    for d in diffs:
        old_snip = (d.get('old_content_snippet') or d.get('old_content') or "").strip()
        new_snip = (d.get('new_content_snippet') or d.get('new_content') or "").strip()
        diff_text = (d.get('diff_text') or d.get('diff') or "").strip()

        # If this diff is NOT the move itself, but its old_content is one of the moved snippets
        # while new_content is totally different (e.g. Diff 4 in PEP-0808):
        if old_snip and new_snip and not d.get('is_resolved_move'):
            if _normalize_text(old_snip) in moved_snippets:
                # The old_content was a moved requirement!
                # It does NOT belong to this new_content addition!
                # Strip it from this diff:
                d['old_content_snippet'] = ""
                d['old_line_range'] = None
                
                # Clean diff_text: remove the '-' lines matching old_snip
                new_diff_lines = []
                for line in diff_text.splitlines():
                    if line.startswith('-'):
                        line_text = line[1:].strip()
                        if any(line_text in moved_text for moved_text in moved_snippets):
                            continue
                    new_diff_lines.append(line)
                d['diff_text'] = "\n".join(new_diff_lines).strip()
                
                # If reason_type was falsely set to 'Meaning' due to false pairing, change to 'New'
                if d.get('reason_type') in ('Meaning', 'Mistake', 'Clarification'):
                    d['reason_type'] = "New"
                    r_text = d.get('reason_text', '')
                    if "replaces" in r_text.lower() or "replaced" in r_text.lower():
                        d['reason_text'] = f"Newly added specification for: {new_snip.splitlines()[0][:80]}..."

        # Re-verify line ranges
        if d.get('old_content_snippet'):
            d['old_line_range'] = find_line_range(
                snippet=d['old_content_snippet'],
                content=old_content,
                diff_text=d.get('diff_text', ''),
                diff_mode="old"
            )
        else:
            d['old_line_range'] = None

        if d.get('new_content_snippet'):
            d['new_line_range'] = find_line_range(
                snippet=d['new_content_snippet'],
                content=new_content,
                diff_text=d.get('diff_text', ''),
                diff_mode="new"
            )
        else:
            d['new_line_range'] = None

        reconciled.append(d)

    return reconciled
