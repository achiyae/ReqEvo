import os
import sys
import pathlib
import webbrowser
import html
import difflib
import re
from collections import Counter
from jinja2 import Template

from agent.change_coverage import CoverageError, html_shows_all_changes

REASON_DEFINITIONS = {
    "Contradiction": "The change was introduced to fix a contradiction between two requirements of the same document.",
    "Mistake": "The change corrects a substantively false or logically inconsistent statement, not merely its wording.",
    "Typo": "The change corrects spelling, grammar, or sentence syntax without changing meaning.",
    "Generalization": "The requirement was changed to be more general, including removal of explicit details while its core requirement remains.",
    "Clarification": "The change adds or rephrases explanatory context, or restructures wording, to make an existing requirement's meaning, scope, applicability, or rationale clearer without changing its obligations.",
    "Meaning": "The requirement meaning/intention is changed (says something different).",
    "Summarization/shortening": "The change is made to summarize/shorten without changing meaning.",
    "Deletion": "A complete, independently meaningful requirement was removed with no equivalent replacement. Do NOT use this for a partial clause removal or for metadata, placeholders, or formatting.",
    "Demonstration": "An actual illustrative example or visualization was added to assist in understanding; merely labeling existing content as an example does not count.",
    "New": "A substantive new requirement, instruction, procedure, or actionable direction was added, with no equivalent predecessor in the old version.",
    "Non-substantive": "The change does not fit into any of the above categories (e.g. metadata removal, formatting changes, boilerplate)."
}


def _render_context_diff(
    old_context: list,
    new_context: list,
) -> str:
    rendered_lines = []

    token_pattern = re.compile(r"[^\W\d_]+|[\d_]|[^\w\s]", re.UNICODE)

    def flatten_context_units(context):
        units = []
        unit_refs = []
        for row in context:
            if row is None:
                units.append(None)
                unit_refs.append(None)
                continue
            if row.get("is_context_gap") and not row["text"]:
                units.append(None)
                unit_refs.append(None)
                continue
            for match in token_pattern.finditer(row["text"]):
                units.append(match.group(0))
                unit_refs.append((row, match.start(), match.end()))
        return units, unit_refs

    old_units, old_refs = flatten_context_units(old_context)
    new_units, new_refs = flatten_context_units(new_context)
    old_unit_changes = {}
    new_unit_changes = {}

    def mark_changed_units(unit_refs, changes):
        for unit_ref in unit_refs:
            if unit_ref is not None:
                row, start_index, end_index = unit_ref
                if not row.get("is_current_diff"):
                    continue
                changes.setdefault(id(row), set()).update(
                    range(start_index, end_index)
                )

    if not old_units:
        mark_changed_units(
            new_refs,
            new_unit_changes
        )
    elif not new_units:
        mark_changed_units(
            old_refs,
            old_unit_changes
        )
    else:
        unit_matcher = difflib.SequenceMatcher(
            None, old_units, new_units, autojunk=False
        )
        for tag, i1, i2, j1, j2 in unit_matcher.get_opcodes():
            if tag in ("delete", "replace"):
                mark_changed_units(
                    old_refs[i1:i2],
                    old_unit_changes
                )
            if tag in ("insert", "replace"):
                mark_changed_units(
                    new_refs[j1:j2],
                    new_unit_changes
                )

        old_changed_units = [
            unit for unit, ref in zip(old_units, old_refs)
            if ref is not None and ref[0].get("is_current_diff")
        ]
        new_changed_units = [
            unit for unit, ref in zip(new_units, new_refs)
            if ref is not None and ref[0].get("is_current_diff")
        ]
        if (
            old_changed_units != new_changed_units
            and Counter(old_changed_units) == Counter(new_changed_units)
        ):
            mark_changed_units(old_refs, old_unit_changes)
            mark_changed_units(new_refs, new_unit_changes)

    def render_line(
        prefix: str,
        row: dict,
        line_class: str = "",
        current_side_class: str = "",
        changed_char_indices=None,
    ) -> None:
        text = html.escape(row["text"])
        changed_char_indices = changed_char_indices or set()
        if row.get("is_current_diff") and changed_char_indices:
            token_change_class = (
                "diff-token-change-new" if prefix == "+"
                else "diff-token-change-old"
            )
            rendered_chars = []
            in_changed_span = False
            for char_index, character in enumerate(row["text"]):
                is_changed = (
                    char_index in changed_char_indices
                    and not character.isspace()
                )
                if is_changed and not in_changed_span:
                    rendered_chars.append(
                        f'<span class="{token_change_class}">'
                    )
                elif not is_changed and in_changed_span:
                    rendered_chars.append("</span>")
                rendered_chars.append(html.escape(character))
                in_changed_span = is_changed
            if in_changed_span:
                rendered_chars.append("</span>")
            text = "".join(rendered_chars)
        classes = " ".join(
            class_name
            for class_name in (line_class, current_side_class)
            if class_name
        )
        rendered_lines.append(
            f'<span class="diff-line {classes}">'
            f'{prefix}{text}</span>'
        )

    def render_gap() -> None:
        rendered_lines.append(
            '<span class="diff-line diff-gap">...</span>'
        )

    def is_gap(row) -> bool:
        return row is None or row.get("is_context_gap", False)

    if not old_context:
        for row in new_context:
            if is_gap(row):
                render_gap()
            elif row.get("is_comparison_only"):
                continue
            else:
                render_line(
                    "+" if row.get("is_current_diff") else " ", row,
                    "diff-added" if row.get("is_current_diff") else "",
                    "diff-current-new" if row.get("is_current_diff") else "",
                    changed_char_indices=new_unit_changes.get(id(row)),
                )
    elif not new_context:
        for row in old_context:
            if is_gap(row):
                render_gap()
            elif row.get("is_comparison_only"):
                continue
            else:
                render_line(
                    "-" if row.get("is_current_diff") else " ", row,
                    "diff-removed" if row.get("is_current_diff") else "",
                    "diff-current-old" if row.get("is_current_diff") else "",
                    changed_char_indices=old_unit_changes.get(id(row)),
                )
    else:
        old_keys = [
            None if is_gap(row) or row.get("is_comparison_only") else (
                row["text"],
                row.get("is_current_diff", False),
                "old" if row.get("is_current_diff") else "",
            )
            for row in old_context
        ]
        new_keys = [
            None if is_gap(row) or row.get("is_comparison_only") else (
                row["text"],
                row.get("is_current_diff", False),
                "new" if row.get("is_current_diff") else "",
            )
            for row in new_context
        ]
        matcher = difflib.SequenceMatcher(
            None, old_keys, new_keys, autojunk=False
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for old_row, new_row in zip(
                    old_context[i1:i2], new_context[j1:j2]
                ):
                    if is_gap(old_row) or is_gap(new_row):
                        render_gap()
                        continue
                    if (
                        old_row.get("is_comparison_only")
                        or new_row.get("is_comparison_only")
                    ):
                        continue
                    render_line(
                        " ",
                        old_row,
                        "diff-removed" if old_row.get(
                            "is_current_diff"
                        ) else "",
                        "diff-current-old" if old_row.get(
                            "is_current_diff"
                        ) else "",
                        changed_char_indices=old_unit_changes.get(
                            id(old_row)
                        ),
                    )
            elif tag in ("delete", "replace"):
                old_rows = old_context[i1:i2]
                for row in old_rows:
                    if is_gap(row):
                        render_gap()
                    elif row.get("is_comparison_only"):
                        continue
                    else:
                        current = row.get("is_current_diff")
                        render_line(
                            "-" if current else " ",
                            row,
                            "diff-removed" if current else "",
                            "diff-current-old" if current else "",
                            changed_char_indices=old_unit_changes.get(
                                id(row)
                            ),
                        )
            if tag in ("insert", "replace"):
                new_rows = new_context[j1:j2]
                for row in new_rows:
                    if is_gap(row):
                        render_gap()
                    elif row.get("is_comparison_only"):
                        continue
                    else:
                        current = row.get("is_current_diff")
                        render_line(
                            "+" if current else " ",
                            row,
                            "diff-added" if current else "",
                            "diff-current-new" if current else "",
                            changed_char_indices=new_unit_changes.get(
                                id(row)
                            ),
                        )

    return "\n".join(rendered_lines)


def _context_with_diff_fallback(
    context: list,
    diff_text: str,
    side_prefix: str,
) -> list:
    """Mark source rows for changed lines without appending duplicate context."""
    rows = [
        None if row is None else dict(row)
        for row in (context or [])
    ]
    changed_lines = [
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith(side_prefix)
        and not line.startswith(("--- ", "+++ "))
        and line[1:].strip()
    ]
    if not changed_lines:
        return rows

    remaining = Counter(" ".join(line.split()) for line in changed_lines)
    for row in rows:
        if row is None or not row.get("is_current_diff"):
            continue
        normalized = " ".join(row["text"].split())
        if remaining[normalized]:
            remaining[normalized] -= 1

    for row in rows:
        if row is None or row.get("is_current_diff"):
            continue
        normalized = " ".join(row["text"].split())
        if remaining[normalized]:
            row["is_current_diff"] = True
            remaining[normalized] -= 1

    if any(remaining.values()):
        # If context cannot represent every changed line, show the authoritative
        # diff lines in their source order rather than appending them out of order.
        return [
            {"text": line, "is_current_diff": True}
            for line in changed_lines
        ]
    return rows


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Requirement Evolution Analysis - {{ domain }}</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 20px; background-color: #f4f4f9; color: #333; }
        h1 { color: #2c3e50; }
        .container { max-width: 95%; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
        table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        th, td { border: 1px solid #ddd; padding: 12px; text-align: left; vertical-align: top; }
        th { background-color: #3498db; color: white; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        .diff-text { font-family: 'Consolas', 'Courier New', monospace; white-space: pre-wrap; background-color: #f8f9fa; padding: 5px; border-radius: 4px; border: 1px solid #e1e4e8; overflow-x: auto; }
        .reason-type { font-weight: bold; color: #2980b9; position: relative; display: inline-block; cursor: help; border-bottom: 1px dotted #2980b9; }
        .old-version { color: #c0392b; text-decoration: line-through; }
        .new-version { color: #27ae60; }
        .meta { margin-bottom: 20px; color: #7f8c8d; }
        
        /* Tooltip container */
        .tooltip .tooltiptext {
            visibility: hidden;
            width: 300px;
            background-color: #555;
            color: #fff;
            text-align: left;
            border-radius: 6px;
            padding: 10px;
            position: absolute;
            z-index: 1;
            bottom: 125%; /* Position the tooltip above the text */
            left: 50%;
            margin-left: -150px;
            opacity: 0;
            transition: opacity 0.3s;
            font-size: 0.9em;
            font-weight: normal;
            box-shadow: 0 2px 5px rgba(0,0,0,0.2);
            line-height: 1.4;
        }

        .tooltip .tooltiptext::after {
            content: "";
            position: absolute;
            top: 100%;
            left: 50%;
            margin-left: -5px;
            border-width: 5px;
            border-style: solid;
            border-color: #555 transparent transparent transparent;
        }

        .tooltip:hover .tooltiptext {
            visibility: visible;
            opacity: 1;
        }

        /* Git Style Diff */
        .diff-line { display: block; min-height: 1.2em; }
        .diff-added { background-color: #e6ffed; color: #22863a; }
        .diff-removed { background-color: #ffeef0; color: #b31d28; }
        .diff-header { color: #6f7781; font-weight: bold; }
        .diff-current-old { border-left: 5px solid #b31d28; padding-left: 6px; }
        .diff-current-new { border-left: 5px solid #22863a; padding-left: 6px; }
        .diff-token-change-old { background-color: #f3b3b8; color: #8f1721; font-weight: normal; padding: 0 1px; border-radius: 2px; }
        .diff-token-change-new { background-color: #a9e3b7; color: #176b2c; font-weight: normal; padding: 0 1px; border-radius: 2px; }
        .diff-gap { color: #6f7781; }
        
        /* Feedback Form */
        .feedback-cell { display: flex; flex-direction: column; gap: 10px; }
        .feedback-area { width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 4px; font-family: inherit; }
        .reason-select { width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 4px; background-color: white; }
        .submit-btn { display: block; width: 100%; padding: 15px; background-color: #2ecc71; color: white; border: none; border-radius: 4px; font-size: 1.2em; cursor: pointer; margin-top: 20px; transition: all 0.3s ease; }
        .submit-btn:hover { transform: translateY(-2px); box-shadow: 0 4px 15px rgba(0,0,0,0.2); opacity: 0.9; }
        label { font-weight: bold; font-size: 0.9em; color: #555; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Requirement Evolution: {{ domain }}</h1>
        <div class="meta" style="background-color: #f8f9fa; padding: 15px; border-radius: 6px; border-left: 4px solid #3498db; margin-bottom: 20px;">
            <p style="margin: 5px 0;"><strong>Number of Versions:</strong> {{ num_versions }}</p>
            {% if document_metadata %}
                {% if document_metadata.num_lines_latest %}
                <p style="margin: 5px 0;"><strong>Document Length (Latest Version):</strong> {{ document_metadata.num_lines_latest }} lines</p>
                {% endif %}
                {% if document_metadata.total_authors %}
                <p style="margin: 5px 0;"><strong>Total Unique Authors:</strong> {{ document_metadata.total_authors }}</p>
                {% endif %}
                {% if document_metadata.document_popularity %}
                <p style="margin: 5px 0;"><strong>Document Popularity:</strong> {{ document_metadata.document_popularity.value }} ({{ document_metadata.document_popularity.metric_name }})</p>
                {% endif %}
                {% if document_metadata.authors_jobs %}
                <p style="margin: 10px 0 5px 0;"><strong>Authors and Roles:</strong></p>
                <ul style="margin: 0; padding-left: 20px;">
                    {% for author, job in document_metadata.authors_jobs.items() %}
                    <li><strong>{{ author }}:</strong> {{ job }}</li>
                    {% endfor %}
                </ul>
                {% endif %}
            {% endif %}
        </div>
        
        <form id="feedbackForm">
            <table>
                <colgroup>
                    <col style="width: 50px;">
                    <col style="width: {% if final_mode %}60%{% else %}45%{% endif %};">
                    <col style="width: {% if final_mode %}35%{% else %}25%{% endif %};">
                    {% if not final_mode %}<col style="width: 25%;">{% endif %}
                </colgroup>
                <thead>
                    <tr>
                        <th>ID</th>
                        <th>Change Details</th>
                        <th>AI Analysis</th>
                        {% if not final_mode %}<th>Your Feedback</th>{% endif %}
                    </tr>
                </thead>
                <tbody>
                    {% for diff in diffs %}
                    <tr>
                        <td>{{ diff.diff_id }}</td>
                        <td>
                            <div><strong>From:</strong> {{ diff.old_version_id }} &rarr; <strong>To:</strong> {{ diff.new_version_id }}</div>
                            {% if diff.old_commit_hash %}
                            <div style="font-size: 0.8em; color: #666; margin-bottom: 5px;">
                                {{ diff.old_commit_hash[:7] }} ({{ diff.old_date }}) &rarr; {{ diff.new_commit_hash[:7] }} ({{ diff.new_date }})
                            </div>
                            {% endif %}
                            
                            <!-- Version-Level Metadata -->
                            <div style="font-size: 0.85em; color: #444; background-color: #f0f4f8; padding: 8px; border-radius: 4px; margin-bottom: 8px; border-left: 3px solid #2980b9;">
                                <div><strong>Old Version (v{{ diff.old_version_id }}):</strong> 
                                    {% if diff.old_author and diff.old_author != "Cached" and diff.old_author != "Unknown" %}by {{ diff.old_author }}{% if diff.old_author_job %} ({{ diff.old_author_job }}){% endif %}{% else %}unknown author{% endif %}
                                    {% if diff.old_num_lines %} | {{ diff.old_num_lines }} lines{% endif %}
                                </div>
                                <div style="margin-top: 4px;"><strong>New Version (v{{ diff.new_version_id }}):</strong> 
                                    {% if diff.new_author and diff.new_author != "Cached" and diff.new_author != "Unknown" %}by {{ diff.new_author }}{% if diff.new_author_job %} ({{ diff.new_author_job }}){% endif %}{% else %}unknown author{% endif %}
                                    {% if diff.new_num_lines %} | {{ diff.new_num_lines }} lines{% endif %}
                                </div>
                            </div>
                            
                            <div class="diff-text">{{ diff.html_diff | safe }}</div>
                        </td>
                        <td>
                            <div class="reason-type tooltip">{{ diff.reason_type }}
                                <span class="tooltiptext">{{ definitions[diff.reason_type] }}</span>
                            </div>
                            <p>{{ diff.reason_text }}</p>
                        </td>
                        {% if not final_mode %}
                        <td>
                            <div class="feedback-cell">
                                <div>
                                    <label for="reason_{{ diff.diff_id }}">Correct Reason Type:</label>
                                    <select id="reason_{{ diff.diff_id }}" name="reason_{{ diff.diff_id }}" class="reason-select">
                                        <option value="">(Confirm or Select correction)</option>
                                        {% for r_type in reason_types %}
                                        <option value="{{ r_type }}">{{ r_type }}</option>
                                        {% endfor %}
                                    </select>
                                </div>
                                
                                <div>
                                    <label for="explanation_{{ diff.diff_id }}">Explanation / Comment:</label>
                                    <textarea id="explanation_{{ diff.diff_id }}" name="explanation_{{ diff.diff_id }}" class="feedback-area" rows="3" placeholder="Explain why the analysis is wrong..."></textarea>
                                </div>
                            </div>
                        </td>
                        {% endif %}
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            
            {% if not final_mode %}
            <div style="margin-top: 20px; display: flex; gap: 10px;">
                <button type="button" class="submit-btn" onclick="submitFeedback('retry')" style="flex: 1; background-color: rgb(230, 230, 10); color: #333; font-weight: bold;">Submit Corrections & Re-Analyze</button>
                <button type="button" class="submit-btn" onclick="submitFeedback('finish')" style="flex: 1; background-color: #27ae60;">Finish Analysis (Save Final Report)</button>
            </div>
            {% endif %}
        </form>
    </div>

    {% if not final_mode %}
    <script>
        function submitFeedback(actionType) {
            const formData = {};
            const inputs = document.querySelectorAll('input, select, textarea');
            let hasFeedback = false;
            
            inputs.forEach(input => {
                const val = input.value.trim();
                if (val) {
                    formData[input.name] = val;
                    hasFeedback = true;
                }
            });
            
            formData['action'] = actionType;
            
            if (actionType === 'retry' && !hasFeedback) {
                if(!confirm("No feedback entered. Do you want to approve the current analysis?")) {
                    return;
                }
                formData['action'] = 'approve';
            }

            fetch('http://localhost:8000/submit', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            })
            .then(response => response.json())
            .then(data => {
                alert("Action submitted! You can close this tab/window now.");
                window.close();
            })
            .catch((error) => {
                console.error('Error:', error);
                alert("Submitted! (Note: Server might have closed if it received the response)");
            });
        }
    </script>
    {% endif %}
</body>
</html>
"""


def render_html_report(domain: str, num_versions: int, diffs: list, output_path: str = "report.html", reason_types: list = None, is_final: bool = False, document_metadata: dict = None):
    # Pre-process diffs to add html_diff field
    for diff in diffs:
        raw_diff = diff.get('diff_text') or ""
        raw_diff = raw_diff.replace('\r\n', '\n')
        html_lines = []
        for line in raw_diff.splitlines():
            escaped_line = html.escape(line)
            if line.startswith('@@'):
                html_lines.append(
                    f'<span class="diff-line diff-header">{escaped_line}</span>')
            elif line.startswith('+'):
                html_lines.append(
                    f'<span class="diff-line diff-added">{escaped_line}</span>')
            elif line.startswith('-'):
                html_lines.append(
                    f'<span class="diff-line diff-removed">{escaped_line}</span>')
            else:
                html_lines.append(
                    f'<span class="diff-line">{escaped_line}</span>')
        old_context = _context_with_diff_fallback(
            diff.get("old_context", []),
            raw_diff,
            "-",
        )
        new_context = _context_with_diff_fallback(
            diff.get("new_context", []),
            raw_diff,
            "+",
        )
        if old_context or new_context:
            diff['html_diff'] = _render_context_diff(
                old_context,
                new_context,
            )
        else:
            diff['html_diff'] = "\n".join(html_lines)
        if not html_shows_all_changes(diff['html_diff'], raw_diff):
            # The contextual view would hide a change: show the plain diff.
            diff['html_diff'] = "\n".join(html_lines)
            if not html_shows_all_changes(diff['html_diff'], raw_diff):
                raise CoverageError(
                    f"Diff {diff.get('diff_id')} cannot be shown completely.")

    if reason_types is None:
        reason_types = list(REASON_DEFINITIONS.keys())

    template = Template(HTML_TEMPLATE)
    html_content = template.render(
        domain=domain,
        num_versions=num_versions,
        diffs=diffs,
        reason_types=reason_types,
        definitions=REASON_DEFINITIONS,
        final_mode=is_final,
        document_metadata=document_metadata
    )

    # Use absolute path for robustness
    abs_path = os.path.abspath(output_path)

    # Ensure directory exists
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return abs_path


def open_in_browser(file_path: str):
    abs_path = os.path.abspath(file_path)
    uri = pathlib.Path(abs_path).as_uri()
    print(f"Opening report in browser: {uri}")
    try:
        if sys.platform == "win32":
            os.startfile(abs_path)
        else:
            webbrowser.open(uri)
    except Exception as e:
        try:
            webbrowser.open(uri)
        except Exception:
            print(f"Warning: Could not open browser automatically: {e}")
            print(f"Please open the report manually: {uri}")
