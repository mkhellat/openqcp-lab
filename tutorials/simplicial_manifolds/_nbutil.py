# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Notebook cell helpers for the simplicial-manifolds series.

`code(..., hide_input=True)` matches the manifolds tutorial: JupyterLab
`source_hidden`, plus the nbconvert `hide-input` tag, so a cell can
launch a sibling demo without showing the stub.

`nav_bar` is the prev / Contents / next strip for notebooks 01–06.
The series guide is the Contents hub and does not get a bar.
"""

from __future__ import annotations

import re

import nbformat as nbf


def fix_math(source: str) -> str:
    """Use $ / $$ like the rest of openqcp-lab (MathJax-reliable)."""
    source = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: "$$" + m.group(1) + "$$",
        source,
        flags=re.S,
    )
    source = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: "$" + m.group(1) + "$",
        source,
        flags=re.S,
    )
    return source


def md(source: str, *, collapsed: bool | None = None) -> nbf.NotebookNode:
    cell = nbf.v4.new_markdown_cell(fix_math(source.strip() + "\n"))
    if collapsed is not None:
        cell.metadata["jp-MarkdownHeadingCollapsed"] = collapsed
    return cell


def code(source: str, *, hide_input: bool = False) -> nbf.NotebookNode:
    cell = nbf.v4.new_code_cell(source.strip() + "\n")
    if hide_input:
        # JupyterLab collapses the source; nbconvert hide-input tag as backup.
        cell.metadata["jupyter"] = {"source_hidden": True, "outputs_hidden": False}
        tags = list(cell.metadata.get("tags", []))
        if "hide-input" not in tags:
            tags.append("hide-input")
        cell.metadata["tags"] = tags
    return cell


# Series order. 00 is the Contents hub; 01–06 are the work notebooks.
SIMPLICIAL_ROSTER: list[tuple[str, str]] = [
    ("00_series_guide.ipynb", "Contents"),
    ("01_simplicial_complexes.ipynb", "Simplicial complexes"),
    ("02_combinatorial_manifolds.ipynb", "Combinatorial manifolds"),
    ("03_surfaces_and_euler.ipynb", "Surfaces and Euler characteristic"),
    ("04_three_manifolds_recognition.ipynb", "Three-manifolds and recognition"),
    ("05_dimension_four_and_higher.ipynb", "Dimension four and higher"),
    ("06_applications.ipynb", "Applications"),
]


def nav_bar(
    *,
    current: str,
    contents: str = "00_series_guide.ipynb",
    roster: list[tuple[str, str]] | None = None,
) -> str:
    """Markdown ← prev · Contents · next → ; omit missing ends.

    For current==contents: no bar (hub only).
    Relative same-dir links; human titles from roster.
    """
    series = SIMPLICIAL_ROSTER if roster is None else roster
    titles = {name: title for name, title in series}
    if current == contents:
        return ""
    if current not in titles:
        raise ValueError(f"notebook {current!r} is not in the series roster")
    work = [(name, title) for name, title in series if name != contents]
    index = next(i for i, (name, _) in enumerate(work) if name == current)
    parts: list[str] = []
    if index > 0:
        prev_name, prev_title = work[index - 1]
        parts.append(f"[← {prev_title}]({prev_name})")
    contents_title = titles.get(contents, "Contents")
    parts.append(f"[{contents_title}]({contents})")
    if index + 1 < len(work):
        next_name, next_title = work[index + 1]
        parts.append(f"[{next_title} →]({next_name})")
    return " · ".join(parts)


def nav_md(
    current: str,
    *,
    contents: str = "00_series_guide.ipynb",
    roster: list[tuple[str, str]] | None = None,
) -> nbf.NotebookNode:
    """Markdown cell for ``nav_bar`` on a work notebook."""
    text = nav_bar(current=current, contents=contents, roster=roster)
    if not text:
        raise ValueError(f"no navigation bar for hub notebook {current!r}")
    return md(text)


def contents_links(
    *,
    sections: list[tuple[str, list[tuple[str, str]]]],
) -> str:
    """Sectioned Contents markdown: one bullet link per notebook."""
    blocks: list[str] = ["## Contents", "", "You are here: Contents.", ""]
    for heading, items in sections:
        blocks.append(f"### {heading}")
        blocks.append("")
        for filename, title in items:
            blocks.append(f"- [{title}]({filename})")
        blocks.append("")
    return "\n".join(blocks).rstrip()
