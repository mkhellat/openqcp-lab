# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat
# Licensed under the GNU GPL version 3 or later.
"""Notebook cell helpers for the manifolds and Lie groups series.

`code(..., hide_input=True)` is the manifolds tutorial contract:
JupyterLab `source_hidden`, plus the nbconvert `hide-input` tag, so a
cell can launch a sibling demo without showing the stub.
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


# 00 is the Contents hub. 01–07 are the work notebooks, in reading order.
MANIFOLDS_ROSTER: list[tuple[str, str]] = [
    ("00_series_guide.ipynb", "Contents"),
    ("01_extrinsic_sphere_and_dg_toolset.ipynb", "Extrinsic sphere and DG toolset"),
    ("02_charts_atlases_tangent.ipynb", "Charts, atlases, tangent spaces"),
    ("03_lie_groups_exponential_map.ipynb", "Lie groups and the exponential map"),
    ("04_tier_a_applications.ipynb", "Tier A applications"),
    ("05_tier_b_light_labs.ipynb", "Tier B light labs"),
    ("06_tier_c_offramps.ipynb", "Tier C off-ramps"),
    ("07_bridge_product_formulas.ipynb", "Bridge: product formulas"),
]


def nav_bar(
    *,
    current: str,
    contents: str = "00_series_guide.ipynb",
    roster: list[tuple[str, str]] | None = None,
) -> str:
    """Return one line of same-directory markdown navigation.

    Work notebooks get
    ``← [prev title](file) · [Contents](contents) · [next title](file) →``.
    The previous link is omitted on the first work notebook and the
    next link is omitted on the last. Links are relative filenames in
    this folder. When ``current`` is the contents hub, the return value
    is the short line ``Contents (this page)`` and there is no
    prev/next bar; the hub builder should not insert that line.
    """
    items = list(MANIFOLDS_ROSTER if roster is None else roster)
    known = {filename for filename, _title in items}
    if current == contents:
        return "Contents (this page)"
    if current not in known:
        raise ValueError(f"unknown notebook {current!r}")
    work = [(filename, title) for filename, title in items if filename != contents]
    index = next(
        i for i, (filename, _title) in enumerate(work) if filename == current
    )
    parts: list[str] = []
    if index > 0:
        filename, title = work[index - 1]
        parts.append(f"← [{title}]({filename})")
    parts.append(f"[Contents]({contents})")
    if index + 1 < len(work):
        filename, title = work[index + 1]
        parts.append(f"[{title}]({filename}) →")
    return " · ".join(parts)


def nav_md(current: str) -> nbf.NotebookNode:
    """Markdown cell wrapping :func:`nav_bar` for ``current``."""
    return md(nav_bar(current=current))
