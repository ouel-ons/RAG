"""Syntax-aware Python and heading-aware text segmentation."""
import ast
import re
from pathlib import Path

from src.models import MinimalSource


def windows(start: int, end: int, limit: int) -> list[tuple[int, int]]:
    """Cover a region with bounded, overlapping windows."""
    result = []
    while start < end:
        stop = min(end, start + limit)
        result.append((start, stop))
        if stop == end:
            break
        start = stop - min(200, limit // 5)
    return result


def chunk_file(path: str, text: str, limit: int) -> list[MinimalSource]:
    """Split Python at definitions and prose at Markdown headings.

    AST line numbers are converted using original text line offsets, preserving
    Unicode character positions rather than confusing them with byte offsets.
    Oversized sections use overlapping windows, never exceeding the limit.
    """
    if not 1 <= limit <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")
    boundaries = {0, len(text)}
    if Path(path).suffix == ".py":
        lines = text.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                    decorators = [d.lineno for d in node.decorator_list]
                    start_line = min([node.lineno] + decorators)
                    boundaries.add(offsets[start_line - 1])
        except (SyntaxError, ValueError):
            # A malformed source remains searchable without executing it.
            pass
    else:
        boundaries.update(m.start() for m in re.finditer(
            r"(?m)^#{1,6}\s+", text))
    spans = []
    points = sorted(boundaries)
    for a, b in zip(points, points[1:]):
        spans.extend(windows(a, b, limit))
    return [MinimalSource(file_path=path, first_character_index=a,
                          last_character_index=b)
            for a, b in spans if text[a:b].strip()]
