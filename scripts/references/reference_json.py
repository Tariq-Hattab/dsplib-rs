"""
###########################################################################
The JSON format of the reference files in each crate's ``tests/data``.

Nested values are indented by two spaces. Lists of plain values wrap at 100
columns. The key before a list does not count. Every number keeps its spelling.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
from pathlib import Path

WIDTH = 100
INDENT = 2


class Number(str):
    """A number with its original spelling."""


def parse(text):
    """Reads JSON and keeps the spelling of every number."""
    return json.loads(
        text,
        parse_float=Number,
        parse_int=Number,
        parse_constant=Number,
    )


def layout(document):
    """The layout of a document in memory. NaN and infinity raise ``ValueError``."""
    return layout_text(json.dumps(document, allow_nan=False))


def layout_text(text):
    """The layout of JSON text, with a final newline."""
    return _value(parse(text), 0) + "\n"


def description(doc):
    """The description in a module docstring, without its frame and license."""
    return doc.strip("#\n").partition("\n\nLicense:")[0]


def data_folder(script):
    """The ``tests/data`` folder of the crate that holds ``script``."""
    return Path(script).resolve().parents[1] / "tests" / "data"


def write_reference(script, name, document):
    """Writes a document to the file ``name`` in ``data_folder(script)``.

    Returns the path.
    """
    path = data_folder(script) / name
    text = layout(document)
    # Python 3.7, used by spherecluster, takes newline on open().
    with path.open("w", encoding="utf-8", newline="\n") as output:
        output.write(text)
    return path


def write_new(path, document):
    """Writes a document to a new file. An existing file raises ``FileExistsError``."""
    with Path(path).open("x", encoding="utf-8", newline="\n") as output:
        output.write(layout(document))


def _scalar(value):
    if isinstance(value, Number):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _value(value, indent):
    if isinstance(value, dict) and value:
        names = (json.dumps(name, ensure_ascii=False) for name in value)
        inner = indent + INDENT
        items = (_value(item, inner) for item in value.values())
        rows = [f"{name}: {item}" for name, item in zip(names, items)]
        return _block("{", rows, "}", indent)
    if isinstance(value, list):
        if any(isinstance(item, (dict, list)) and item for item in value):
            rows = [_value(item, indent + INDENT) for item in value]
            return _block("[", rows, "]", indent)
        return _plain_list([_scalar(item) for item in value], indent)
    return _scalar(value)


def _block(start, rows, end, indent):
    pad = " " * (indent + INDENT)
    body = ",\n".join(pad + row for row in rows)
    return f"{start}\n{body}\n{' ' * indent}{end}"


def _plain_list(items, indent):
    line = f"[{', '.join(items)}]"
    if indent + len(line) <= WIDTH:
        return line
    pad = " " * (indent + INDENT)
    words = [item + "," for item in items[:-1]] + items[-1:]
    lines = []
    current = pad + words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) >= WIDTH:
            lines.append(current)
            current = pad + word
        else:
            current += " " + word
    lines.append(current)
    body = "\n".join(lines)
    return f"[\n{body}\n{' ' * indent}]"
