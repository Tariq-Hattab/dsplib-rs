"""
###########################################################################
Runs MATLAB code and returns the arrays it emits.

The code calls ``emit(name, values)`` for each array. Every number is written
with 17 digits, so it reads back exactly.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def matlab_argument():
    """The path of the MATLAB executable, from ``--matlab``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--matlab", type=Path, required=True)
    return parser.parse_args().matlab


def literal(values):
    """A MATLAB row vector of the values."""
    return "[" + " ".join(repr(float(value)) for value in values) + "]"


def run_matlab(matlab, code):
    """The MATLAB version and the emitted arrays by name."""
    # Keep the files so cleanup cannot remove anything another process added.
    folder = Path(tempfile.mkdtemp(prefix="dsplib-matlab-"))
    print(f"Retaining MATLAB reference files in {folder}", file=sys.stderr)
    output = (folder / "arrays.json").as_posix()
    script = folder / "reference.m"
    output_literal = output.replace("'", "''")
    script_literal = script.as_posix().replace("'", "''")
    with script.open("x", encoding="utf-8") as source:
        source.write(
            f"f=fopen('{output_literal}','w');\n"
            "emit=@(name,v) fprintf(f,'\"%s\": [%s],\\n',name, ...\n"
            "  strjoin(compose('%.17g',v(:).'),','));\n"
            "fprintf(f,'{\\n');\n"
            f"{code}\n"
            'fprintf(f,\'"version": "%s"}\\n\',version);\n'
            "fclose(f);\n"
        )
    subprocess.run([str(matlab), "-batch", f"run('{script_literal}')"], check=True)
    arrays = json.loads(Path(output).read_text())
    return arrays.pop("version"), arrays
