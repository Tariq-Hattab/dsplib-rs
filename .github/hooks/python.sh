#!/bin/sh
# SPDX-FileCopyrightText: 2026 Tariq Hattab
# SPDX-FileContributor: Tariq Hattab
# SPDX-License-Identifier: AGPL-3.0-or-later

set -eu
for python in .deps/checks/Scripts/python.exe .deps/checks/bin/python python3 python py; do
  if command -v "$python" >/dev/null 2>&1 &&
    "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    exec "$python" "$@"
  fi
done
echo "Git hooks require Python 3.11 or newer. See docs/testing.md#tools." >&2
exit 1
