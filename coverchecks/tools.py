"""Module providing the folder for built binaries and R libraries."""

from __future__ import annotations

import os
from pathlib import Path

# variable pointing to the tools folder
TOOLS_ENV = 'COVERCHECKS_TOOLS'


def tools_dir() -> Path:
    """Return the folder for built tools.

    It is ``$COVERCHECKS_TOOLS`` if set, else ``$XDG_DATA_HOME/coverchecks``, else
    ``~/.local/share/coverchecks``.
    """
    explicit = os.environ.get(TOOLS_ENV)
    if explicit:
        return Path(explicit).expanduser()
    return Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share') / 'coverchecks'
