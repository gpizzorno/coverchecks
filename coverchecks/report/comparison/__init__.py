"""Interface for the comparison paper's tables and figures.

python -m coverchecks.report.comparison --list
python -m coverchecks.report.comparison --install   # build, then copy into the folders `pyproject.toml` names
python -m coverchecks.report.comparison --check     # exit 1 if the paper is behind the data
"""

from __future__ import annotations

from research_helpers.build import Document

from coverchecks.report.comparison.figures import comparison_figures
from coverchecks.report.comparison.tables import comparison_tables

# the comparison paper
comparison = Document('comparison', comparison_tables, comparison_figures)
