"""Interface for the criteria paper's tables and figures.

python -m coverchecks.report.criteria --list
python -m coverchecks.report.criteria --install   # build, then copy into the folders `pyproject.toml` names
python -m coverchecks.report.criteria --check     # exit 1 if the paper is behind the data
"""

from __future__ import annotations

from research_helpers.build import Document

from coverchecks.report.criteria.figures import criteria_figures
from coverchecks.report.criteria.tables import criteria_tables

# the criteria paper
criteria = Document('paper', criteria_tables, criteria_figures)
