"""Interface for generating the papers' tables and figures from this repository's results.

Usage::

    python -m coverchecks.report.criteria --list       # what the criteria paper carries
    python -m coverchecks.report.criteria              # build into its build folder
    python -m coverchecks.report.criteria --install    # ... and copy into the folders `pyproject.toml` names
    python -m coverchecks.report.criteria --check      # exit 1 if the criteria paper is behind the data

    python -m coverchecks.report.comparison --check    # the same, for the comparison paper
"""
