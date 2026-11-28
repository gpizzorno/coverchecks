"""Build, install, or check the criteria paper's floats.

python -m coverchecks.report.criteria --check
"""

import sys

from coverchecks.report.criteria import criteria

sys.exit(criteria.main())
