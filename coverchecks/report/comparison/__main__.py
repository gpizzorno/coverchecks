"""Build, install, or check the comparison paper's floats.

python -m coverchecks.report.comparison --check
"""

import sys

from coverchecks.report.comparison import comparison

sys.exit(comparison.main())
