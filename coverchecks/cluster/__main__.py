"""Allow `python -m coverchecks.cluster ...`."""

import sys

from coverchecks.cluster.cli import main

if __name__ == '__main__':
    sys.exit(main())
