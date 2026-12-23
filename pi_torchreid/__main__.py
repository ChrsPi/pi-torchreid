"""Makes ``python -m pi_torchreid`` the same as ``pi-torchreid``."""

import sys

from pi_torchreid.cli import main

if __name__ == "__main__":  # processes that read images may import this file again
    sys.exit(main())
