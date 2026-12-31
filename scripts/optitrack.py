"""OptiTrack vs forward kinematics of the arm TCPs. See `--help` and
modules/g7_openarm_optitrack/README.md.

    uv run scripts/optitrack.py auto
    uv run scripts/optitrack.py static
    uv run scripts/optitrack.py dynamic
    uv run scripts/optitrack.py plot
"""

import os
import sys

if "--sim" in sys.argv[1:]:  # off the robot's network, read when the modules below are imported
    os.environ.setdefault("G7_DDS_INTERFACE", "lo")

from g7_openarm_optitrack.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
