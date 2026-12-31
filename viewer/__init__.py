import os
import signal
import subprocess
import sys
from pathlib import Path


def main():
    viewer = Path(__file__).parents[1] / "instantgs/viewer/instantgs-viewer"
    if sys.platform == "win32":  # Its exec does not wait for the program.
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the viewer itself.
        sys.exit(subprocess.call([viewer.with_suffix(".exe"), *sys.argv[1:]]))
    os.execv(viewer, sys.argv)
