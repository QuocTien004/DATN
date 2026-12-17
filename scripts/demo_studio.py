"""One local command starts the web client and its private simulation worker."""

import multiprocessing
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from demo_ui.studio.server import main

    main()
