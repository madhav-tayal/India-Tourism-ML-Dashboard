import sys
from pathlib import Path

# lets the tests import src/ and dashboard/ without installing the project
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
