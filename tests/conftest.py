"""Общие настройки тестов: корень репозитория в sys.path, чтобы работали `import app` и `import train`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
