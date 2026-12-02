"""让 pytest 从项目根目录运行时能 `import src....`（Windows/macOS/Linux 通用）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
