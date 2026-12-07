"""Resolve the task directory for profiling scripts run by file path."""
from pathlib import Path
import sys

PROFILING = Path(__file__).resolve().parent
ROOT = PROFILING.parents[1]
sys.path.insert(0, str(ROOT))
