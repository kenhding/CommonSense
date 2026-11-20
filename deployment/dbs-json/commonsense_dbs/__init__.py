"""Lean Headless Processing SDK & Function-Calling API for Medtronic Percept.

Exposes pure JSON loading/merging, chronic LFP timeline residency, circadian
actigraphy & peri-event LFP analytics, 250 Hz streaming PATS/PARRM denoising,
FOOOF/bursts/time-frequency/PAC/CFC, acute 2 Hz BrainSense LFP dose-response &
sensing FOI checks, MCR v2.1 contact ranking, impedance & longitudinal session
deltas, and structured LLM/MCP tool dispatch without importing Streamlit,
Plotly, or AgGrid.
"""

from pathlib import Path
import sys

_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)


def _ensure_package_parent_on_path(target_path: list[str]) -> None:
    """Ensure the repository module root is importable for sibling packages."""
    if _PACKAGE_PARENT not in target_path:
        target_path.insert(0, _PACKAGE_PARENT)


_ensure_package_parent_on_path(sys.path)

# pylint: disable=wrong-import-position
from commonsense_dbs.engine import PerceptSession
from commonsense_dbs.tools_api import (
    ENGINE_TOOL_SCHEMAS,
    invoke_engine_tool,
    list_engine_tools,
    to_json_safe,
)
from dsp import (
    DeviceLeadProcessor,
    FooofBurstsProcessor,
    MonopolarReviewProcessor,
    PacCfcProcessor,
    StreamingProcessor,
    TimeFrequencyProcessor,
    TimelineProcessor,
    fooof_analyzer,
    pats,
    stim_artifact_remover,
)
from processor import DataProcessor

__version__ = "0.2.0"

__all__ = [
    "DataProcessor",
    "DeviceLeadProcessor",
    "ENGINE_TOOL_SCHEMAS",
    "FooofBurstsProcessor",
    "MonopolarReviewProcessor",
    "PacCfcProcessor",
    "PerceptSession",
    "StreamingProcessor",
    "TimeFrequencyProcessor",
    "TimelineProcessor",
    "__version__",
    "fooof_analyzer",
    "invoke_engine_tool",
    "list_engine_tools",
    "pats",
    "stim_artifact_remover",
    "to_json_safe",
]
