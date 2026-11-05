"""Layer 1 (`dsp/`) — Pure Mathematical & Signal Processing Package.

Pure DSP package for the CommonSense DBS Platform. Contains zero UI dependencies
(`streamlit`, `plotly`, `st_aggrid` are strictly forbidden here).
"""

import sys as _sys

from dsp import fooof_analyzer, pats, stim_artifact_remover
from dsp.device_lead import DeviceLeadProcessor, DeviceLeadProcessorMixin
from dsp.fooof_bursts import FooofBurstsProcessor
from dsp.monopolar_review import MonopolarReviewProcessor
from dsp.pac_cfc import PacCfcProcessor
from dsp.primitives import SignalPrimitivesMixin
from dsp.streaming import StreamingProcessor, StreamingProcessorMixin
from dsp.time_frequency import TimeFrequencyProcessor
from dsp.timeline import TimelineProcessor, TimelineProcessorMixin

# Register backward-compatible module aliases so both `from dsp import pats`
# and `import pats` resolve cleanly across hot reloads.
_sys.modules["fooof_analyzer"] = fooof_analyzer
_sys.modules["pats"] = pats
_sys.modules["stim_artifact_remover"] = stim_artifact_remover


class SpectralCfcProcessorMixin(
    TimeFrequencyProcessor,
    FooofBurstsProcessor,
    PacCfcProcessor,
    MonopolarReviewProcessor,
):
    """Composite Spectral, Time-Frequency, PAC/CFC, and Monopolar DSP Mixin."""


__all__ = [
    "DeviceLeadProcessor",
    "DeviceLeadProcessorMixin",
    "FooofBurstsProcessor",
    "MonopolarReviewProcessor",
    "PacCfcProcessor",
    "SignalPrimitivesMixin",
    "SpectralCfcProcessorMixin",
    "StreamingProcessor",
    "StreamingProcessorMixin",
    "TimeFrequencyProcessor",
    "TimelineProcessor",
    "TimelineProcessorMixin",
    "fooof_analyzer",
    "pats",
    "stim_artifact_remover",
]
