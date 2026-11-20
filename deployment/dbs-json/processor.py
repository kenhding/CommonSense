"""
Core DataProcessor facade composing the pure mathematical & DSP layer (`dsp/`).

Contains zero UI dependencies (`streamlit`, `plotly`, `st_aggrid` are strictly
excluded) and zero runtime module-table monkey-patching.
"""

from dsp import (
    DeviceLeadProcessorMixin,
    FooofBurstsProcessor,
    MonopolarReviewProcessor,
    PacCfcProcessor,
    SignalPrimitivesMixin,
    SpectralCfcProcessorMixin,
    StreamingProcessorMixin,
    TimeFrequencyProcessor,
    TimelineProcessorMixin,
)


class DataProcessor(
    DeviceLeadProcessorMixin,
    SpectralCfcProcessorMixin,
    StreamingProcessorMixin,
    TimelineProcessorMixin,
    SignalPrimitivesMixin,
):
    """Unified pure-Python/NumPy/SciPy DSP facade for CommonSense DBS."""

    @classmethod
    def parse_bipolar_channel_contacts(cls, ch_str: str) -> dict:
        """Parse bipolar channel contact tokens and hemisphere metadata."""
        return cls._parse_bipolar_channel_contacts(ch_str)

    @classmethod
    def extract_active_clinical_contacts(cls, raw_json: dict) -> dict:
        """Extract active clinical stimulation contacts per hemisphere."""
        return cls._extract_active_clinical_contacts(raw_json)


__all__ = [
    "DataProcessor",
    "DeviceLeadProcessorMixin",
    "FooofBurstsProcessor",
    "MonopolarReviewProcessor",
    "PacCfcProcessor",
    "SignalPrimitivesMixin",
    "SpectralCfcProcessorMixin",
    "StreamingProcessorMixin",
    "TimeFrequencyProcessor",
    "TimelineProcessorMixin",
]
