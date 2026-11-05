"""

Layer 3 (`views/`) — Modular Streamlit & Plotly UI Package for CommonSense DBS
Platform.

"""

from views.device_lead_view import DeviceLeadView, DeviceLeadViewMixin
from views.fooof_bursts_view import FooofBurstsView
from views.monopolar_review_view import MonopolarReviewView
from views.pac_cfc_view import PacCfcView
from views.streaming_view import StreamingView, StreamingViewMixin
from views.time_frequency_view import TimeFrequencyView
from views.timeline_view import (
    TimelineNavResult,
    TimelineView,
    TimelineViewMixin,
)


class SpectralCfcViewMixin(
    TimeFrequencyView,
    FooofBurstsView,
    PacCfcView,
    MonopolarReviewView,
):
    """
    Composite Spectral, Time-Frequency, PAC/CFC, and Monopolar Review View
    Mixin.
    """


__all__ = [
    "DeviceLeadView",
    "DeviceLeadViewMixin",
    "FooofBurstsView",
    "MonopolarReviewView",
    "PacCfcView",
    "SpectralCfcViewMixin",
    "StreamingView",
    "StreamingViewMixin",
    "TimeFrequencyView",
    "TimelineNavResult",
    "TimelineView",
    "TimelineViewMixin",
]
