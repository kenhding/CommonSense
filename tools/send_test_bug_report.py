"""Send a synthetic Zero-PHI test crash report to verify webhook setup."""

from __future__ import annotations

import os
import sys
from typing import Any


def run_webhook_smoke_test() -> int:
    """Build and send a synthetic Zero-PHI diagnostic report over HTTPS."""
    app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if app_root not in sys.path:
        sys.path.insert(0, app_root)

    # pylint: disable=import-outside-toplevel
    from core.config import resolve_bug_report_webhook_url
    from core.diagnostics import (
        FlightRecorder,
        build_zero_phi_crash_report,
        send_bug_report_webhook,
    )

    url = resolve_bug_report_webhook_url()
    if not url:
        print(
            "ERROR: BUG_REPORT_WEBHOOK_URL is empty in core/config.py "
            "(and COMMONSENSE_BUG_WEBHOOK_URL is unset)."
        )
        return 1

    state: dict[str, Any] = {}
    recorder = FlightRecorder(state)
    recorder.begin_rerun()
    recorder.record(
        "self_test",
        "Triggered CLI E2E webhook smoke test",
        {"mode": "cli_smoke_test"},
    )

    report: dict[str, Any] = {}
    try:
        raise RuntimeError(
            "Synthetic E2E Webhook Verification Test (safe to close issue)"
        )
    except RuntimeError as exc:
        report = build_zero_phi_crash_report(
            exc,
            panel="Diagnostic Webhook Self-Test",
            scope="panel",
            recorder=recorder,
            is_demo=True,
        )

    print(f"Sending synthetic Zero-PHI report [{report['report_id']}]...")
    result = send_bug_report_webhook(
        report,
        webhook_url=url,
        user_note="Automated E2E verification test — safe to close.",
    )
    print(f"HTTP Status : {result.status_code}")
    print(f"Success     : {result.ok}")
    print(f"Issue Ref   : {result.issue_reference or '(none)'}")
    print(f"Deduplicated: {result.deduplicated}")
    print(f"Message     : {result.message}")
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(run_webhook_smoke_test())
