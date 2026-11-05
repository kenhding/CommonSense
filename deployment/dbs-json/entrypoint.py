"""Standalone launcher and output filter for the CommonSense DBS Platform."""

import os
import socket
import sys
import threading
import time
import webbrowser

import streamlit.web.cli as stcli

# Disable Streamlit usage statistics and remote reporting prompts
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
os.environ["STREAMLIT_TELEMETRY_OPT_OUT"] = "true"

_FILTERED_PROMO_PHRASES = (
    "Help agents write better",
    "streamlit skills",
    "official Streamlit skills",
    "Enter your email",
)


class CleanOutputFilter:
    """Filter Streamlit promo messages and email prompts from console."""

    def __init__(self, target_stream):
        self._stream = target_stream

    def write(self, text):
        """Write non-promotional text through to the wrapped stream."""
        if any(msg in text for msg in _FILTERED_PROMO_PHRASES):
            return
        self._stream.write(text)

    def flush(self):
        """Flush the underlying console output stream."""
        self._stream.flush()


sys.stdout = CleanOutputFilter(sys.stdout)
sys.stderr = CleanOutputFilter(sys.stderr)


def print_banner(port):
    """Print the CommonSense local startup banner to stdout."""
    print("=" * 68)
    print("                CommonSense DBS Analytics Platform")
    print("               Longitudinal LFP & Adaptive DBS System")
    print("=" * 68)
    print("  [✓] Initializing analytics engine...")
    print("  [✓] Starting local secure web server...")
    print(f"  [✓] Application running on: http://localhost:{port}")
    print("  [✓] Opening web browser automatically, please wait...")
    print("-" * 68)
    print("  Note: Keep this window open while using CommonSense.")
    print("        To exit, close your web browser window.")
    print("=" * 68 + "\n")


def find_available_port(start_port=8501, max_attempts=100):
    """Return the first unbound localhost TCP port from start_port."""
    for candidate_port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", candidate_port)) != 0:
                return candidate_port
    return start_port


def open_browser(port):
    """Open the default browser to the local Streamlit server URL."""
    time.sleep(1.5)
    webbrowser.open(f"http://localhost:{port}")


def launch_app():
    """Resolve main.py, bind a free port, and launch Streamlit CLI."""
    base_path = getattr(
        sys, "_MEIPASS", os.path.abspath(os.path.dirname(__file__))
    )
    main_script = os.path.join(base_path, "main.py")
    if not os.path.exists(main_script):
        main_script = os.path.join(
            base_path, "deployment", "dbs-json", "main.py"
        )

    selected_port = find_available_port(8501)
    print_banner(selected_port)
    threading.Thread(
        target=open_browser, args=(selected_port,), daemon=True
    ).start()
    sys.argv = [
        "streamlit",
        "run",
        main_script,
        "--global.developmentMode=false",
        "--browser.gatherUsageStats=false",
        "--server.headless=false",
        "--server.address=127.0.0.1",
        f"--server.port={selected_port}",
        "--logger.level=error",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    launch_app()
