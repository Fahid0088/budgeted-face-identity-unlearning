"""Start the offline demo dashboard.

    python Project_Core/scripts/demo_dashboard.py [--port 8765] [--no-browser] [--no-faces]

Reads only saved artifacts (the sealed Phase 6 release and the exported Phase 7 results). It never trains,
fine-tunes or writes into Runs/, Results/ or Data/. Face thumbnails are off in the page by default. They are
served only to this machine (127.0.0.1) when the viewer turns them on; --no-faces disables them completely.
"""

import argparse
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.server import serve  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-faces", action="store_true", help="never serve face thumbnails")
    args = parser.parse_args()
    httpd = serve(args.port, allow_faces=not args.no_faces)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Repair-budget demo running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
