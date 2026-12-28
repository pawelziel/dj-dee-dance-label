"""One-time helper script to obtain a YouTube Data API v3 OAuth refresh token.

Usage:
    1. Create an OAuth 2.0 Client ID (type: Desktop app) in Google Cloud Console
       with YouTube Data API v3 enabled.
    2. Download the JSON file as client_secret.json (or pass its path as argv[1]).
    3. Run: python scripts/get_youtube_token.py client_secret.json
    4. Sign in with the Google account that owns https://www.youtube.com/@DjDeeDance
    5. Copy YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, YOUTUBE_REFRESH_TOKEN
       into GitHub Actions Repository Secrets.
"""

from __future__ import annotations

import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> None:
    secret_path = Path(sys.argv[1] if len(sys.argv) > 1 else "client_secret.json")
    if not secret_path.exists():
        print(f"ERROR: File not found: {secret_path}")
        print("Download your OAuth Desktop client JSON from Google Cloud Console first.")
        sys.exit(1)

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), scopes=SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    print("\n=== ADD THESE TO GITHUB ACTIONS SECRETS ===")
    print(f"YOUTUBE_CLIENT_ID={creds.client_id}")
    print(f"YOUTUBE_CLIENT_SECRET={creds.client_secret}")
    print(f"YOUTUBE_REFRESH_TOKEN={creds.refresh_token}")
    print("===========================================")
    print("IMPORTANT: Do NOT commit client_secret.json or your refresh token to git!")


if __name__ == "__main__":
    main()
