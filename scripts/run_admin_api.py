"""Launch the administrator REST API.

Usage:
    poetry run parking-admin-api        # serves on http://localhost:8001
"""
from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run("parking_chatbot.admin_service:app", host="0.0.0.0", port=8001, reload=False)


if __name__ == "__main__":
    main()
