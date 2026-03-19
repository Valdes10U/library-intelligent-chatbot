#!/usr/bin/env python3
"""Basic smoke test for the running FastAPI chatbot endpoint.

Run this script after starting the backend server:
    uvicorn src.backend.app:app --reload
"""

import json
import sys
import urllib.parse
import urllib.request


BASE_URL = "http://127.0.0.1:8000/"
TEST_MESSAGE = "hola"


def main() -> int:
    query = urllib.parse.urlencode({"message": TEST_MESSAGE})
    url = f"{BASE_URL}?{query}"

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            status = response.status
            body = response.read().decode("utf-8")
    except Exception as exc:
        print(f"FAIL: API request error: {exc}")
        return 1

    if status != 200:
        print(f"FAIL: Expected HTTP 200, got {status}")
        return 1

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        print("FAIL: Response is not valid JSON")
        return 1

    if "message" not in payload:
        print("FAIL: JSON response does not contain 'message' key")
        return 1

    print("PASS: Smoke test succeeded")
    print(f"Response message: {payload['message']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
