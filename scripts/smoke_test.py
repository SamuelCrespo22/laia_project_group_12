"""Smoke test of a deployed inference API (Issue #10).

    python3 scripts/smoke_test.py http://10.17.0.176:8080
    python3 scripts/smoke_test.py http://localhost:8080 --model-version 7

Checks /health, sends a small batch in the leaderboard format to /classify and
validates the response contract, and checks that malformed requests get a 400.
Only the standard library is used, so it runs on VM 2 and on any machine on the
DEI VPN without installing the project. Requests carry no ``mode``, so the API
stores them as ``unknown`` and they stay out of live monitoring.

Exit code 0 means every check passed.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

CLASSES = {"on_time", "moderate_delay", "severe_delay"}

# Example published by the evaluation leaderboard, exactly as sent.
LEADERBOARD_INSTANCE = {
    "FL_DATE": "2024-01-08",
    "YEAR": 2024,
    "QUARTER": 1,
    "MONTH": 1,
    "DAY_OF_MONTH": 8,
    "DAY_OF_WEEK": 1,
    "OP_UNIQUE_CARRIER": "9E",
    "OP_CARRIER_AIRLINE_ID": 20363,
    "OP_CARRIER": "9E",
    "TAIL_NUM": "N485PX",
    "OP_CARRIER_FL_NUM": 4801,
    "ORIGIN_AIRPORT_ID": 12953,
    "ORIGIN_AIRPORT_SEQ_ID": 1295304,
    "ORIGIN_CITY_MARKET_ID": 31703,
    "ORIGIN": "LGA",
    "ORIGIN_CITY_NAME": "New York, NY",
    "ORIGIN_STATE_ABR": "NY",
    "ORIGIN_STATE_FIPS": 36,
    "ORIGIN_STATE_NM": "New York",
    "ORIGIN_WAC": 22,
    "DEST_AIRPORT_ID": 13871,
    "DEST_AIRPORT_SEQ_ID": 1387102,
    "DEST_CITY_MARKET_ID": 33316,
    "DEST": "OMA",
    "DEST_CITY_NAME": "Omaha, NE",
    "DEST_STATE_ABR": "NE",
    "DEST_STATE_FIPS": 31,
    "DEST_STATE_NM": "Nebraska",
    "DEST_WAC": 65,
    "CRS_DEP_TIME": 856,
    "DEP_TIME_BLK": "0800-0859",
    "CRS_ARR_TIME": 1135,
    "ARR_TIME_BLK": "1100-1159",
    "CRS_ELAPSED_TIME": 219.0,
    "DISTANCE": 1148.0,
    "DISTANCE_GROUP": 5,
}

# The published example, a flight with an airline and airports never seen in
# training, an invalid required field (must get the fallback class, not an
# error), and the example again: identical flights must get identical classes.
BATCH = [
    LEADERBOARD_INSTANCE,
    {**LEADERBOARD_INSTANCE, "OP_UNIQUE_CARRIER": "ZZ", "ORIGIN": "QQQ", "DEST": "XQX"},
    {**LEADERBOARD_INSTANCE, "CRS_DEP_TIME": "not-a-time"},
    LEADERBOARD_INSTANCE,
]


def send(method, url, body=None, timeout=30):
    """Return (status, parsed JSON or None). Raises OSError if unreachable."""
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, None


def base_url(url):
    """Accept the base URL or the registered /classify URL."""
    url = url.rstrip("/")
    return url[: -len("/classify")] if url.endswith("/classify") else url


def run_checks(url, send=send, expected_version=None):
    """Run every check; return a list of failures (empty when all pass)."""
    url = base_url(url)
    failures = []

    status, body = send("GET", f"{url}/health")
    if status != 200 or not isinstance(body, dict) or body.get("status") != "ok":
        failures.append(f"/health: expected 200 with status ok, got {status} {body}")
    else:
        version = str(body.get("model", {}).get("version"))
        print(f"Model: {body.get('model', {}).get('name')} version {version}")
        if expected_version is not None and version != str(expected_version):
            failures.append(
                f"/health: expected model version {expected_version}, got {version}"
            )

    status, body = send("POST", f"{url}/classify", {"instances": BATCH})
    classes = body.get("classifications") if isinstance(body, dict) else None
    if status != 200 or not isinstance(classes, list):
        failures.append(f"/classify: expected 200 with classifications, got {status}")
    elif len(classes) != len(BATCH):
        failures.append(
            f"/classify: {len(BATCH)} instances sent, {len(classes)} classes returned"
        )
    elif not set(classes) <= CLASSES:
        failures.append(f"/classify: invalid classes {sorted(set(classes) - CLASSES)}")
    elif classes[0] != classes[-1]:
        failures.append("/classify: identical flights got different classes")
    else:
        print(f"Classifications: {classes}")

    for name, payload in [
        ("empty instances", {"instances": []}),
        ("malformed JSON", b"{not json"),
    ]:
        status, _ = send("POST", f"{url}/classify", payload)
        if status != 400:
            failures.append(f"/classify with {name}: expected 400, got {status}")

    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Smoke test of a deployed inference API."
    )
    parser.add_argument(
        "url",
        nargs="?",
        default="http://localhost:8080",
        help="Base URL or the registered /classify URL (default: %(default)s)",
    )
    parser.add_argument("--model-version", help="Fail unless /health reports it")
    args = parser.parse_args(argv)

    try:
        failures = run_checks(args.url, expected_version=args.model_version)
    except OSError as error:
        failures = [f"{base_url(args.url)} is unreachable: {error}"]

    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print("Smoke test failed" if failures else "Smoke test passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
