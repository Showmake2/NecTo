"""Check the local website without submitting an inference job."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    try:
        response = urlopen(args.url.rstrip("/") + "/healthz", timeout=15)
    except HTTPError as error:
        response = error
    data = json.loads(response.read())
    print(json.dumps(data, indent=2))
    raise SystemExit(0 if response.status == 200 and data.get("ready") else 1)


if __name__ == "__main__":
    main()
