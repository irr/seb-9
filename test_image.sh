#!/usr/bin/env bash
# Image decision integration tests. Server must already be running (./run.sh or make run).
#
#   ./test_image.sh
#   BASE_URL=http://192.168.1.191:9000 ./test_image.sh
#
# Two requests are sent:
#   1. assets/old-man.png as a base64 data URL inside state.image
#   2. https://x.com/irr/header_photo as a remote HTTPS image URL (resolved
#      server-side from the page's twitter:image meta tag)
#
# Both requests and responses are printed. The multi-MB base64 blob for the
# local asset is replaced by an omitted marker; the real request carries it.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://192.168.1.191:9000}"
IMAGE="$ROOT/assets/old-man.png"
REMOTE_IMAGE_URL="https://x.com/irr/header_photo"
TIMEOUT="${TIMEOUT:-120}"

if [[ ! -f "$IMAGE" ]]; then
  echo "missing test image: $IMAGE" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required for the image test client" >&2
  exit 1
fi

exec python3 - "$BASE_URL" "$IMAGE" "$REMOTE_IMAGE_URL" "$TIMEOUT" <<'PY'
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

base_url = sys.argv[1].rstrip("/")
image_path = Path(sys.argv[2])
remote_image_url = sys.argv[3]
timeout = float(sys.argv[4])
RULE = "─" * 70

raw_image = image_path.read_bytes()
data_url = "data:image/png;base64," + base64.b64encode(raw_image).decode("ascii")
omitted_data_url = f"<data:image/png;base64, {len(raw_image)} bytes omitted>"


def noul_answer(name, predicate, description):
    def check(answer):
        return predicate(answer.get("noul"))

    def detail(answer):
        return f"noul={answer.get('noul')} (expected {description})"

    return name, check, detail


def choice_answer(name, expected):
    def check(answer):
        return answer.get("choice") == expected

    def detail(answer):
        return f"choice={answer.get('choice')!r} (expected {expected!r})"

    return name, check, detail


old_man_questions = {
    "old_man": {
        "type": "noul",
        "instructions": "Does the image show an old man with a white beard?",
    },
    "child": {
        "type": "noul",
        "instructions": "Is this an image of a young child?",
    },
    "holding": {
        "type": "choice",
        "instructions": "What is the man holding in his hand?",
        "criteria": {
            "walking_stick": "a walking stick or cane",
            "umbrella": "an umbrella",
            "book": "a book",
        },
    },
    "hat": {
        "type": "choice",
        "instructions": "What is on the man's head?",
        "criteria": {"hat": "a hat", "crown": "a crown", "nothing": "nothing"},
    },
}

remote_questions = {
    "scene": {
        "type": "choice",
        "instructions": "What does the image show?",
        "criteria": {
            "pier_over_sea": "a wooden pier or dock over the sea",
            "mountain_forest": "a mountain forest",
            "city_street": "a city street",
        },
    },
    "seated": {
        "type": "noul",
        "instructions": "Is a person sitting at the end of the pier?",
    },
    "crowded": {
        "type": "noul",
        "instructions": "Is the pier crowded with many people?",
    },
    "style": {
        "type": "choice",
        "instructions": "What is the style of the image?",
        "criteria": {
            "pencil_sketch": "a black-and-white pencil or charcoal sketch",
            "oil_painting": "a colour oil painting",
            "photograph": "a colour photograph",
        },
    },
}

examples = [
    {
        "title": "local asset via base64 data URL",
        "image_info": (
            f"{image_path} ({len(raw_image)} bytes) sent as a base64 data URL (blob omitted)"
        ),
        "state": {
            "image": {"type": "image_url", "image_url": {"url": data_url}},
        },
        "display_state": {
            "image": {"type": "image_url", "image_url": {"url": omitted_data_url}},
        },
        "questions": old_man_questions,
        "checks": [
            noul_answer("old_man", lambda v: v is not None and v > 0.5, "> 0.5"),
            noul_answer("child", lambda v: v is not None and v < 0.5, "< 0.5"),
            choice_answer("holding", "walking_stick"),
            choice_answer("hat", "hat"),
        ],
    },
    {
        "title": "remote HTTPS URL (X header photo)",
        "image_info": (
            f"{remote_image_url} (fetched by the server; page twitter:image meta tag "
            "is followed to the actual image)"
        ),
        "state": {
            "image": {"type": "image_url", "image_url": {"url": remote_image_url}},
        },
        "display_state": {
            "image": {"type": "image_url", "image_url": {"url": remote_image_url}},
        },
        "questions": remote_questions,
        "checks": [
            choice_answer("scene", "pier_over_sea"),
            noul_answer("seated", lambda v: v is not None and v > 0.5, "> 0.5"),
            noul_answer("crowded", lambda v: v is not None and v < 0.5, "< 0.5"),
            choice_answer("style", "pencil_sketch"),
        ],
    },
]

print(f"seb-9b-v2 image test  {base_url}")
print(f"examples: {len(examples)} (data URL + remote URL)")

all_ok = True
for index, example in enumerate(examples, 1):
    body = {
        "model": "seb-9b-v2",
        "state": example["state"],
        "questions": example["questions"],
    }
    display_body = {
        "model": "seb-9b-v2",
        "state": example["display_state"],
        "questions": example["questions"],
    }

    print()
    print(f"▎ example {index} — {example['title']}")
    print(RULE)
    print(f"image: {example['image_info']}")
    print("· request")
    print(json.dumps(display_body, indent=2, ensure_ascii=False))
    print()

    request = urllib.request.Request(
        base_url + "/v1/decisions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"FAIL: HTTP {exc.code}: {detail}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(
            f"FAIL: request failed ({type(exc).__name__}: {exc}); "
            f"is the server running at {base_url}?",
            file=sys.stderr,
        )
        sys.exit(1)
    latency = time.perf_counter() - start

    print("· response")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"latency  total {latency:.3f}s  http {status}")
    print()

    answers = payload.get("answers", {})
    print("· checks")
    for name, check, detail in example["checks"]:
        answer = answers.get(name, {})
        passed = bool(check(answer))
        print(f"    {'PASS' if passed else 'FAIL'} {name}: {detail(answer)}")
        all_ok = all_ok and passed

print()
print("IMAGE DECISION TEST PASSED" if all_ok else "IMAGE DECISION TEST FAILED")
sys.exit(0 if all_ok else 1)
PY
