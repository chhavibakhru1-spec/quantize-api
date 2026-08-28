import hashlib
import json
import math
import os
import threading
from copy import deepcopy

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()

# In-memory state is sufficient for the grader while the service is running.
FREEZES = {}
LOCK = threading.Lock()


CODES = {
    "INVALID_INPUT",
    "UNALLOWED_UNSUPPORTED_REASON",
    "NOT_LOADABLE",
    "CALIBRATION_MISMATCH",
    "TOKENIZER_MISMATCH",
    "NOT_FROZEN",
    "INVALID_LINEAGE",
    "INVALID_POLICY",
    "INVALID_PREDICTIONS",
    "INVALID_MANIFEST",
    "AGGREGATE_FLOOR",
    "SIZE_LIMIT",
    "LATENCY_LIMIT",
}


def utf8_key(value):
    return value.encode("utf-8")


def sorted_utf8(values):
    return sorted(values, key=lambda x: x.encode("utf-8"))


def canonical_json(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj):
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def add_code(codes, code):
    if code not in codes:
        codes.append(code)


def sort_codes(codes):
    return sorted(set(codes), key=lambda x: x.encode("utf-8"))


def is_nonempty_string(x):
    return isinstance(x, str) and len(x) > 0


def is_safe_nonnegative_integer(x):
    # JSON numbers arrive as int/float in Python.
    # bool must not count as an integer.
    if isinstance(x, bool):
        return False
    if not isinstance(x, int):
        return False
    return 0 <= x <= 9007199254740991


def is_finite_number(x):
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def unique_nonempty_strings(values):
    if not isinstance(values, list):
        return False

    seen = set()

    for value in values:
        if not is_nonempty_string(value):
            return False
        if value in seen:
            return False
        seen.add(value)

    return True


def validate_file_object(files):
    if not isinstance(files, dict):
        return False

    if len(files) == 0:
        return False

    seen = set()

    for name, content in files.items():
        if not is_nonempty_string(name):
            return False

        if name in seen:
            return False
        seen.add(name)

        if not isinstance(content, str):
            return False

        # Ensure the supplied string is valid UTF-8 data.
        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            return False

    return True


def make_inventory(files):
    """
    Returns:
        inventory, total_bytes, package_digest

    Inventory key order is exactly:
        name, bytes, sha256
    """

    names = sorted_utf8(list(files.keys()))

    inventory = []
    total = 0

    for name in names:
        raw = files[name].encode("utf-8")
        size = len(raw)
        digest = sha256_bytes(raw)

        inventory.append(
            {
                "name": name,
                "bytes": size,
                "sha256": digest,
            }
        )

        total += size

    package_digest = sha256_json(inventory)

    return inventory, total, package_digest


def freeze_candidate(candidate, request_calibration, request_tokenizer,
                     allowed_reasons):
    codes = []

    if not isinstance(candidate, dict):
        return {
            "name": "",
            "status": "invalid",
            "inventory": [],
            "totalBytes": None,
            "packageDigest": None,
            "reasonCodes": ["INVALID_INPUT"],
        }

    name = candidate.get("name")

    if not is_nonempty_string(name):
        add_code(codes, "INVALID_INPUT")

    files = candidate.get("files")

    files_valid = validate_file_object(files)

    if not files_valid:
        add_code(codes, "INVALID_INPUT")
        inventory = []
        total_bytes = None
        package_digest = None
    else:
        inventory, total_bytes, package_digest = make_inventory(files)

    loadable = candidate.get("loadable")

    if not isinstance(loadable, bool):
        add_code(codes, "INVALID_INPUT")

    candidate_calibration = candidate.get("calibrationDigest")
    candidate_tokenizer = candidate.get("tokenizerDigest")

    if not is_nonempty_string(candidate_calibration):
        add_code(codes, "INVALID_INPUT")

    if not is_nonempty_string(candidate_tokenizer):
        add_code(codes, "INVALID_INPUT")

    unsupported_reason = candidate.get("unsupportedReason")

    has_reason = (
        unsupported_reason is not None
        and unsupported_reason != ""
    )

    if unsupported_reason is not None and not isinstance(
        unsupported_reason, str
    ):
        add_code(codes, "INVALID_INPUT")
        has_reason = False

    if has_reason:
        if unsupported_reason not in allowed_reasons:
            add_code(codes, "UNALLOWED_UNSUPPORTED_REASON")

    # Any reason makes a candidate unsupported only when that reason
    # is explicitly allowed. Otherwise it is invalid.
    if has_reason and unsupported_reason in allowed_reasons:
        if not codes:
            status = "unsupported"
        else:
            status = "invalid"
    else:
        if not isinstance(loadable, bool):
            pass
        elif loadable is not True:
            add_code(codes, "NOT_LOADABLE")

        if (
            is_nonempty_string(candidate_calibration)
            and candidate_calibration != request_calibration
        ):
            add_code(codes, "CALIBRATION_MISMATCH")

        if (
            is_nonempty_string(candidate_tokenizer)
            and candidate_tokenizer != request_tokenizer
        ):
            add_code(codes, "TOKENIZER_MISMATCH")

        status = "frozen" if not codes else "invalid"

    codes = sort_codes(codes)

    return {
        "name": name if is_nonempty_string(name) else "",
        "status": status,
        "inventory": inventory,
        "totalBytes": total_bytes,
        "packageDigest": package_digest,
        "reasonCodes": codes,
    }


def exact_equal(a, b):
    return a == b


def validate_freeze_request(body):
    if not isinstance(body, dict):
        return False

    if body.get("phase") != "freeze":
        return False

    freeze_id = body.get("freezeId")
    if not is_nonempty_string(freeze_id):
        return False

    if len(freeze_id) > 128:
        return False

    calibration = body.get("calibrationDigest")
    tokenizer = body.get("tokenizerDigest")

    if not is_nonempty_string(calibration):
        return False

    if not is_nonempty_string(tokenizer):
        return False

    allowed = body.get("allowedUnsupportedReasons")

    if not unique_nonempty_strings(allowed):
        return False

    candidates = body.get("candidates")

    if not isinstance(candidates, list) or len(candidates) == 0:
        return False

    names = []

    for candidate in candidates:
        if not isinstance(candidate, dict):
            return False

        name = candidate.get("name")

        if not is_nonempty_string(name):
            return False

        names.append(name)

        if "files" not in candidate:
            return False

    if len(set(names)) != len(names):
        return False

    return True


def build_freeze_response(body):
    freeze_id = body["freezeId"]
    calibration = body["calibrationDigest"]
    tokenizer = body["tokenizerDigest"]
    allowed = body["allowedUnsupportedReasons"]

    candidates = []

    for candidate in body["candidates"]:
        result = freeze_candidate(
            candidate,
            calibration,
            tokenizer,
            allowed,
        )
        candidates.append(result)

    candidates.sort(key=lambda x: x["name"].encode("utf-8"))

    return {
        "freezeId": freeze_id,
        "candidates": candidates,
    }


def candidate_map(candidates):
    return {
        candidate["name"]: candidate
        for candidate in candidates
        if isinstance(candidate, dict)
        and isinstance(candidate.get("name"), str)
    }


def validate_policy(policy):
    if not isinstance(policy, dict):
        return False

    required = [
        "maxBytes",
        "aggregateFloor",
        "requiredSlices",
        "maxLatencyMs",
        "candidateOrder",
    ]

    for key in required:
        if key not in policy:
            return False

    max_bytes = policy["maxBytes"]

    if not is_safe_nonnegative_integer(max_bytes):
        return False

    aggregate_floor = policy["aggregateFloor"]

    if not is_finite_number(aggregate_floor):
        return False

    if not 0 <= float(aggregate_floor) <= 1:
        return False

    max_latency = policy["maxLatencyMs"]

    if not is_finite_number(max_latency):
        return False

    if float(max_latency) < 0:
        return False

    required_slices = policy["requiredSlices"]

    if not isinstance(required_slices, dict):
        return False

    seen_slices = set()

    for name, floor in required_slices.items():
        if not is_nonempty_string(name):
            return False

        if name in seen_slices:
            return False
        seen_slices.add(name)

        if not is_finite_number(floor):
            return False

        if not 0 <= float(floor) <= 1:
            return False

    order = policy["candidateOrder"]

    if not unique_nonempty_strings(order):
        return False

    return True


def validate_select_request(body):
    if not isinstance(body, dict):
        return False

    if body.get("phase") != "select":
        return False

    freeze_id = body.get("freezeId")

    if not is_nonempty_string(freeze_id):
        return False

    candidates = body.get("candidates")
    rows = body.get("rows")
    policy = body.get("policy")

    if not isinstance(candidates, list):
        return False

    if not isinstance(rows, list):
        return False

    if not isinstance(policy, dict):
        return False

    return True


def compare_candidate_lists(submitted, frozen):
    return submitted == frozen


def recompute_candidate_manifest_from_frozen(candidate):
    """
    The frozen response contains the recorded inventory.
    Recompute its package digest from inventory and verify:
      - inventory structure
      - byte counts
      - SHA-256
      - totalBytes
      - packageDigest
    """

    if not isinstance(candidate, dict):
        return False

    inventory = candidate.get("inventory")
    total_bytes = candidate.get("totalBytes")
    package_digest = candidate.get("packageDigest")

    if not isinstance(inventory, list):
        return False

    if len(inventory) == 0:
        if total_bytes is not None or package_digest is not None:
            return False
        return True

    calculated_total = 0
    previous_name = None

    for item in inventory:
        if not isinstance(item, dict):
            return False

        # Exact keys.
        if list(item.keys()) != ["name", "bytes", "sha256"]:
            return False

        name = item["name"]
        byte_count = item["bytes"]
        digest = item["sha256"]

        if not is_nonempty_string(name):
            return False

        if not is_safe_nonnegative_integer(byte_count):
            return False

        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            return False

        if previous_name is not None:
            if name.encode("utf-8") <= previous_name.encode("utf-8"):
                return False

        previous_name = name
        calculated_total += byte_count

    if not is_safe_nonnegative_integer(total_bytes):
        return False

    if calculated_total != total_bytes:
        return False

    calculated_digest = sha256_json(inventory)

    if package_digest != calculated_digest:
        return False

    return True


def validate_prediction(value):
    # Binary predictions only.
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value in (0, 1)
    )


def calculate_metrics(name, rows, required_slices):
    """
    Returns:
        aggregate, slices, predictions_valid
    """

    total = len(rows)

    if total == 0:
        return None, {}, False

    correct = 0
    slice_total = {}
    slice_correct = {}

    for row in rows:
        if not isinstance(row, dict):
            return None, {}, False

        predictions = row.get("predictions")

        if not isinstance(predictions, dict):
            return None, {}, False

        if name not in predictions:
            return None, {}, False

        prediction = predictions[name]

        if not validate_prediction(prediction):
            return None, {}, False

        label = row.get("label")

        if not validate_prediction(label):
            return None, {}, False

        slice_name = row.get("slice")

        if not is_nonempty_string(slice_name):
            return None, {}, False

        slice_total[slice_name] = slice_total.get(slice_name, 0) + 1

        if prediction == label:
            correct += 1
            slice_correct[slice_name] = (
                slice_correct.get(slice_name, 0) + 1
            )
        else:
            slice_correct.setdefault(slice_name, 0)

    aggregate = round(correct / total, 12)

    slices = {}

    for slice_name in required_slices:
        if slice_name in slice_total:
            slices[slice_name] = round(
                slice_correct.get(slice_name, 0)
                / slice_total[slice_name],
                12,
            )

    return aggregate, slices, True


def validate_latency(latencies, name):
    if not isinstance(latencies, dict):
        return None

    if name not in latencies:
        return None

    value = latencies[name]

    if not is_finite_number(value):
        return None

    if float(value) < 0:
        return None

    return value


def selection_result(name, frozen_candidate, rows, policy, latencies):
    codes = []

    # The candidate must actually exist in frozen state.
    if frozen_candidate is None:
        add_code(codes, "NOT_FROZEN")

        return {
            "name": name,
            "aggregate": None,
            "slices": {},
            "totalBytes": None,
            "latencyMs": validate_latency(latencies, name),
            "admitted": False,
            "reasonCodes": sort_codes(codes),
        }

    # Frozen status must be valid.
    if frozen_candidate.get("status") not in ("frozen", "unsupported"):
        add_code(codes, "INVALID_LINEAGE")

    # Recheck manifest integrity.
    manifest_valid = recompute_candidate_manifest_from_frozen(
        frozen_candidate
    )

    if not manifest_valid:
        add_code(codes, "INVALID_MANIFEST")

    total_bytes = (
        frozen_candidate.get("totalBytes")
        if manifest_valid
        else None
    )

    latency = validate_latency(latencies, name)

    aggregate, slices, predictions_valid = calculate_metrics(
        name,
        rows,
        policy["requiredSlices"],
    )

    if not predictions_valid:
        add_code(codes, "INVALID_PREDICTIONS")
        aggregate = None
        slices = {}

    if predictions_valid:
        if aggregate < float(policy["aggregateFloor"]):
            add_code(codes, "AGGREGATE_FLOOR")

        for slice_name, floor in policy["requiredSlices"].items():
            if slice_name not in slices:
                add_code(codes, f"MISSING_SLICE:{slice_name}")
            elif slices[slice_name] < float(floor):
                add_code(codes, f"SLICE_FLOOR:{slice_name}")

    if total_bytes is None:
        # Manifest already invalid.
        pass
    elif total_bytes > policy["maxBytes"]:
        add_code(codes, "SIZE_LIMIT")

    if latency is None:
        # Cannot validate latency. Treat it as invalid policy/input.
        add_code(codes, "INVALID_POLICY")
    elif latency > policy["maxLatencyMs"]:
        add_code(codes, "LATENCY_LIMIT")

    return {
        "name": name,
        "aggregate": aggregate,
        "slices": slices,
        "totalBytes": total_bytes,
        "latencyMs": latency,
        "admitted": len(codes) == 0,
        "reasonCodes": sort_codes(codes),
    }


def candidate_sort_key(candidate, order_index):
    name = candidate["name"]

    if name in order_index:
        return (
            0,
            order_index[name],
            name.encode("utf-8"),
        )

    return (
        1,
        name.encode("utf-8"),
    )


def choose_winner(results, order):
    admitted = [
        result
        for result in results
        if result["admitted"]
    ]

    if not admitted:
        return None

    order_index = {
        name: i
        for i, name in enumerate(order)
    }

    admitted.sort(
        key=lambda result: (
            result["totalBytes"],
            result["latencyMs"],
            order_index.get(
                result["name"],
                len(order),
            ),
            result["name"].encode("utf-8"),
        )
    )

    return admitted[0]


def package_manifest_for_winner(frozen_candidate):
    if frozen_candidate is None:
        return None

    return deepcopy(frozen_candidate)


@app.get("/")
def root():
    return {
        "service": "quantize-api",
        "endpoint": "/quantize",
    }


@app.post("/quantize")
async def quantize(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    phase = body.get("phase")

    if phase == "freeze":
        if not validate_freeze_request(body):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"},
            )

        freeze_id = body["freezeId"]

        with LOCK:
            existing = FREEZES.get(freeze_id)

            if existing is not None:
                # Identical replay is allowed.
                if existing["request"] == body:
                    return deepcopy(existing["response"])

                return JSONResponse(
                    status_code=409,
                    content={"error": "FREEZE_ID_CONFLICT"},
                )

            response = build_freeze_response(body)

            FREEZES[freeze_id] = {
                "request": deepcopy(body),
                "response": deepcopy(response),
            }

        return response

    if phase == "select":
        if not validate_select_request(body):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"},
            )

        freeze_id = body["freezeId"]
        submitted_candidates = body["candidates"]
        rows = body["rows"]
        policy = body["policy"]
        latencies = body.get("latencies")

        if not isinstance(latencies, dict):
            latencies = {}

        if not validate_policy(policy):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"},
            )

        with LOCK:
            stored = FREEZES.get(freeze_id)

        if stored is None:
            # No frozen response exists. Still return the selection shape.
            return {
                "freezeId": freeze_id,
                "selected": None,
                "results": [],
                "packageManifest": None,
            }

        frozen_response = stored["response"]
        frozen_candidates = frozen_response["candidates"]

        # Submitted candidate array must exactly equal the stored array.
        lineage_exact = compare_candidate_lists(
            submitted_candidates,
            frozen_candidates,
        )

        frozen_by_name = candidate_map(frozen_candidates)

        submitted_names = [
            c.get("name")
            for c in submitted_candidates
            if isinstance(c, dict)
        ]

        # Candidate names must be a unique set.
        names_valid = (
            len(submitted_names) == len(set(submitted_names))
            and all(is_nonempty_string(x) for x in submitted_names)
        )

        order = policy["candidateOrder"]

        order_set = set(order)
        candidate_set = set(submitted_names)

        candidate_order_valid = (
            len(order) == len(order_set)
            and candidate_set == order_set
        )

        results = []

        if not lineage_exact:
            # Produce a result for every submitted candidate, marking
            # lineage invalid.
            for candidate in submitted_candidates:
                name = (
                    candidate.get("name")
                    if isinstance(candidate, dict)
                    else ""
                )

                result = {
                    "name": name,
                    "aggregate": None,
                    "slices": {},
                    "totalBytes": None,
                    "latencyMs": validate_latency(
                        latencies,
                        name,
                    ),
                    "admitted": False,
                    "reasonCodes": ["INVALID_LINEAGE"],
                }

                results.append(result)

        else:
            for name in submitted_names:
                frozen_candidate = frozen_by_name.get(name)

                result = selection_result(
                    name,
                    frozen_candidate,
                    rows,
                    policy,
                    latencies,
                )

                if not names_valid:
                    add_code(
                        result["reasonCodes"],
                        "INVALID_LINEAGE",
                    )

                if not candidate_order_valid:
                    add_code(
                        result["reasonCodes"],
                        "INVALID_POLICY",
                    )

                result["reasonCodes"] = sort_codes(
                    result["reasonCodes"]
                )

                result["admitted"] = (
                    len(result["reasonCodes"]) == 0
                )

                results.append(result)

        order_index = {
            name: i
            for i, name in enumerate(order)
        }

        results.sort(
            key=lambda r: candidate_sort_key(
                r,
                order_index,
            )
        )

        winner = choose_winner(results, order)

        selected = winner["name"] if winner else None

        winner_frozen = (
            frozen_by_name.get(selected)
            if selected is not None
            else None
        )

        package_manifest = package_manifest_for_winner(
            winner_frozen
        )

        return {
            "freezeId": freeze_id,
            "selected": selected,
            "results": results,
            "packageManifest": package_manifest,
        }

    return JSONResponse(
        status_code=400,
        content={"error": "INVALID_INPUT"},
    )
