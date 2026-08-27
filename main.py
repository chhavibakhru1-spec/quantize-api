from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import hashlib
import json
import math

app = FastAPI()

# Successful freezes are stored here.
FREEZES = {}

REQUIRED_CANDIDATE_FIELDS = {
    "name",
    "files",
    "loadable",
    "calibrationDigest",
    "tokenizerDigest",
}


def utf8_key(value):
    return value.encode("utf-8")


def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":")
    )


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def unique_strings(value, allow_empty=False):
    if not isinstance(value, list) or len(value) == 0:
        return False

    for item in value:
        if not isinstance(item, str):
            return False
        if not allow_empty and item == "":
            return False

    return len(set(value)) == len(value)


def safe_nonnegative_integer(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= 9007199254740991
    )


def positive_safe_integer(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= 9007199254740991
    )


def finite_nonnegative(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def finite_unit(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def sorted_codes(codes):
    return sorted(
        set(codes),
        key=lambda x: x.encode("utf-8")
    )


def build_inventory(files):
    if not isinstance(files, dict) or len(files) == 0:
        return None

    inventory = []

    for name, content in files.items():
        if (
            not isinstance(name, str)
            or name == ""
            or not isinstance(content, str)
        ):
            return None

        raw = content.encode("utf-8")

        inventory.append({
            "name": name,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw)
        })

    inventory.sort(key=lambda x: utf8_key(x["name"]))

    total_bytes = sum(item["bytes"] for item in inventory)

    package_digest = sha256_bytes(
        compact_json(inventory).encode("utf-8")
    )

    return inventory, total_bytes, package_digest


def candidate_is_valid_shape(candidate):
    if not isinstance(candidate, dict):
        return False

    if not nonempty_string(candidate.get("name")):
        return False

    if not isinstance(candidate.get("files"), dict):
        return False

    if len(candidate["files"]) == 0:
        return False

    for filename, content in candidate["files"].items():
        if not isinstance(filename, str) or filename == "":
            return False

        if not isinstance(content, str):
            return False

    return True


def freeze_one_candidate(
    candidate,
    request_calibration,
    request_tokenizer,
    allowed_reasons
):
    if not candidate_is_valid_shape(candidate):
        return {
            "name": (
                candidate.get("name")
                if isinstance(candidate, dict)
                and isinstance(candidate.get("name"), str)
                else ""
            ),
            "status": "invalid",
            "inventory": [],
            "totalBytes": None,
            "packageDigest": None,
            "reasonCodes": ["INVALID_INPUT"],
            "_files": None,
        }

    name = candidate["name"]

    inventory_result = build_inventory(candidate["files"])

    if inventory_result is None:
        return {
            "name": name,
            "status": "invalid",
            "inventory": [],
            "totalBytes": None,
            "packageDigest": None,
            "reasonCodes": ["INVALID_INPUT"],
            "_files": None,
        }

    inventory, total_bytes, package_digest = inventory_result

    unsupported_reason = candidate.get("unsupportedReason")

    # A reason is meaningful only if it is explicitly allowed.
    if nonempty_string(unsupported_reason):

        if unsupported_reason in allowed_reasons:
            return {
                "name": name,
                "status": "unsupported",
                "inventory": inventory,
                "totalBytes": total_bytes,
                "packageDigest": package_digest,
                "reasonCodes": [],
                "_files": candidate["files"],
            }

        return {
            "name": name,
            "status": "invalid",
            "inventory": inventory,
            "totalBytes": total_bytes,
            "packageDigest": package_digest,
            "reasonCodes": [
                "UNALLOWED_UNSUPPORTED_REASON"
            ],
            "_files": candidate["files"],
        }

    reason_codes = []

    if candidate.get("loadable") is not True:
        reason_codes.append("NOT_LOADABLE")

    if candidate.get("calibrationDigest") != request_calibration:
        reason_codes.append("CALIBRATION_MISMATCH")

    if candidate.get("tokenizerDigest") != request_tokenizer:
        reason_codes.append("TOKENIZER_MISMATCH")

    reason_codes = sorted_codes(reason_codes)

    return {
        "name": name,
        "status": (
            "frozen"
            if len(reason_codes) == 0
            else "invalid"
        ),
        "inventory": inventory,
        "totalBytes": total_bytes,
        "packageDigest": package_digest,
        "reasonCodes": reason_codes,
        "_files": candidate["files"],
    }


def public_candidate(candidate):
    return {
        "name": candidate["name"],
        "status": candidate["status"],
        "inventory": candidate["inventory"],
        "totalBytes": candidate["totalBytes"],
        "packageDigest": candidate["packageDigest"],
        "reasonCodes": candidate["reasonCodes"],
    }


def calculate_accuracy(rows, candidate_name, required_slices):
    if not isinstance(rows, list) or len(rows) == 0:
        return None, {}, False

    correct = 0

    slice_total = {
        name: 0
        for name in required_slices
    }

    slice_correct = {
        name: 0
        for name in required_slices
    }

    for row in rows:

        if not isinstance(row, dict):
            return None, {}, False

        label = row.get("label")

        if (
            isinstance(label, bool)
            or not isinstance(label, int)
            or label not in (0, 1)
        ):
            return None, {}, False

        predictions = row.get("predictions")

        if not isinstance(predictions, dict):
            return None, {}, False

        if candidate_name not in predictions:
            return None, {}, False

        prediction = predictions[candidate_name]

        if (
            isinstance(prediction, bool)
            or not isinstance(prediction, int)
            or prediction not in (0, 1)
        ):
            return None, {}, False

        good = prediction == label

        if good:
            correct += 1

        slice_name = row.get("slice")

        if slice_name in slice_total:
            slice_total[slice_name] += 1

            if good:
                slice_correct[slice_name] += 1

    aggregate = round(correct / len(rows), 12)

    slices = {}

    for slice_name in required_slices:

        if slice_total[slice_name] == 0:
            slices[slice_name] = None
        else:
            slices[slice_name] = round(
                slice_correct[slice_name]
                / slice_total[slice_name],
                12
            )

    return aggregate, slices, True


def validate_policy(policy):
    if not isinstance(policy, dict):
        return False

    max_bytes = policy.get("maxBytes")
    aggregate_floor = policy.get("aggregateFloor")
    required_slices = policy.get("requiredSlices")
    max_latency = policy.get("maxLatencyMs")
    candidate_order = policy.get("candidateOrder")

    if not safe_nonnegative_integer(max_bytes):
        return False

    if not finite_unit(aggregate_floor):
        return False

    if not finite_nonnegative(max_latency):
        return False

    if (
        not isinstance(required_slices, dict)
        or len(required_slices) == 0
    ):
        return False

    for name, floor in required_slices.items():

        if not isinstance(name, str) or name == "":
            return False

        if not finite_unit(floor):
            return False

    if not unique_strings(candidate_order):
        return False

    return True


def validate_manifest(manifest, freeze_id, candidate):
    """
    The manifest is a lineage declaration supplied during select.

    It must bind:
      freezeId
      name
      packageDigest
      calibrationDigest
      tokenizerDigest
    """

    if not isinstance(manifest, dict):
        return False

    required = [
        "freezeId",
        "name",
        "packageDigest",
        "calibrationDigest",
        "tokenizerDigest",
    ]

    for field in required:
        if field not in manifest:
            return False

        if not nonempty_string(manifest[field]):
            return False

    if manifest["freezeId"] != freeze_id:
        return False

    if manifest["name"] != candidate["name"]:
        return False

    if manifest["packageDigest"] != candidate["packageDigest"]:
        return False

    return True


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/quantize")
async def quantize(request: Request):

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    phase = body.get("phase")

    if phase not in ("freeze", "select"):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    # =========================================================
    # FREEZE
    # =========================================================

    if phase == "freeze":

        freeze_id = body.get("freezeId")
        calibration_digest = body.get("calibrationDigest")
        tokenizer_digest = body.get("tokenizerDigest")
        allowed = body.get("allowedUnsupportedReasons")
        candidates = body.get("candidates")

        if (
            not nonempty_string(freeze_id)
            or len(freeze_id) > 128
            or not nonempty_string(calibration_digest)
            or not nonempty_string(tokenizer_digest)
            or not unique_strings(allowed)
            or not isinstance(candidates, list)
            or len(candidates) == 0
        ):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"}
            )

        names = []

        for candidate in candidates:

            if not isinstance(candidate, dict):
                return JSONResponse(
                    status_code=400,
                    content={"error": "INVALID_INPUT"}
                )

            name = candidate.get("name")

            if not nonempty_string(name):
                return JSONResponse(
                    status_code=400,
                    content={"error": "INVALID_INPUT"}
                )

            names.append(name)

        if len(set(names)) != len(names):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"}
            )

        # Fingerprint the exact freeze request.
        fingerprint = sha256_bytes(
            compact_json(body).encode("utf-8")
        )

        # Existing ID.
        if freeze_id in FREEZES:

            stored = FREEZES[freeze_id]

            if stored["fingerprint"] != fingerprint:
                return JSONResponse(
                    status_code=409,
                    content={
                        "error": "FREEZE_ID_CONFLICT"
                    }
                )

            return stored["response"]

        internal_candidates = []

        for candidate in candidates:

            result = freeze_one_candidate(
                candidate,
                calibration_digest,
                tokenizer_digest,
                set(allowed)
            )

            internal_candidates.append(result)

        internal_candidates.sort(
            key=lambda x: utf8_key(x["name"])
        )

        response = {
            "freezeId": freeze_id,
            "candidates": [
                public_candidate(x)
                for x in internal_candidates
            ]
        }

        FREEZES[freeze_id] = {
            "fingerprint": fingerprint,
            "response": response,
            "candidates": internal_candidates,
            "calibrationDigest": calibration_digest,
            "tokenizerDigest": tokenizer_digest,
        }

        return response

    # =========================================================
    # SELECT
    # =========================================================

    freeze_id = body.get("freezeId")
    candidates = body.get("candidates")
    policy = body.get("policy")
    latencies = body.get("latencies")
    rows = body.get("rows")

    # Required select shapes.
    if (
        not nonempty_string(freeze_id)
        or not isinstance(candidates, list)
        or len(candidates) == 0
        or not isinstance(rows, list)
        or not isinstance(policy, dict)
        or not isinstance(latencies, dict)
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    submitted_names = []

    for candidate in candidates:

        if not isinstance(candidate, dict):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"}
            )

        name = candidate.get("name")

        if not nonempty_string(name):
            return JSONResponse(
                status_code=400,
                content={"error": "INVALID_INPUT"}
            )

        submitted_names.append(name)

    if len(set(submitted_names)) != len(submitted_names):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    # ---------------------------------------------------------
    # Policy
    # ---------------------------------------------------------

    policy_valid = validate_policy(policy)

    candidate_order = (
        policy.get("candidateOrder")
        if isinstance(policy, dict)
        else []
    )

    # CandidateOrder must have exactly the same candidate set.
    if (
        policy_valid
        and set(candidate_order) != set(submitted_names)
    ):
        policy_valid = False

    # ---------------------------------------------------------
    # Freeze lookup
    # ---------------------------------------------------------

    freeze = FREEZES.get(freeze_id)

    frozen_map = {}

    if freeze is not None:
        frozen_map = {
            candidate["name"]: candidate
            for candidate in freeze["candidates"]
        }

    submitted_map = {
        candidate["name"]: candidate
        for candidate in candidates
    }

    # ---------------------------------------------------------
    # Results
    # ---------------------------------------------------------

    results = []

    required_slices = {}

    if isinstance(policy.get("requiredSlices"), dict):
        required_slices = policy["requiredSlices"]

    for name in submitted_names:

        candidate = submitted_map[name]

        reason_codes = []

        frozen = frozen_map.get(name)

        # -----------------------------------------------------
        # Frozen candidate
        # -----------------------------------------------------

        if (
            freeze is None
            or frozen is None
            or frozen["status"] != "frozen"
        ):
            reason_codes.append("NOT_FROZEN")

        # -----------------------------------------------------
        # Candidate inventory/digest integrity
        # -----------------------------------------------------

        total_bytes = None

        if frozen is not None:

            recomputed = build_inventory(
                frozen["_files"]
            )

            if recomputed is None:
                reason_codes.append("INVALID_LINEAGE")
            else:

                inventory, recomputed_total, recomputed_digest = recomputed

                total_bytes = recomputed_total

                # Never trust submitted totalBytes/packageDigest.
                if (
                    inventory != candidate.get("inventory")
                    or recomputed_total != candidate.get("totalBytes")
                    or recomputed_digest != candidate.get(
                        "packageDigest"
                    )
                ):
                    reason_codes.append("INVALID_LINEAGE")

                # Also verify frozen record itself.
                if (
                    inventory != frozen["inventory"]
                    or recomputed_total != frozen["totalBytes"]
                    or recomputed_digest != frozen[
                        "packageDigest"
                    ]
                ):
                    reason_codes.append("INVALID_LINEAGE")

        # -----------------------------------------------------
        # Manifest / lineage
        # -----------------------------------------------------

        manifest = candidate.get("manifest")

        if not validate_manifest(
            manifest,
            freeze_id,
            frozen if frozen is not None else {
                "name": name,
                "packageDigest": ""
            }
        ):
            reason_codes.append("INVALID_MANIFEST")
        else:
            if freeze is not None:
                if (
                    manifest.get("calibrationDigest")
                    != freeze["calibrationDigest"]
                    or manifest.get("tokenizerDigest")
                    != freeze["tokenizerDigest"]
                ):
                    reason_codes.append("INVALID_LINEAGE")

        # -----------------------------------------------------
        # Predictions
        # -----------------------------------------------------

        aggregate, slices, predictions_valid = calculate_accuracy(
            rows,
            name,
            required_slices
        )

        if not predictions_valid:
            aggregate = None
            slices = {}
            reason_codes.append("INVALID_PREDICTIONS")

        # -----------------------------------------------------
        # Policy
        # -----------------------------------------------------

        if not policy_valid:
            reason_codes.append("INVALID_POLICY")

        # -----------------------------------------------------
        # Size
        # -----------------------------------------------------

        if (
            total_bytes is not None
            and policy_valid
            and total_bytes > policy["maxBytes"]
        ):
            reason_codes.append("SIZE_LIMIT")

        # -----------------------------------------------------
        # Latency
        # -----------------------------------------------------

        latency_value = latencies.get(name)

        if finite_nonnegative(latency_value):
            latency_ms = latency_value
        else:
            latency_ms = None

        if (
            latency_ms is not None
            and policy_valid
            and latency_ms > policy["maxLatencyMs"]
        ):
            reason_codes.append("LATENCY_LIMIT")

        # -----------------------------------------------------
        # Aggregate floor
        # -----------------------------------------------------

        if (
            predictions_valid
            and policy_valid
            and aggregate < policy["aggregateFloor"]
        ):
            reason_codes.append("AGGREGATE_FLOOR")

        # -----------------------------------------------------
        # Required slices
        # -----------------------------------------------------

        if predictions_valid and policy_valid:

            for slice_name, floor in required_slices.items():

                if slices.get(slice_name) is None:
                    reason_codes.append(
                        f"MISSING_SLICE:{slice_name}"
                    )

                elif slices[slice_name] < floor:
                    reason_codes.append(
                        f"SLICE_FLOOR:{slice_name}"
                    )

        reason_codes = sorted_codes(reason_codes)

        admitted = len(reason_codes) == 0

        results.append({
            "name": name,
            "aggregate": aggregate,
            "slices": slices,
            "totalBytes": total_bytes,
            "latencyMs": latency_ms,
            "admitted": admitted,
            "reasonCodes": reason_codes
        })

    # ---------------------------------------------------------
    # Result ordering
    # ---------------------------------------------------------

    order_index = {
        name: index
        for index, name in enumerate(candidate_order)
    }

    results.sort(
        key=lambda x: (
            order_index.get(
                x["name"],
                len(order_index)
            ),
            utf8_key(x["name"])
        )
    )

    # ---------------------------------------------------------
    # Winner
    # ---------------------------------------------------------

    admitted = [
        result
        for result in results
        if result["admitted"]
    ]

    winner = None

    if admitted:

        winner = min(
            admitted,
            key=lambda x: (
                x["totalBytes"],
                x["latencyMs"],
                order_index.get(
                    x["name"],
                    len(order_index)
                )
            )
        )

    package_manifest = None

    if winner is not None:
        package_manifest = submitted_map[
            winner["name"]
        ].get("manifest")

    return {
        "freezeId": freeze_id,
        "selected": (
            winner["name"]
            if winner is not None
            else None
        ),
        "results": results,
        "packageManifest": package_manifest
    }
