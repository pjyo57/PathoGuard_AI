import json
import time

from pathlib import Path
from functools import lru_cache

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel, Field, ConfigDict

from typing import Literal

from src.image_input import (
    decode_patch,
    load_test_patch,
    MAX_UPLOAD_BYTES
)

from src.pcam_pipeline import PCamPipeline
from src.pcam_report import PCamReportGenerator
from src.rag.evidence_assistant import EvidenceAssistant
from src.audit import log_event, read_events


ROOT = Path(__file__).resolve().parents[1]

STARTED = time.monotonic()

app = FastAPI(
    title="PathoGuard AI",
    version="1.0.0",
    description=(
        "Research prototype for patch-level "
        "histopathology review prioritization "
        "and evidence grounding. "
        "Not a clinical diagnostic system."
    )
)


@lru_cache(maxsize=1)
def get_pipeline():
    return PCamPipeline()


@lru_cache(maxsize=1)
def get_report_generator():
    return PCamReportGenerator()


@lru_cache(maxsize=1)
def get_evidence_assistant():
    return EvidenceAssistant()


class EvidenceRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    mode: Literal[
        "internal",
        "scientific"
    ] = "internal"

    top_k: int = Field(
        default=3,
        ge=1,
        le=8,
        strict=True
    )


def read_policy():

    return json.loads(
        (
            ROOT / "artifacts" /
            "triage" / "triage_policy.json"
        ).read_text()
    )


def system_error(component, exc):

    log_event(
        "PCAM_SYSTEM_ERROR",
        {
            "component": component,
            "error_type": type(exc).__name__
        }
    )


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "pathoguard-ai",
        "uptime_seconds": round(
            time.monotonic() - STARTED, 2
        )
    }


@app.get("/ready")
def ready():

    try:

        get_pipeline()
        get_report_generator()

        return {
            "status": "ready",
            "assessment_ready": True,
            "evidence_initialized": (
                get_evidence_assistant
                .cache_info().currsize > 0
            )
        }

    except Exception as exc:

        system_error("readiness", exc)

        raise HTTPException(
            status_code=503,
            detail="Assessment pipeline unavailable"
        )


@app.get("/metadata")
def metadata():

    try:

        policy = read_policy()
        pipeline = get_pipeline()

        return {
            "service_version": "1.0.0",
            "model_version": "pcam-resnet50-v1",
            "model_sha256": pipeline.model.fingerprint,
            "dataset": "PatchCamelyon",
            "input_shape": [96, 96, 3],
            "input_dtype": "uint8",
            "preprocessing_version":
                "pcam-rgb-resize-v1",
            "policy_version":
                policy["policy_version"],
            "temperature":
                policy["temperature"],
            "low_threshold":
                policy["selected_policy"]["low_threshold"],
            "high_threshold":
                policy["selected_policy"]["high_threshold"],
            "human_review_required": True,
            "clinical_validation": False
        }

    except Exception as exc:

        system_error("metadata", exc)

        raise HTTPException(
            status_code=503,
            detail="Metadata unavailable"
        )


def run_assessment(image):

    try:

        assessment = get_pipeline().assess(image)

        report = get_report_generator().generate(
            assessment
        )

        return {
            "assessment": assessment,
            "report": report
        }

    except Exception as exc:

        system_error("assessment", exc)

        raise HTTPException(
            status_code=503,
            detail="Assessment unavailable"
        )


@app.post("/assess")
def assess(file: UploadFile = File(...)):

    try:

        content = file.file.read(
            MAX_UPLOAD_BYTES + 1
        )

        if len(content) > MAX_UPLOAD_BYTES:

            raise HTTPException(
                status_code=413,
                detail="Image exceeds 2 MiB limit"
            )

        image = decode_patch(content)

    except HTTPException:

        log_event(
            "PCAM_UPLOAD_REJECTED",
            {"reason": "FILE_TOO_LARGE"}
        )

        raise

    except Exception:

        log_event(
            "PCAM_UPLOAD_REJECTED",
            {"reason": "INVALID_IMAGE_CONTRACT"}
        )

        raise HTTPException(
            status_code=422,
            detail=(
                "Expected a valid 96x96 RGB "
                "PNG or JPEG image"
            )
        )

    finally:

        file.file.close()

    return run_assessment(image)


@app.post("/assess/sample/{index}")
def assess_sample(index: int):

    try:

        image, label = load_test_patch(index)

    except ValueError:

        raise HTTPException(
            status_code=422,
            detail="Invalid dataset index"
        )

    except Exception as exc:

        system_error("dataset", exc)

        raise HTTPException(
            status_code=503,
            detail="Research dataset unavailable"
        )

    result = run_assessment(image)

    result["dataset_index"] = index
    result["reference_label"] = label

    return result


@app.post("/evidence")
def evidence(request: EvidenceRequest):

    if not request.question.strip():

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    try:

        return get_evidence_assistant().answer(
            request.question,
            mode=request.mode,
            top_k=request.top_k
        )

    except Exception as exc:

        system_error("evidence", exc)

        raise HTTPException(
            status_code=503,
            detail="Evidence assistant unavailable"
        )


@app.get("/metrics")
def metrics():

    events = read_events()

    assessments = [
        e["data"] for e in events
        if e["event_type"] == "PCAM_ASSESSMENT"
    ]

    errors = [
        e for e in events
        if e["event_type"] == "PCAM_SYSTEM_ERROR"
    ]

    decisions = {}

    for assessment in assessments:

        decision = assessment["decision"]

        decisions[decision] = (
            decisions.get(decision, 0) + 1
        )

    latencies = [
        a["latency_ms"] for a in assessments
        if "latency_ms" in a
    ]

    return {
        "audit_events": len(events),
        "assessments": len(assessments),
        "system_errors": len(errors),
        "decision_counts": decisions,
        "mean_assessment_latency_ms": (
            sum(latencies) / len(latencies)
            if latencies else None
        ),
        "scope": "cumulative_local_audit"
    }
