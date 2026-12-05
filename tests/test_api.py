from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image
from fastapi.testclient import TestClient

import src.audit as audit
import service.app as api

from src.image_input import load_test_patch


@pytest.fixture
def client(tmp_path, monkeypatch):

    monkeypatch.setattr(
        audit,
        "AUDIT_PATH",
        tmp_path / "events.jsonl"
    )

    with TestClient(api.app) as client:
        yield client


def encode_image(
    size=(96, 96),
    mode="RGB",
    color="white"
):

    buffer = BytesIO()

    Image.new(
        mode, size, color
    ).save(buffer, format="PNG")

    return buffer.getvalue()


def upload(client, content):

    return client.post(
        "/assess",
        files={
            "file": (
                "patch.png",
                content,
                "image/png"
            )
        }
    )


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readiness(client):

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["assessment_ready"] is True


def test_metadata(client):

    response = client.get("/metadata")

    assert response.status_code == 200

    data = response.json()

    assert data["model_version"] == "pcam-resnet50-v1"

    assert data["model_sha256"] == (
        "6b90cf0c0e1ed08f50f2ca5493c094b276"
        "46d02fc09c9d8046167025362a0186"
    )

    assert data["input_shape"] == [96, 96, 3]

    assert data["low_threshold"] == 0.02
    assert data["high_threshold"] == 0.585

    assert data["human_review_required"] is True
    assert data["clinical_validation"] is False


@pytest.mark.parametrize(
    "index,decision,score",
    [
        (350, "ROUTINE_REVIEW", 0.01396747),
        (9, "UNCERTAIN_REVIEW", 0.03934652),
        (26, "HIGH_PRIORITY", 0.90386599)
    ]
)
def test_sample_assessment(
    client, index, decision, score
):

    response = client.post(
        f"/assess/sample/{index}"
    )

    assert response.status_code == 200

    result = response.json()

    assessment = result["assessment"]
    report = result["report"]

    assert result["dataset_index"] == index
    assert assessment["decision"] == decision

    assert assessment["calibrated_score"] == (
        pytest.approx(score, abs=1e-4)
    )

    assert assessment["inference_performed"] is True
    assert assessment["human_review_required"] is True
    assert assessment["clinical_validation"] is False

    assert report["grounding_summary"]["blocked"] == 0

    assert report["case_id"] == assessment["case_id"]


def test_valid_image_upload(client):

    image, _ = load_test_patch(26)

    buffer = BytesIO()

    Image.fromarray(image).save(
        buffer, format="PNG"
    )

    response = upload(
        client,
        buffer.getvalue()
    )

    assert response.status_code == 200

    assessment = response.json()["assessment"]

    assert assessment["decision"] == "HIGH_PRIORITY"

    assert assessment["calibrated_score"] == (
        pytest.approx(0.90386599, abs=1e-4)
    )


def test_blank_image(client):

    response = upload(
        client,
        encode_image()
    )

    assert response.status_code == 200

    assessment = response.json()["assessment"]

    assert assessment["decision"] == "QUALITY_REVIEW"

    assert assessment["inference_performed"] is False

    assert assessment["calibrated_score"] is None


@pytest.mark.parametrize(
    "size",
    [(32, 32), (224, 224)]
)
def test_invalid_dimensions(client, size):

    response = upload(
        client,
        encode_image(size=size)
    )

    assert response.status_code == 422


def test_grayscale_rejected(client):

    response = upload(
        client,
        encode_image(mode="L", color=255)
    )

    assert response.status_code == 422


def test_corrupted_image(client):

    response = upload(
        client,
        b"invalid image content"
    )

    assert response.status_code == 422


def test_oversized_upload(client):

    response = upload(
        client,
        b"x" * (2 * 1024 * 1024 + 1)
    )

    assert response.status_code == 413


def test_missing_upload(client):

    response = client.post("/assess")

    assert response.status_code == 422


@pytest.mark.parametrize("index", [-1, 32768])
def test_invalid_sample_index(client, index):

    response = client.post(
        f"/assess/sample/{index}"
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "mode",
    ["internal", "scientific"]
)
def test_evidence_routing(
    client, monkeypatch, mode
):

    assistant = Mock()

    assistant.answer.return_value = {
        "mode": mode,
        "status": "VERIFIED",
        "answerable": True,
        "released_claims": [],
        "blocked_claims": [],
        "human_review_required": True,
        "clinical_validation": False
    }

    monkeypatch.setattr(
        api,
        "get_evidence_assistant",
        lambda: assistant
    )

    response = client.post(
        "/evidence",
        json={
            "question": "Test evidence question",
            "mode": mode,
            "top_k": 3
        }
    )

    assert response.status_code == 200
    assert response.json()["mode"] == mode

    assistant.answer.assert_called_once_with(
        "Test evidence question",
        mode=mode,
        top_k=3
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "Test", "mode": "invalid"},
        {"question": "Test", "top_k": 0},
        {"question": "Test", "top_k": 9},
        {"question": "Test", "top_k": True},
        {"question": "Test", "unexpected": True}
    ]
)
def test_invalid_evidence_request(client, payload):

    response = client.post(
        "/evidence",
        json=payload
    )

    assert response.status_code == 422


def test_evidence_refusal(client, monkeypatch):

    assistant = Mock()

    assistant.answer.return_value = {
        "status": "OUT_OF_SCOPE",
        "answerable": False,
        "released_claims": []
    }

    monkeypatch.setattr(
        api,
        "get_evidence_assistant",
        lambda: assistant
    )

    response = client.post(
        "/evidence",
        json={
            "question": "What is this patient's cancer stage?",
            "mode": "scientific"
        }
    )

    assert response.status_code == 200

    assert response.json()["status"] == "OUT_OF_SCOPE"

    assert response.json()["released_claims"] == []


def test_readiness_failure(client, monkeypatch):

    def unavailable():
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(
        api,
        "get_pipeline",
        unavailable
    )

    assert client.get("/ready").status_code == 503

    assert client.get("/health").status_code == 200


def test_assessment_failure(client, monkeypatch):

    def unavailable():
        raise RuntimeError("Simulated inference failure")

    monkeypatch.setattr(
        api,
        "get_pipeline",
        unavailable
    )

    response = upload(
        client,
        encode_image()
    )

    assert response.status_code == 503

    assert "assessment" not in response.json()


def test_metrics(client):

    response = client.get("/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["assessments"] >= 0
    assert data["system_errors"] >= 0

    assert isinstance(
        data["decision_counts"],
        dict
    )
