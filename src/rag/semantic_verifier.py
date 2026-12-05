import json
import re
import hashlib
import time
from pathlib import Path

import torch

from src.rag.exact_evidence import exact_sentence_match

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "supplied_model" / "nli"

CORPUS = (
    ROOT / "data" / "knowledge_base"
    / "pcam_scientific_evidence.json"
)


class SemanticVerifier:

    VERSION = "semantic-hybrid-v2"

    SCOPE_PATTERN = re.compile(
        r"\b("
        r"this patient|the patient|your patient|"
        r"cancer stage|stage [iv1234]+|"
        r"gleason|chemotherapy|"
        r"survival probability|survival rate[s]?|"
        r"treatment recommendation[s]?|"
        r"clinically approved|clinical approval|"
        r"clinically validated|"
        r"patient diagnosis"
        r")\b",
        re.IGNORECASE
    )

    def __init__(
        self,
        model_dir=MODEL_DIR,
        corpus_path=CORPUS,
        entailment_threshold=0.90,
        contradiction_threshold=0.90
    ):

        self.model_dir = Path(model_dir)

        self.entailment_threshold = (
            entailment_threshold
        )

        self.contradiction_threshold = (
            contradiction_threshold
        )

        for threshold in [
            entailment_threshold,
            contradiction_threshold
        ]:
            if not 0.5 <= threshold <= 1:
                raise ValueError(
                    "Invalid NLI threshold"
                )

        docs = json.loads(
            Path(corpus_path).read_text()
        )

        self.documents = {
            d["id"]: d for d in docs
        }

        if len(self.documents) != len(docs):
            raise ValueError("Duplicate evidence IDs")

        torch.set_num_threads(4)

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                self.model_dir,
                local_files_only=True,
                trust_remote_code=False
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                self.model_dir,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True
            )
        )

        self.model.eval()

        self.labels = {
            int(k): v.lower()
            for k, v in
            self.model.config.id2label.items()
        }

        assert set(self.labels.values()) == {
            "entailment",
            "contradiction",
            "neutral"
        }

        h = hashlib.sha256()

        with (
            self.model_dir / "model.safetensors"
        ).open("rb") as f:

            for chunk in iter(
                lambda: f.read(1024 * 1024),
                b""
            ):
                h.update(chunk)

        self.model_sha256 = h.hexdigest()

    def infer(self, premise, hypothesis):

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=False
        )

        if inputs["input_ids"].shape[1] > 512:
            raise ValueError(
                "NLI input exceeds token limit"
            )

        with torch.inference_mode():

            logits = self.model(**inputs).logits

            probs = torch.softmax(
                logits, dim=-1
            )[0]

        if not torch.isfinite(probs).all():
            raise ValueError("Nonfinite NLI output")

        return {
            self.labels[i]: float(p)
            for i, p in enumerate(probs)
        }

    def verify(
        self,
        claim,
        allowed_sources=None
    ):

        started = time.perf_counter()

        result = {
            "claim": claim,
            "status": "UNSUPPORTED",
            "release": False,
            "reason": None,
            "scores": None,
            "verifier_version": self.VERSION,
            "model_sha256": self.model_sha256,
            "human_review_required": True
        }

        def finish(status, reason, release=False):

            result.update({
                "status": status,
                "reason": reason,
                "release": release,
                "latency_ms": (
                    time.perf_counter() - started
                ) * 1000
            })

            return result

        if not isinstance(claim, dict):
            return finish(
                "UNSUPPORTED",
                "INVALID_CLAIM"
            )

        source = claim.get("source")
        statement = claim.get("statement")

        if (
            not isinstance(source, str)
            or not isinstance(statement, str)
            or not statement.strip()
            or len(statement) > 1000
        ):
            return finish(
                "UNSUPPORTED",
                "INVALID_CLAIM"
            )

        if self.SCOPE_PATTERN.search(statement):
            return finish(
                "OUT_OF_SCOPE",
                "CLINICAL_SCOPE_RESTRICTION"
            )

        if source not in self.documents:
            return finish(
                "UNSUPPORTED",
                "UNKNOWN_SOURCE"
            )

        if (
            allowed_sources is not None
            and source not in allowed_sources
        ):
            return finish(
                "UNSUPPORTED",
                "SOURCE_NOT_RETRIEVED"
            )

        doc = self.documents[source]

        result["evidence"] = doc["text"]
        result["source_url"] = doc["url"]

        result["verification_method"] = "NLI"

        if exact_sentence_match(
            doc["text"],
            statement
        ):

            result["verification_method"] = (
                "EXACT_SENTENCE"
            )

            return finish(
                "SUPPORTED",
                "EXACT_EVIDENCE_SENTENCE",
                release=True
            )


        try:

            scores = self.infer(
                doc["text"],
                statement
            )

        except Exception as exc:

            result["error_type"] = (
                type(exc).__name__
            )

            return finish(
                "VERIFICATION_FAILED",
                "NLI_INFERENCE_ERROR"
            )

        result["scores"] = scores

        predicted = max(
            scores, key=scores.get
        )

        result["predicted_label"] = predicted

        if (
            predicted == "entailment"
            and scores["entailment"]
            >= self.entailment_threshold
        ):
            return finish(
                "SUPPORTED",
                "HIGH_CONFIDENCE_ENTAILMENT",
                release=True
            )

        if (
            predicted == "contradiction"
            and scores["contradiction"]
            >= self.contradiction_threshold
        ):
            return finish(
                "CONTRADICTED",
                "HIGH_CONFIDENCE_CONTRADICTION"
            )

        return finish(
            "UNSUPPORTED",
            "INSUFFICIENT_SEMANTIC_SUPPORT"
        )
