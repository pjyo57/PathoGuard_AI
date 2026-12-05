import time

from src.rag.generator import EvidenceRAG
from src.rag.scientific_generator import ScientificRAG
from src.audit import log_event


class EvidenceAssistant:

    MODES = {"internal", "scientific"}

    def __init__(
        self,
        internal=None,
        scientific=None
    ):

        self._internal = internal
        self._scientific = scientific

    def _get_engine(self, mode):

        if mode == "internal":

            if self._internal is None:
                self._internal = EvidenceRAG()

            return self._internal

        if mode == "scientific":

            if self._scientific is None:
                self._scientific = ScientificRAG()

            return self._scientific

        raise ValueError("Invalid evidence mode")

    def answer(
        self,
        question,
        mode="internal",
        top_k=3
    ):

        started = time.perf_counter()

        result = {
            "mode": mode,
            "answerable": False,
            "released_claims": [],
            "blocked_claims": [],
            "retrieved_sources": [],
            "human_review_required": True,
            "clinical_validation": False
        }

        def finish(status):

            result["status"] = status

            result["assistant_latency_ms"] = (
                time.perf_counter() - started
            ) * 1000

            log_event(
                "PCAM_EVIDENCE_ASSISTANT",
                result
            )

            return result

        if (
            not isinstance(mode, str)
            or mode not in self.MODES
        ):
            return finish("INVALID_MODE")

        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > 2000
        ):
            return finish("INVALID_QUESTION")

        if (
            type(top_k) is not int
            or not 1 <= top_k <= 8
        ):
            return finish("INVALID_TOP_K")

        result["question"] = question

        try:

            engine = self._get_engine(mode)

            response = engine.answer(
                question,
                top_k=top_k
            )

            result.update(response)

        except Exception as exc:

            result["error_type"] = (
                type(exc).__name__
            )

            return finish("EVIDENCE_UNAVAILABLE")

        result["mode"] = mode

        result["human_review_required"] = True

        result["clinical_validation"] = False

        return finish(
            result.get(
                "status",
                "EVIDENCE_UNAVAILABLE"
            )
        )
