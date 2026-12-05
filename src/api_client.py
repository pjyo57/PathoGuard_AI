import os

from io import BytesIO

import httpx
from PIL import Image


class PathoGuardAPIClient:

    def __init__(self, base_url=None):

        self.base_url = (
            base_url
            or os.getenv(
                "PATHOGUARD_API_URL",
                "http://127.0.0.1:8000"
            )
        ).rstrip("/")

    def request(self, method, path, **kwargs):

        response = httpx.request(
            method,
            self.base_url + path,
            timeout=120.0,
            **kwargs
        )

        response.raise_for_status()

        return response.json()

    def health(self):

        return self.request(
            "GET", "/health"
        )

    def ready(self):

        return self.request(
            "GET", "/ready"
        )

    def metadata(self):

        return self.request(
            "GET", "/metadata"
        )

    def assess(self, image):

        buffer = BytesIO()

        Image.fromarray(image).save(
            buffer, format="PNG"
        )

        return self.request(
            "POST",
            "/assess",
            files={
                "file": (
                    "patch.png",
                    buffer.getvalue(),
                    "image/png"
                )
            }
        )

    def answer(
        self,
        question,
        mode="internal",
        top_k=3
    ):

        return self.request(
            "POST",
            "/evidence",
            json={
                "question": question,
                "mode": mode,
                "top_k": top_k
            }
        )

    def metrics(self):

        return self.request(
            "GET", "/metrics"
        )
