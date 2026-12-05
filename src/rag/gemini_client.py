import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[2]


class GeminiClient:

    def __init__(self):

        load_dotenv(ROOT / ".env")

        key = os.getenv("GEMINI_API_KEY")

        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured"
            )

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(
            api_key=key
        )

    def generate_json(
        self,
        prompt,
        system_instruction,
        schema=None
    ):

        start = time.perf_counter()

        config = {
            "system_instruction": system_instruction,
            "temperature": 0,
            "response_mime_type": "application/json"
        }

        if schema is not None:
            def clean_schema(node):
                if isinstance(node, dict):
                    return {
                        k: clean_schema(v)
                        for k, v in node.items()
                        if k not in {
                            "additionalProperties",
                            "additional_properties"
                        }
                    }

                if isinstance(node, list):
                    return [
                        clean_schema(v)
                        for v in node
                    ]

                return node

            raw_schema = (
                schema.model_json_schema()
                if hasattr(schema, "model_json_schema")
                else schema
            )

            config["response_schema"] = clean_schema(
                raw_schema
            )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                **config
            )
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        if not response.text:
            raise RuntimeError(
                "Gemini returned no usable response"
            )

        usage = response.usage_metadata

        return {
            "data": json.loads(response.text),
            "model": self.model,
            "latency_ms": elapsed,
            "usage": {
                "input_tokens": getattr(
                    usage,
                    "prompt_token_count",
                    None
                ),
                "output_tokens": getattr(
                    usage,
                    "candidates_token_count",
                    None
                ),
                "total_tokens": getattr(
                    usage,
                    "total_token_count",
                    None
                )
            }
        }
