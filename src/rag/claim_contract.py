import re


def normalize_field_path(field: str) -> str:

    if not isinstance(field, str):
        raise ValueError("Field must be a string")

    field = field.strip()

    # Remove the evidence wrapper prefix.
    if field.startswith("data."):
        field = field[5:]

    # Convert array notation to dot notation.
    field = re.sub(
        r"\[([0-9]+)\]",
        r".\1",
        field
    )

    # Reject malformed or unsupported paths.
    if not re.fullmatch(
        r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*",
        field
    ):
        raise ValueError("Invalid field path")

    return field


def normalize_claim(claim: dict) -> dict:

    normalized = dict(claim)

    normalized["field"] = normalize_field_path(
        claim["field"]
    )

    return normalized
