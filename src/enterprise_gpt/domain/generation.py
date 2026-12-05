from dataclasses import dataclass


@dataclass(frozen=True)
class Generation:
    text: str
    prefill_seconds: float | None = None
    decode_seconds: float | None = None
