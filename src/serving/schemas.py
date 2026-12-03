from pydantic import BaseModel


class Health(BaseModel):
    status: str
    model_loaded: bool


class ColorizeResult(BaseModel):
    width: int
    height: int
    latency_ms: int
    original: str  # data URL
    colorized: str  # data URL
