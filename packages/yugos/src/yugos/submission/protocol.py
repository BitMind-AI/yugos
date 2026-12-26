"""Worker messages over bounded, newline-delimited JSON."""

from __future__ import annotations

import json
from typing import Annotated, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_serializer, model_validator

from yugos.inference.actions import ModelChoice, RequiredModels, require_declared_fallback
from yugos.inference.chat import ModelInput

SCHEMA = "yugos.worker.v5"
# Bounds one message in either direction; sized to hold a long agentic conversation.
MAX_FRAME_BYTES = 8 * 1024 * 1024
ROUTING_RUNTIME = "python-safetensors-route-v1"
SubmissionRuntime = Literal["python-safetensors-route-v1"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class Failure(StrictModel):
    code: Literal[
        "preparation.archive_invalid",
        "preparation.manifest_invalid",
        "preparation.dependencies_unsupported",
        "preparation.weights_invalid",
        "preparation.digest_mismatch",
        "preparation.internal",
        "handshake.protocol",
        "load.failed",
        "request.failed",
        "request.invalid_action",
        "request.protocol",
    ]
    detail: str = Field(default="", max_length=1000)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def request_matches_phase(self):
        if self.code.startswith("request.") != (self.request_id is not None):
            raise ValueError(
                "request failures require a request ID; other failures cannot have one"
            )
        return self

    @property
    def owner(self) -> Literal["submission", "infrastructure"]:
        if self.code in {"preparation.internal", "handshake.protocol"}:
            return "infrastructure"
        return "submission"


class PreparedMetadata(StrictModel):
    """Verified identity and declarations, returned before any submission code loads."""

    submission_sha256: Digest
    manifest_sha256: Digest
    name: str = Field(min_length=1, max_length=256)
    version: str = Field(min_length=1, max_length=128)
    runtime: SubmissionRuntime
    required_models: RequiredModels
    fallback_model: ModelChoice | None = None

    @model_validator(mode="after")
    def declared_fallback(self):
        require_declared_fallback(self.fallback_model, self.required_models)
        return self

    @model_serializer(mode="wrap")
    def preserve_existing_metadata(self, handler):
        data = handler(self)
        if self.fallback_model is None:
            data.pop("fallback_model", None)
        return data


class Envelope(StrictModel):
    schema_name: Literal[SCHEMA] = Field(alias="schema", default=SCHEMA)
    session_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    sequence: int = Field(ge=0)


class Start(Envelope):
    kind: Literal["start"] = "start"
    submission_sha256: Digest
    expected_manifest_sha256: Digest | None = None


class Prepared(Envelope):
    kind: Literal["prepared"] = "prepared"
    metadata: PreparedMetadata


class Load(Envelope):
    kind: Literal["load"] = "load"


class Loaded(Envelope):
    kind: Literal["loaded"] = "loaded"


class Route(Envelope):
    kind: Literal["route"] = "route"
    request_id: str = Field(min_length=1, max_length=128)
    input: ModelInput


class Routed(Envelope):
    kind: Literal["routed"] = "routed"
    request_id: str = Field(min_length=1, max_length=128)
    model: ModelChoice


class Failed(Envelope):
    kind: Literal["failed"] = "failed"
    failure: Failure


class Shutdown(Envelope):
    kind: Literal["shutdown"] = "shutdown"


class Stopped(Envelope):
    kind: Literal["stopped"] = "stopped"


Message = Annotated[
    Start | Prepared | Load | Loaded | Route | Routed | Failed | Shutdown | Stopped,
    Field(discriminator="kind"),
]
_ADAPTER = TypeAdapter(Message)


class MessageTooLarge(ValueError):
    """A message that does not fit one worker frame; `size` is its encoded bytes."""

    def __init__(self, size: int):
        super().__init__("worker message exceeds the size limit")
        self.size = size


def encode_line(message: Message) -> str:
    payload = json.dumps(
        message.model_dump(mode="json", by_alias=True, exclude_none=True),
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    if (size := len(payload.encode("utf-8"))) > MAX_FRAME_BYTES:
        raise MessageTooLarge(size)
    return payload + "\n"


def decode_line(line: str) -> Message:
    if not line.endswith("\n") or len(line[:-1].encode("utf-8")) > MAX_FRAME_BYTES:
        raise ValueError("worker message is incomplete or oversized")
    return _ADAPTER.validate_python(json.loads(line))


def read_message(stream: TextIO) -> Message:
    line = stream.readline(MAX_FRAME_BYTES + 2)
    if not line:
        raise EOFError("worker stream closed")
    return decode_line(line)


def write_message(stream: TextIO, message: Message) -> None:
    encoded = encode_line(message)
    if stream.write(encoded) != len(encoded):
        raise OSError("worker message write was incomplete")
    stream.flush()
