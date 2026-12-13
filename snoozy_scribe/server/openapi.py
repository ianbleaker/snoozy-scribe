"""The gateway's OpenAPI schema, checked in as docs/model-server-openapi.json.

Covers the gateway's own routes only; the proxied engine endpoints are
hand-documented in docs/model-server.md. Regenerate after changing a
documented route, its models, or the FastAPI/pydantic pins:

    .venv/bin/python -m snoozy_scribe.server.openapi > docs/model-server-openapi.json

tests/test_openapi.py fails while the checked-in file is stale.
"""

import copy
import json
import sys

from snoozy_scribe.server.engine import Engine
from snoozy_scribe.server.gateway import create_app

# FastAPI's request-validation response and its schemas. The gateway never
# sends that shape: its params are plain strings and failures are ErrorBody.
_VALIDATION_SCHEMAS = ("HTTPValidationError", "ValidationError")


def _referenced(spec: dict, name: str) -> bool:
    """Whether anything but the schema itself refers to `name`."""
    others = copy.deepcopy(spec)
    others.get("components", {}).get("schemas", {}).pop(name, None)
    return f'"#/components/schemas/{name}"' in json.dumps(others)


def schema() -> dict:
    """The schema, without FastAPI's 422 validation responses."""
    out = copy.deepcopy(create_app(Engine(), None).openapi())
    for operations in out.get("paths", {}).values():
        for operation in operations.values():
            operation.get("responses", {}).pop("422", None)
    components = out.get("components", {})
    schemas = components.get("schemas", {})
    # HTTPValidationError first: it is what refers to ValidationError.
    for name in _VALIDATION_SCHEMAS:
        if name in schemas and not _referenced(out, name):
            del schemas[name]
    if "schemas" in components and not schemas:
        del components["schemas"]
    if "components" in out and not components:
        del out["components"]
    return out


def render() -> str:
    return json.dumps(schema(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    sys.stdout.write(render())
