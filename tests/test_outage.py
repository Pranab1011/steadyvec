import json

import httpx
import pytest

from steadyvec.outage import is_outage
from steadyvec.providers import ProviderError


class SdkError(Exception):
    """Shaped like the errors from the OpenAI and Cohere libraries."""

    def __init__(self, status_code):
        self.status_code = status_code


class BotoError(Exception):
    def __init__(self, status):
        self.response = {"Error": {"Code": "Some"}, "ResponseMetadata": {"HTTPStatusCode": status}}


def httpx_error(status):
    request = httpx.Request("POST", "https://example.test")
    return httpx.HTTPStatusError("failed", request=request, response=httpx.Response(status, request=request))


@pytest.mark.parametrize("kind", [SdkError, BotoError, httpx_error, lambda status: ProviderError("failed", status)])
@pytest.mark.parametrize("status, outage", [(401, True), (402, True), (403, True), (429, True), (500, True), (503, True),
                                            (400, False), (404, False), (413, False), (422, False)])
def test_errors_with_a_status(kind, status, outage):
    assert is_outage(kind(status)) == outage


@pytest.mark.parametrize("error, outage", [
    (httpx.ReadTimeout("slow"), True),
    (ConnectionResetError(), True),
    (TimeoutError(), True),
    (ProviderError("no provider available"), True),
    (TypeError("a bug"), False),
    (KeyError("data"), False),
    (json.JSONDecodeError("a bug", "", 0), False),
])
def test_errors_without_a_status(error, outage):
    assert is_outage(error) == outage
