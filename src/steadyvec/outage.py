# Wrong or blocked keys, unpaid bills, timeouts and rate limits. Any 5xx counts too.
OUTAGE_STATUSES = {401, 402, 403, 408, 429}
MISTAKES = (TypeError, ValueError, LookupError, AttributeError, NameError, ImportError, AssertionError)


def is_outage(error):
    """Whether an error means the provider can't serve us, as opposed to a mistake in the request or the code.

    Errors with an HTTP status are judged by it. Without one, anything that isn't a common coding error counts,
    because every library has its own names for timeouts and lost connections.
    """
    status = http_status(error)
    if status:
        return status in OUTAGE_STATUSES or status >= 500
    return not isinstance(error, MISTAKES)


def http_status(error):
    """The HTTP status behind an error from httpx, requests, boto3, or the OpenAI, Cohere and Google libraries."""
    response = getattr(error, "response", None)
    if isinstance(response, dict):
        return response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    for holder in (error, response):
        for name in ("status_code", "code", "status"):
            value = getattr(holder, name, None)
            if isinstance(value, int) and 100 <= value < 600:
                return int(value)
    return None
