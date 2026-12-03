"""MLflow traces for one chat session. Image bodies are not logged."""

from contextlib import contextmanager

EXPERIMENT = "rareplanes-chat"


def redact(value):
    """Replace photo payloads with a label. Leaves class names and tallies alone."""
    if isinstance(value, (bytes, bytearray)):
        return "uploaded-image"
    if isinstance(value, str):
        if value.startswith(("data:", "base64:")) or "base64," in value:
            return "uploaded-image"
        return value
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


def require_tracing():
    """Stop when this MLflow build cannot record a span."""
    import mlflow

    print(mlflow.__version__, flush=True)
    if not hasattr(mlflow, "start_span") or not hasattr(mlflow, "update_current_trace"):
        raise SystemExit("This MLflow build has no tracing API")
    return mlflow.__version__


class MemoryTrace:
    """Records the payloads a turn would log. Used when MLflow is not called."""

    def __init__(self):
        self.events = []

    def model(self, messages, response):
        self.events.append(
            {"kind": "model", "messages": redact(messages), "response": redact(response)}
        )

    def tool(self, name, arguments, result):
        self.events.append(
            {
                "kind": "tool",
                "name": name,
                "arguments": redact(arguments),
                "result": redact(result),
            }
        )


class MLflowTrace:
    """Child spans. Call these inside an active turn span."""

    def model(self, messages, response):
        import mlflow

        with mlflow.start_span(name="model", span_type="CHAT_MODEL") as span:
            span.set_inputs(redact(messages))
            span.set_outputs(redact(response))

    def tool(self, name, arguments, result):
        import mlflow

        with mlflow.start_span(name=name or "tool", span_type="TOOL") as span:
            span.set_inputs({"name": name, "arguments": redact(arguments)})
            span.set_outputs(redact(result))


@contextmanager
def start_turn(session_id, text, image_count):
    """Open the root span for one user message and set the session id."""
    import mlflow

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_span(name="chat-turn") as span:
        mlflow.update_current_trace(session_id=session_id)
        span.set_inputs({"text": text, "images": ["uploaded-image"] * image_count})
        yield span
