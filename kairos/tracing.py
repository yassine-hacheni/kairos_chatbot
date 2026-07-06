from contextlib import contextmanager

try:
    from langfuse import get_client, propagate_attributes
except ImportError:
    get_client = None


class Tracer:
    """Thin wrapper around the Langfuse Python SDK (v3, OTEL-based).
    Reads credentials from env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST.
    """

    def __init__(self, enabled=True, **_):
        self.enabled = enabled and get_client is not None
        self.client = get_client() if self.enabled else None

    @contextmanager
    def turn(self, conversation_id, message):
        """Root span for one chat turn. Its input/output becomes the Langfuse trace's input/output."""
        if not self.enabled:
            yield None
            return
        with self.client.start_as_current_observation(
            as_type="span", name="chat-turn", input={"message": message}
        ) as root:
            with propagate_attributes(session_id=conversation_id):
                yield root

    @contextmanager
    def span(self, name, **kwargs):
        if not self.enabled:
            yield None
            return
        with self.client.start_as_current_observation(as_type="span", name=name, **kwargs) as s:
            yield s

    @contextmanager
    def generation(self, name, model=None, input_messages=None):
        if not self.enabled:
            yield None
            return
        with self.client.start_as_current_observation(
            as_type="generation", name=name, model=model, input=input_messages
        ) as g:
            yield g
