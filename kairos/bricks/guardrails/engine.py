import re


class GuardrailsEngine:
    """Pre/post filter: PII redaction, banned-topic refusal, low-confidence fallback."""

    PII_PATTERNS = {
        "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
        "phone": re.compile(r"\b\d{2,4}[\s.-]?\d{3}[\s.-]?\d{3,4}\b"),
        "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    }

    def __init__(self, pii_rules=None, blocklist=None, min_confidence=0.3, **_):
        self.pii_rules = pii_rules or []
        self.blocklist = [b.lower() for b in (blocklist or [])]
        self.min_confidence = min_confidence

    def redact(self, text):
        flagged = False
        for rule in self.pii_rules:
            pattern = self.PII_PATTERNS.get(rule)
            if pattern and pattern.search(text):
                text = pattern.sub(f"[REDACTED_{rule.upper()}]", text)
                flagged = True
        return text, flagged

    def check_banned(self, text):
        low = text.lower()
        return any(b in low for b in self.blocklist)

    def pre_filter(self, text):
        text, pii_flagged = self.redact(text)
        banned = self.check_banned(text)
        return {"text": text, "flagged": pii_flagged or banned, "banned": banned}

    def post_filter(self, text, confidence=1.0):
        text, pii_flagged = self.redact(text)
        low_conf = confidence < self.min_confidence
        return {"text": text, "flagged": pii_flagged or low_conf, "low_confidence": low_conf}
