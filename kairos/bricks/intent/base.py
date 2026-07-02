class BaseIntent:
    def classify(self, message: str) -> dict:
        """-> {topic, confidence}"""
        raise NotImplementedError
