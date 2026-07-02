class BaseLLM:
    def chat(self, messages: list, **kwargs) -> dict:
        """messages: [{role, content}, ...] -> {text, usage}"""
        raise NotImplementedError
