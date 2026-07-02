class BaseEmbed:
    def embed(self, texts: list) -> list:
        """list[str] -> list[vector]"""
        raise NotImplementedError
