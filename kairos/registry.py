class Registry:
    """Generic plugin registry: impl name -> class."""
    def __init__(self, name):
        self.name = name
        self._plugins = {}

    def register(self, key):
        def deco(cls):
            self._plugins[key] = cls
            return cls
        return deco

    def create(self, impl, **kwargs):
        if impl not in self._plugins:
            raise ValueError(f"[{self.name}] Unknown impl '{impl}'. Available: {list(self._plugins)}")
        return self._plugins[impl](**kwargs)
