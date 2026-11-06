"""NecTo merged A1 release. Model identity is checked before deserialization."""
__version__ = "1.0.0"

def __getattr__(name):
    if name == "PreparedContextPotts":
        from .model import PreparedContextPotts
        return PreparedContextPotts
    raise AttributeError(name)
