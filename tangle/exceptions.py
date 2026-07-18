"""Domain exceptions for Tangle."""


class TangleError(Exception):
    """Base class for all Tangle errors."""


class NotFoundError(TangleError):
    """Requested entity does not exist."""


class ValidationError(TangleError):
    """Entity or request failed domain validation."""


class StateError(TangleError):
    """Operation not allowed in the entity's current lifecycle state."""


class CapacityError(TangleError):
    """A layer has no free bucket capacity for the requested traffic."""
