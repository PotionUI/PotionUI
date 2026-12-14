from src.features.kits.expansion import KitExpander
from src.features.kits.repository import KitRepository


def inert_kit_expander() -> KitExpander:
    return KitExpander(KitRepository())


def inert_pins():
    from unittest.mock import Mock

    from src.features.generation.backend_pin import BackendPinPolicy

    return BackendPinPolicy(Mock(), Mock())
