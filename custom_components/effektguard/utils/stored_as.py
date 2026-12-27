"""Which file a setup of EffektGuard stores its data in."""

from homeassistant.config_entries import ConfigEntry

from ..const import SHARED_FILES_MINOR_VERSIONS


def stored_as(key: str, entry: ConfigEntry) -> str:
    """The name of the file: it carries the entry's id, so the next setup reads nothing of this one.

    Up to v1.0.2 every setup used the same file, and a removal left it. An F1155 set up after an F750
    was removed was controlled by where that one starts its immersion heater. An entry from then keeps
    the file it has: nothing is moved, so nothing can be lost at the update.
    """
    if entry.minor_version in SHARED_FILES_MINOR_VERSIONS:
        return key
    return f"{key}.{entry.entry_id}"
