from importlib import metadata


def get_version() -> str:
    """Return the installed package version."""
    try:
        return metadata.version("pluto-trading")
    except metadata.PackageNotFoundError:  # pragma: no cover - fallback in dev mode
        return "0.0.0"


__all__ = ["get_version"]
