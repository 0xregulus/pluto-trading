from __future__ import annotations

import binascii
from typing import Dict, List


def trim_value(value: str) -> str:
    """Remove decimal points and leading zeros from a string value."""
    return value.replace(".", "").lstrip("0")


def checksum_input(levels: List[Dict[str, str]]) -> str:
    parts = []
    for entry in levels[:10]:
        price = trim_value(str(entry["price"]))
        amount = trim_value(str(entry["amount"]))
        parts.append(f"{price}{amount}")
    return "".join(parts)


def orderbook_checksum(orderbook: Dict[str, List[Dict[str, str]]]) -> str:
    bids = checksum_input(orderbook.get("bids", []))
    asks = checksum_input(orderbook.get("asks", []))
    if not bids and not asks:
        return "0"
    checksum = binascii.crc32(f"{bids}{asks}".encode())
    return str(checksum)
