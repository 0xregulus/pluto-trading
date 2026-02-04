from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
import asyncio
from decimal import Decimal
from typing import Any, Optional
from urllib.parse import parse_qsl, urlsplit

import httpx

from ..config import RipioCredentials
from ..core.models import Balance, OrderDraft, Trade
from .time_sync import TimeSynchronizer

LOG = logging.getLogger(__name__)


class RipioAPIError(RuntimeError):
    """Raised when the Ripio Trade API returns an error response."""

    def __init__(self, status_code: int, message: str, payload: Optional[dict[str, Any]] = None):
        super().__init__(f"{status_code} - {message}")
        self.status_code = status_code
        self.payload = payload or {}


class MissingCredentialsError(RuntimeError):
    """Raised when a private endpoint is invoked without credentials."""


class RipioClient:
    """Minimal async client for the Ripio Trade REST API."""

    def __init__(
        self,
        *,
        base_url: str,
        credentials: Optional[RipioCredentials],
        timestamp_tolerance: int = 5000,
        timeout: float = 15.0,
        time_sync_interval: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.credentials = credentials
        self.timestamp_tolerance = timestamp_tolerance
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)
        self._time_sync = TimeSynchronizer()
        self._time_sync_lock = asyncio.Lock()
        self._last_time_sync: float = 0.0
        self._time_sync_interval = time_sync_interval

    async def __aenter__(self) -> "RipioClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    async def get_public_trades(
        self, pair: str, *, page_size: int = 200, cursor: Optional[str] = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"pair": pair, "page_size": page_size}
        if cursor:
            params["c"] = cursor
        return await self._request("GET", "/v4/public/trades", params=params, private=False)

    async def get_public_ticker(self, pair: str) -> dict[str, Any]:
        return await self._request("GET", f"/v4/public/tickers/{pair}", private=False)

    async def get_order_book(self, pair: str, *, level: int = 2, depth: int = 50) -> dict[str, Any]:
        path = f"/v4/book/orders/level-{level}"
        params = {"pair": pair, "limit": depth}
        return await self._request("GET", path, params=params, private=True)

    async def get_balances(self, *, currency_code: Optional[str] = None) -> list[Balance]:
        params = {"currency_code": currency_code} if currency_code else None
        data = await self._request("GET", "/v4/user/balances", params=params, private=True)
        balances = []
        for raw in data:
            balances.append(
                Balance(
                    currency=str(raw["currency_code"]),
                    available=Decimal(str(raw["available_amount"])),
                    locked=Decimal(str(raw["locked_amount"])),
                )
            )
        return balances

    async def get_public_pairs(self) -> list[dict[str, Any]]:
        payload = await self._request("GET", "/v4/public/pairs", private=False)
        if isinstance(payload, dict):
            return payload.get("data", [])
        return payload or []
    async def get_trading_fees(self, *, pair: Optional[str] = None) -> list[dict[str, Any]]:
        params = {"pair": pair} if pair else None
        payload = await self._request("GET", "/v4/user/trading-fees", params=params, private=True)
        if isinstance(payload, dict):
            return payload.get("data", []) or []
        return payload or []

    async def get_open_orders(
        self,
        *,
        pair: Optional[str] = None,
        page_size: int = 100,
        cursor: Optional[str] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page_size": page_size}
        if pair:
            params["pair"] = pair
        if cursor:
            params["c"] = cursor
        return await self._request("GET", "/v4/orders/open", params=params, private=True)

    async def get_user_trades(
        self,
        *,
        pair: Optional[str] = None,
        page_size: int = 50,
        cursor: Optional[str] = None,
        start_timestamp: Optional[int] = None,
        end_timestamp: Optional[int] = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page_size": page_size}
        if pair:
            params["pair"] = pair
        if cursor:
            params["c"] = cursor
        if start_timestamp is not None:
            params["start_timestamp"] = start_timestamp
        if end_timestamp is not None:
            params["end_timestamp"] = end_timestamp
        return await self._request("GET", "/v4/user/trades", params=params, private=True)

    async def create_order(self, draft: OrderDraft, *, external_id: Optional[str] = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "pair": draft.pair,
            "side": draft.side.value,
            "type": draft.type,
            "amount": self._format_decimal(draft.amount),
        }
        if draft.price is not None:
            body["price"] = self._format_decimal(draft.price)
        if draft.post_only is not None:
            body["post_only"] = draft.post_only
        if draft.immediate_or_cancel is not None:
            body["immediate_or_cancel"] = draft.immediate_or_cancel
        if draft.fill_or_kill is not None:
            body["fill_or_kill"] = draft.fill_or_kill
        if external_id:
            body["external_id"] = external_id
        # Private endpoints live under /v4; using /orders returned 404 from the API.
        return await self._request("POST", "/v4/orders", json_body=body, private=True)

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        body = {"id": order_id}
        return await self._request("POST", "/v4/orders/cancel", json_body=body, private=True)

    async def list_orders(self, pair: str, *, status: Optional[str] = None) -> dict[str, Any]:
        params: dict[str, Any] = {"pair": pair}
        if status:
            params["status"] = status
        return await self._request("GET", "/v4/orders", params=params, private=True)

    async def get_server_time(self) -> int:
        payload = await self._request("GET", "/v4/public/server-time", private=False)
        if isinstance(payload, dict):
            data = payload.get("data", payload)
        else:
            data = {}
        server_time = data.get("server_time") or data.get("timestamp")
        if server_time is None:
            raise RipioAPIError(500, "Server time not provided")
        return int(server_time)

    async def sync_time(self) -> None:
        async with self._time_sync_lock:
            await self._time_sync.update(self.get_server_time)
            self._last_time_sync = time.time()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
        private: bool,
    ) -> Any:
        method = method.upper()
        split = urlsplit(path)
        normalized_path = split.path or "/"
        if not normalized_path.startswith("/"):
            normalized_path = f"/{normalized_path}"

        headers: dict[str, str] = {}
        query: dict[str, Any] = {}
        if split.query:
            query.update(dict(parse_qsl(split.query, keep_blank_values=True)))
        if params:
            normalized_params = self._normalize_params(params) or {}
            query.update(normalized_params)

        body_payload = self._normalize_payload(json_body)
        body_str = (
            json.dumps(body_payload, separators=(",", ":"), ensure_ascii=False) if body_payload else ""
        )
        content = body_str.encode("utf-8") if body_str else None

        if private:
            if not self.credentials:
                raise MissingCredentialsError(
                    "API token/secret are required for private endpoints. "
                    "Set RIPIO_API_TOKEN and RIPIO_API_SECRET."
                )
            await self._ensure_time_sync()
            timestamp = str(self._time_sync.time_ms())
            message = f"{timestamp}{method}{normalized_path}{body_str}"
            digest = hmac.new(
                self.credentials.api_secret.encode(),
                message.encode(),
                hashlib.sha256,
            ).digest()
            signature = base64.b64encode(digest).decode()
            headers.update(
                {
                    "Authorization": self.credentials.api_token,
                    "Timestamp": timestamp,
                    "Signature": signature,
                    "Content-Type": "application/json"
                }
            )
            if self.timestamp_tolerance:
                headers["Timestamp-tolerance"] = str(self.timestamp_tolerance)

        for attempt in range(2):
            try:
                response = await self._client.request(
                    method,
                    normalized_path,
                    params=query or None,
                    content=content,
                    headers=headers,
                )
            except httpx.TimeoutException as exc:
                raise RipioAPIError(408, f"Request timed out calling {normalized_path}") from exc
            except httpx.HTTPError as exc:
                raise RipioAPIError(503, f"Network error calling {normalized_path}: {exc}") from exc
            if response.status_code == 401 and private and attempt == 0:
                LOG.warning("Received 401 for %s, attempting time re-sync", normalized_path)
                await self.sync_time()
                timestamp = str(self._time_sync.time_ms())
                message = f"{timestamp}{method}{normalized_path}{body_str}"
                digest = hmac.new(
                    self.credentials.api_secret.encode(),
                    message.encode(),
                    hashlib.sha256,
                ).digest()
                signature = base64.b64encode(digest).decode()
                headers["Timestamp"] = timestamp
                headers["Signature"] = signature
                continue
            payload = self._parse_response(response)
            break
        data = payload.get("data", payload)
        error_code = payload.get("error_code")
        if error_code not in (None, 0):
            raise RipioAPIError(response.status_code, payload.get("message", "Unknown error"), payload)
        return data

    def _parse_response(self, response: httpx.Response) -> Any:
        text = response.text
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:  # pragma: no cover - network failure
            message = text or "Invalid JSON response"
            raise RipioAPIError(response.status_code, message) from exc

        if response.status_code != 200:
            error_message = text
            if isinstance(payload, dict):
                error_message = payload.get("message") or error_message
            raise RipioAPIError(
                response.status_code,
                error_message or f"HTTP {response.status_code}",
                payload if isinstance(payload, dict) else None,
            )

        return payload

    @staticmethod
    def _format_decimal(value: Decimal) -> str:
        normalized = value.normalize()
        return format(normalized, "f")

    def _normalize_payload(self, payload: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if payload is None:
            return None

        def convert(value: Any) -> Any:
            if isinstance(value, Decimal):
                return self._format_decimal(value)
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [convert(item) for item in value]
            return value

        return {key: convert(val) for key, val in payload.items()}

    def _normalize_params(self, params: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if params is None:
            return None
        out: dict[str, Any] = {}
        for key, value in params.items():
            if value is None:
                continue
            if isinstance(value, Decimal):
                out[key] = self._format_decimal(value)
            else:
                out[key] = value
        return out

    async def _ensure_time_sync(self) -> None:
        if not self.credentials:
            return
        now = time.time()
        if not self._time_sync.initialized or (now - self._last_time_sync) > self._time_sync_interval:
            await self.sync_time()


def trades_from_payload(payload: dict[str, Any]) -> list[Trade]:
    trades_data = payload.get("trades", [])
    trades = [Trade.from_api(item) for item in trades_data]
    trades.sort(key=lambda t: t.timestamp)
    return trades
