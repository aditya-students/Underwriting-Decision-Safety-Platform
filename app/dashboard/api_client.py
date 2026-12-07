"""HTTP client for communicating with the FastAPI backend from Streamlit."""

import os
from typing import Any

import httpx


class ApiClientError(Exception):
    """Raised when the FastAPI backend is unreachable or returns an error response."""


class UnderwritingApiClient:
    """Thin HTTP client wrapping all FastAPI backend endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved = base_url or os.getenv("API_BASE_URL") or "http://localhost:8000"
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        json_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an HTTP request and translate transport/HTTP errors cleanly."""
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.request(method=method, url=url, json=json_payload)
        except httpx.HTTPError as exc:
            raise ApiClientError(
                f"Unable to reach FastAPI backend at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiClientError(f"API error ({response.status_code}) on {path}: {detail}")

        data = response.json()
        return dict(data) if isinstance(data, dict) else {"data": data}

    def get_health(self) -> dict[str, Any]:
        """Call ``GET /health``."""
        return self._request("GET", "/health")

    def get_model_info(self) -> dict[str, Any]:
        """Call ``GET /model-info``."""
        return self._request("GET", "/model-info")

    def get_metrics(self) -> dict[str, Any]:
        """Call ``GET /metrics``."""
        return self._request("GET", "/metrics")

    def predict(
        self,
        applicant: dict[str, Any],
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /predict``."""
        payload: dict[str, Any] = {"applicant": applicant}
        if policy is not None:
            payload["policy"] = policy
        return self._request("POST", "/predict", json_payload=payload)

    def predict_batch(
        self,
        applicants: list[dict[str, Any]],
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /predict/batch``."""
        payload: dict[str, Any] = {"applicants": applicants}
        if policy is not None:
            payload["policy"] = policy
        return self._request("POST", "/predict/batch", json_payload=payload)

    def explain(
        self,
        applicant: dict[str, Any],
        top_k: int = 10,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /explain``."""
        payload: dict[str, Any] = {"applicant": applicant, "top_k": top_k}
        if policy is not None:
            payload["policy"] = policy
        return self._request("POST", "/explain", json_payload=payload)

    def evaluate_decision_policy(self, policy_payload: dict[str, Any]) -> dict[str, Any]:
        """Call ``POST /decision-policy/evaluate``."""
        return self._request("POST", "/decision-policy/evaluate", json_payload=policy_payload)
