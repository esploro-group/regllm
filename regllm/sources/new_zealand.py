"""New Zealand legislation from the Parliamentary Counsel Office (PCO) API.

Uses ``https://api.legislation.govt.nz`` only (never scrapes ``www.legislation.govt.nz``).
Requires a personal API key in ``REGLLM_NZ_LEGISLATION_KEY``.
"""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from datetime import date as Date
from typing import Any
from urllib.parse import urlsplit

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import Clock, clean, iso_date, local_name, parse_xml, utc_now
from regllm.sources.http import HttpClient, HttpResponse

KEY_ENV = "REGLLM_NZ_LEGISLATION_KEY"
POSITION = "ships"
ATTRIBUTION = (
    "Source: New Zealand Legislation (Parliamentary Counsel Office), "
    "https://www.legislation.govt.nz, retrieved {date}. "
    "No copyright in New Zealand legislation (Copyright Act 1994, s 27)."
)
API_HOST = "api.legislation.govt.nz"
SITE_HOST = "www.legislation.govt.nz"
API = f"https://{API_HOST}"
MIN_INTERVAL = 1.0
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")


def _full_date(iso: str) -> str:
    day = Date.fromisoformat(iso)
    return f"{day.day} {day:%B %Y}"


def _text(el: ET.Element) -> str:
    return clean(" ".join("".join(el.itertext()).split()))


def _is_repealed(el: ET.Element) -> bool:
    status = (el.get("status") or "").strip().lower()
    if status == "repealed":
        return True
    for child in el:
        if local_name(child.tag) == "heading" and _text(child).lower() == "[repealed]":
            return True
    return False


def parse_nz_xml(
    xml_bytes: bytes,
    work_id: str,
    title: str,
    retrieved_at: str,
    *,
    position: str = POSITION,
) -> list[Provision]:
    """Split a PCO version XML document into one :class:`Provision` per section."""
    root = parse_xml(xml_bytes, work_id)
    provs: list[Provision] = []
    for el in root.iter():
        if local_name(el.tag) != "prov":
            continue
        if _is_repealed(el):
            continue
        label = ""
        heading = ""
        body_parts: list[str] = []
        for child in el:
            tag = local_name(child.tag)
            if tag == "label":
                label = _text(child)
            elif tag == "heading":
                heading = _text(child)
            elif tag in ("prov.body", "body"):
                t = _text(child)
                if t:
                    body_parts.append(t)
        if not label or not body_parts:
            continue
        citation = f"{title}, s {label}"
        provs.append(
            Provision(
                jurisdiction="NZ",
                regulator="Parliamentary Counsel Office (New Zealand)",
                instrument=title,
                provision_id=citation,
                title=heading or citation,
                source_url=f"https://{SITE_HOST}/",
                source_licence=ATTRIBUTION.format(date=_full_date(retrieved_at)),
                position=position,
                text="\n".join(body_parts),
                retrieved_at=retrieved_at,
                language="en",
                translation=False,
            )
        )
    return provs


def _pick_version(versions: list[dict[str, Any]], as_of: str | None, work_id: str) -> dict[str, Any]:
    if not versions:
        raise SourceError(f"{work_id}: PCO API returned no versions")
    if as_of is None:
        return max(versions, key=lambda v: v.get("start_date") or "")
    for v in versions:
        start = (v.get("start_date") or "")[:10]
        end = (v.get("end_date") or "")[:10]
        if start and as_of >= start and (not end or as_of <= end):
            return v
    raise SourceError(f"{work_id}: no version in force on {as_of}")


class NzLegislationAdapter:
    """New Zealand Acts and secondary legislation via the PCO API."""

    name = "nz-legislation"
    redistribution_warning = None

    def __init__(
        self,
        works: Iterable[str],
        *,
        date: str | None = None,
        api_key: str | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.works = [w.strip() for w in works if w.strip()]
        if not self.works:
            raise SourceError("nz-legislation: give at least one work id via --select")
        if date is not None:
            try:
                valid = bool(_DATE_RE.match(date) and Date.fromisoformat(date))
            except ValueError:
                valid = False
            if not valid:
                raise SourceError(f"nz-legislation date must be YYYY-MM-DD, got {date!r}")
        key = api_key if api_key is not None else os.environ.get(KEY_ENV, "")
        if not key.strip():
            raise SourceError(
                f"nz-legislation requires a personal PCO API key in {KEY_ENV}. "
                "Request one from the Parliamentary Counsel Office and export it before running."
            )
        self._api_key = key.strip()
        self.date = date
        self.client = client or HttpClient(min_interval=MIN_INTERVAL)
        self.client.min_interval = max(self.client.min_interval, MIN_INTERVAL)
        self.clock = clock

    def _headers(self, accept: str) -> dict[str, str]:
        return {"Accept": accept, "X-API-Key": self._api_key}

    def get(self, url: str, accept: str) -> HttpResponse:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != API_HOST:
            raise SourceError(f"not a PCO API URL (refusing non-API fetch): {url!r}")
        if self.client.offline:
            raise SourceError(f"offline mode: not fetching {url}")
        self.client._throttle()
        self.client.requests += 1
        resp = self.client.fetch(url, {"User-Agent": self.client.user_agent, **self._headers(accept)})
        if resp.status == 202 and resp.header("x-amzn-waf-action"):
            raise SourceError(
                f"{url}: received AWS WAF challenge (HTTP 202); stopping without retrying."
            )
        if resp.status != 200:
            raise SourceError(f"{url}: HTTP {resp.status}")
        return resp

    def provisions(self) -> Iterator[Provision]:
        retrieved = iso_date(self.clock)
        for work_id in dict.fromkeys(self.works):
            work_resp = self.get(f"{API}/v0/works/{work_id}", "application/json")
            try:
                work = json.loads(work_resp.body)
                title = clean(work["title"])
            except (ValueError, KeyError, TypeError) as exc:
                raise SourceError(f"{work_id}: unexpected work reply: {exc!r}") from exc

            versions_resp = self.get(f"{API}/v0/works/{work_id}/versions", "application/json")
            try:
                versions_data = json.loads(versions_resp.body)
                versions = versions_data["versions"]
            except (ValueError, KeyError, TypeError) as exc:
                raise SourceError(f"{work_id}: unexpected versions reply: {exc!r}") from exc

            chosen = _pick_version(versions, self.date, work_id)
            xml_url = chosen.get("xml_url") or f"{API}/v0/versions/{chosen['version_id']}"
            xml_resp = self.get(xml_url, "application/xml")

            third_party = bool(work.get("third_party_copyright"))
            position = "user-files" if third_party else POSITION
            provs = parse_nz_xml(xml_resp.body, work_id, title, retrieved, position=position)
            if not provs:
                raise SourceError(f"{work_id}: no sections found in version XML")
            yield from provs
