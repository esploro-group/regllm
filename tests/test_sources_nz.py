import logging
from pathlib import Path

import pytest

from regllm.errors import SourceError
from regllm.sources.http import HttpResponse
from regllm.sources.new_zealand import API, KEY_ENV, NzLegislationAdapter
from tests.fakes import FakeFetch, FakeTime, client, fixed_clock

FIX = Path(__file__).parent / "fixtures" / "sources" / "nz"
FAKE_KEY = "test-secret-nz-key-do-not-leak"


def _routes() -> dict[str, HttpResponse]:
    return {
        f"{API}/v0/works/act-2013-069/versions": HttpResponse(
            200, (FIX / "versions.json").read_bytes(), {}, ""
        ),
        f"{API}/v0/works/act-2013-069": HttpResponse(
            200, (FIX / "work.json").read_bytes(), {}, ""
        ),
        f"{API}/v0/versions/v-2024-01-01/xml": HttpResponse(
            200, (FIX / "version_2024.xml").read_bytes(), {}, ""
        ),
        f"{API}/v0/versions/v-2020-01-01/xml": HttpResponse(
            200, (FIX / "version_2024.xml").read_bytes(), {}, ""
        ),
    }


def test_missing_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(SourceError, match=KEY_ENV):
        NzLegislationAdapter(["act-2013-069"])


def test_parses_sections_skips_repealed_and_never_leaks_key(caplog):
    caplog.set_level(logging.DEBUG)
    fetch = FakeFetch(_routes())
    timer = FakeTime()
    adapter = NzLegislationAdapter(
        ["act-2013-069"],
        api_key=FAKE_KEY,
        client=client(fetch, timer),
        clock=fixed_clock(2026, 12, 25),
    )
    provs = list(adapter.provisions())
    assert len(provs) == 1
    p = provs[0]
    assert p.provision_id == "Financial Markets Conduct Act 2013, s 22"
    assert p.jurisdiction == "NZ"
    assert p.language == "en"
    assert p.translation is False
    assert p.position == "ships"
    assert "Copyright Act 1994, s 27" in p.source_licence
    assert "25 December 2026" in p.source_licence
    assert FAKE_KEY not in repr(p)
    assert FAKE_KEY not in caplog.text
    assert timer.sleeps == [1.0, 1.0]


def test_date_selects_historical_version():
    fetch = FakeFetch(_routes())
    adapter = NzLegislationAdapter(
        ["act-2013-069"],
        date="2020-06-01",
        api_key=FAKE_KEY,
        client=client(fetch),
        clock=fixed_clock(2026, 12, 25),
    )
    list(adapter.provisions())
    urls = [u for u, _ in fetch.calls]
    assert f"{API}/v0/versions/v-2020-01-01/xml" in urls


def test_waf_challenge_stops_immediately_without_retry():
    fetch = FakeFetch(
        {
            f"{API}/v0/works/act-2013-069": HttpResponse(
                202, b"", {"x-amzn-waf-action": "challenge"}, ""
            )
        }
    )
    adapter = NzLegislationAdapter(
        ["act-2013-069"],
        api_key=FAKE_KEY,
        client=client(fetch),
        clock=fixed_clock(2026, 12, 25),
    )
    with pytest.raises(SourceError, match="WAF challenge"):
        list(adapter.provisions())
    assert len(fetch.calls) == 1


def test_backoff_on_429_respects_retry_after(caplog):
    caplog.set_level(logging.DEBUG)
    routes = _routes()
    routes[f"{API}/v0/works/act-2013-069"] = [
        HttpResponse(429, b"too many requests", {"Retry-After": "3"}, ""),
        HttpResponse(200, (FIX / "work.json").read_bytes(), {}, ""),
    ]
    fetch = FakeFetch(routes)
    timer = FakeTime()
    adapter = NzLegislationAdapter(
        ["act-2013-069"],
        api_key=FAKE_KEY,
        client=client(fetch, timer),
        clock=fixed_clock(2026, 12, 25),
    )
    provs = list(adapter.provisions())
    assert len(provs) == 1
    assert 3.0 in timer.sleeps
    assert FAKE_KEY not in caplog.text
