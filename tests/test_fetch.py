"""Acceptance criterion 7, plus retry and read/write behavior. All offline: the requests network layer is replaced."""

import json
from types import SimpleNamespace

import pytest
import requests

import fetch_data

HEADERS = ["SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "GAME_ID", "FG_PCT", "PTS", "EXTRA_COLUMN"]
ROWS = [
    ["22021", 2, "Nikola Jokić", "0022100002", 0.333, 9, "b"],
    ["22021", 1, "Player One", "0022100001", None, 0, "a"],
]


def response(rows=ROWS):
    body = {"resultSets": [{"name": "LeagueGameLog", "headers": HEADERS, "rowSet": rows}]}
    return SimpleNamespace(url="fake", status_code=200, text=json.dumps(body))


@pytest.fixture
def network(monkeypatch, tmp_path):
    """Record every request and sleep. Replies are returned in order, then normal responses."""
    state = SimpleNamespace(calls=[], sleeps=[], replies=[])

    def fake_request(self, method, url, **kwargs):
        state.calls.append(dict(kwargs["params"]))
        reply = state.replies.pop(0) if state.replies else response()
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(requests.Session, "request", fake_request)
    monkeypatch.setattr(fetch_data.time, "sleep", state.sleeps.append)
    monkeypatch.setattr(fetch_data, "RAW_DIR", tmp_path / "raw")
    return state


def test_first_run_requests_each_season_once(network):
    fetch_data.main()
    assert [c["Season"] for c in network.calls] == fetch_data.SEASONS
    assert {c["PlayerOrTeam"] for c in network.calls} == {"P"}
    assert {c["SeasonType"] for c in network.calls} == {"Regular Season"}
    assert network.sleeps == [fetch_data.REQUEST_INTERVAL] * 4


def test_second_run_makes_no_requests(network, monkeypatch):
    fetch_data.main()
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in fetch_data.RAW_DIR.iterdir()}
    assert sorted(before) == [f"{s}.csv" for s in fetch_data.SEASONS]

    attempts = []

    def blocked(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("the second run made a network request")

    monkeypatch.setattr(requests.Session, "request", blocked)
    fetch_data.main()

    assert attempts == []
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in fetch_data.RAW_DIR.iterdir()}
    assert after == before


@pytest.mark.parametrize(
    "failure",
    [
        requests.ConnectionError("down"),
        SimpleNamespace(url="fake", status_code=500, text="<html>error</html>"),
        SimpleNamespace(url="fake", status_code=200, text="{}"),
        response(rows=[]),
    ],
    ids=["network", "not-json", "no-result-set", "no-rows"],
)
def test_failure_is_retried(network, failure):
    network.replies = [failure, failure]
    df = fetch_data.fetch_season("2021-22")
    assert len(df) == 2
    assert len(network.calls) == 3
    assert network.sleeps == [5, 10]


def test_exits_with_error_after_last_retry(network):
    network.replies = [requests.ConnectionError("down")] * 3
    with pytest.raises(SystemExit) as error:
        fetch_data.main()
    assert error.value.code not in (None, 0)
    assert "2021-22" in str(error.value.code)
    assert len(network.calls) == 3
    assert list(fetch_data.RAW_DIR.iterdir()) == []


def test_csv_keeps_columns_order_and_leading_zeros(network):
    fetch_data.main()
    df = fetch_data.load_season("2021-22")
    assert list(df.columns) == HEADERS
    assert list(df["GAME_ID"]) == ["0022100002", "0022100001"]
    assert list(df["SEASON_ID"]) == ["22021", "22021"]
    assert df["PLAYER_NAME"][0] == "Nikola Jokić"
    assert df["FG_PCT"].isna().tolist() == [False, True]
