"""Intraday history derived from Oura payloads: hourly series and calendar events."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from custom_components.oura.history import build_history

UTC = timezone.utc
CET = timezone(timedelta(hours=1))


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _series(history, name):
    return next(s for s in [*history.means, *history.sums] if s.series == name)


def _events(history, kind):
    return [e for e in history.events if e.kind == kind]


def _battery(*samples, coverage="2026-12-17T00:00:00+01:00"):
    return {
        "ring_battery_level": {
            "coverage_start": _at(coverage),
            "data": [
                {"timestamp": ts, "charging": c, "in_charger": i, "level": level}
                for ts, c, i, level in samples
            ],
        }
    }


CHARGE_WITH_FLICKER = [
    ("2026-12-17T07:40:00.000Z", False, False, 51),
    ("2026-12-17T08:05:10.000Z", True, False, 50),
    ("2026-12-17T08:05:20.000Z", False, False, 50),
    ("2026-12-17T08:05:21.000Z", True, False, 50),
    ("2026-12-17T08:06:30.000Z", True, True, 51),
    ("2026-12-17T08:07:30.000Z", True, True, 53),
    ("2026-12-17T08:12:00.000Z", True, True, 60),
    ("2026-12-17T08:20:00.000Z", True, True, 70),
    ("2026-12-17T08:20:10.000Z", False, False, 70),
    ("2026-12-17T08:20:11.000Z", True, False, 70),
    ("2026-12-17T08:20:14.000Z", False, False, 70),
]
NOW = _at("2026-12-17T12:30:00+00:00")


def test_heart_rate_hourly_mean_min_max_for_finished_hours_from_coverage():
    data = {
        "heartrate": {
            "coverage_start": _at("2026-12-16T00:00:00+00:00"),
            "data": [
                {"timestamp": "2026-12-15T23:55:00.000Z", "bpm": 99},
                {"timestamp": "2026-12-16T06:01:00.000Z", "bpm": 60},
                {"timestamp": "2026-12-16T06:31:00.000Z", "bpm": 70},
                {"timestamp": "2026-12-16T06:59:59.000Z", "bpm": 56},
                {"timestamp": "2026-12-16T07:10:00.000Z", "bpm": 80},
                {"timestamp": "2026-12-16T09:10:00.000Z", "bpm": 90},
            ],
        }
    }

    heart_rate = _series(build_history(data, now=_at("2026-12-16T09:30:00+00:00")), "heart_rate")

    assert heart_rate.unit == "bpm"
    assert heart_rate.hours == {
        _at("2026-12-16T06:00:00+00:00"): (pytest.approx(62), 56, 70),
        _at("2026-12-16T07:00:00+00:00"): (80, 80, 80),
    }


def test_sleep_hrv_skips_nulls_and_stages_count_from_coverage_with_zero_hours():
    """A sleep that began before coverage counts from coverage on; an earlier import holds its event."""
    sleep = {
        "id": "s1",
        "type": "long_sleep",
        "day": "2026-12-17",
        "bedtime_start": "2026-12-16T23:45:00.000+01:00",
        "bedtime_end": "2026-12-17T00:25:00.000+01:00",
        "hrv": {"interval": 300.0, "timestamp": "2026-12-16T23:45:00.000+01:00",
                "items": [None, 40.0, 50.0, None, 20.0, 30.0, 10.0, None]},
        "sleep_phase_5_min": "44411342",
    }
    data = {"sleep_detail": {"coverage_start": _at("2026-12-17T00:00:00+01:00"), "data": [sleep]}}

    history = build_history(data, now=_at("2026-12-17T01:00:00+00:00"))

    assert _series(history, "sleep_hrv").hours == {
        _at("2026-12-16T23:00:00+00:00"): (pytest.approx(20), 10, 30),
    }
    assert _series(history, "deep_sleep").hours == {
        _at("2026-12-16T23:00:00+00:00"): 10,
        _at("2026-12-17T00:00:00+00:00"): 0,
    }
    assert _series(history, "rem_sleep").hours[_at("2026-12-16T23:00:00+00:00")] == 5
    assert _series(history, "awake").hours[_at("2026-12-16T23:00:00+00:00")] == 5
    assert _series(history, "light_sleep").hours[_at("2026-12-16T23:00:00+00:00")] == 5
    assert _events(history, "sleep") == []


def test_sleep_event_carries_exact_times():
    sleep = {
        "id": "sleep-1",
        "type": "long_sleep",
        "day": "2026-12-17",
        "bedtime_start": "2026-12-16T22:00:00.000+01:00",
        "bedtime_end": "2026-12-17T06:30:00.000+01:00",
        "sleep_phase_5_min": "4421",
        "total_sleep_duration": 27000,
        "deep_sleep_duration": 3000,
        "efficiency": 88,
    }
    data = {"sleep_detail": {"coverage_start": _at("2026-12-16T00:00:00+01:00"), "data": [sleep]}}

    [event] = _events(build_history(data, now=NOW), "sleep")

    assert (event.uid, event.start, event.end) == (
        "sleep-1",
        _at("2026-12-16T22:00:00+01:00"),
        _at("2026-12-17T06:30:00+01:00"),
    )
    assert event.summary == "Sleep"
    assert "Deep 50 min" in event.description


def test_met_counts_only_synced_minutes():
    """Oura pads met to 1440 items; only minutes inside the class_5_min slots are synced."""
    record = {
        "day": "2026-12-17",
        "timestamp": "2026-12-17T04:00:00.000+01:00",
        "met": {"interval": 60.0, "timestamp": "2026-12-17T04:00:00.000+01:00",
                "items": [2.0] * 60 + [4.0] * 30 + [0.9] * 1350},
        "class_5_min": "1" * 18,
    }
    data = {"activity": {"coverage_start": _at("2026-12-17T04:00:00+01:00"), "data": [record]}}

    met = _series(build_history(data, now=NOW), "met")

    assert met.hours == {
        _at("2026-12-17T03:00:00+00:00"): (2.0, 2.0, 2.0),
        _at("2026-12-17T04:00:00+00:00"): (4.0, 4.0, 4.0),
    }


def test_charging_session_spans_the_charging_flicker_to_the_charger_exit():
    history = build_history(_battery(*CHARGE_WITH_FLICKER), now=NOW)

    [event] = _events(history, "charging")
    assert (event.start, event.end) == (
        _at("2026-12-17T08:05:10+00:00"),
        _at("2026-12-17T08:20:10+00:00"),
    )
    assert event.description == "Battery 50 % to 70 %"
    charging = _series(history, "charging").hours
    assert charging[_at("2026-12-17T08:00:00+00:00")] == pytest.approx(15)
    assert charging[_at("2026-12-17T09:00:00+00:00")] == 0
    battery = _series(history, "ring_battery").hours
    assert battery[_at("2026-12-17T08:00:00+00:00")][1:] == (50, 70)


def test_charger_gaps_under_two_minutes_join_and_longer_gaps_split():
    history = build_history(
        _battery(
            ("2026-12-17T08:00:00Z", False, False, 40),
            ("2026-12-17T08:10:00Z", True, True, 41),
            ("2026-12-17T08:20:00Z", False, False, 50),
            ("2026-12-17T08:21:00Z", True, True, 51),
            ("2026-12-17T08:30:00Z", False, False, 60),
            ("2026-12-17T08:40:00Z", True, True, 61),
            ("2026-12-17T08:50:00Z", False, False, 70),
        ),
        now=NOW,
    )

    assert [(e.start, e.end) for e in _events(history, "charging")] == [
        (_at("2026-12-17T08:10:00+00:00"), _at("2026-12-17T08:30:00+00:00")),
        (_at("2026-12-17T08:40:00+00:00"), _at("2026-12-17T08:50:00+00:00")),
    ]


def test_lone_charging_sample_without_charger_is_no_session():
    history = build_history(
        _battery(
            ("2026-12-16T15:20:00Z", False, False, 70),
            ("2026-12-16T15:30:00Z", True, False, 70),
            ("2026-12-16T15:30:10Z", False, False, 70),
            coverage="2026-12-16T00:00:00+01:00",
        ),
        now=NOW,
    )

    assert _events(history, "charging") == []


def test_charging_open_at_payload_start_counts_minutes_but_is_no_event():
    history = build_history(
        _battery(
            ("2026-12-17T00:10:00Z", True, True, 50),
            ("2026-12-17T00:40:00Z", False, False, 90),
            coverage="2026-12-17T00:00:00+00:00",
        ),
        now=NOW,
    )

    assert _events(history, "charging") == []
    assert _series(history, "charging").hours[_at("2026-12-17T00:00:00+00:00")] == 30


def test_still_in_charger_ends_at_last_sample():
    history = build_history(
        _battery(
            ("2026-12-17T10:00:00Z", False, False, 30),
            ("2026-12-17T10:20:00Z", True, True, 31),
            ("2026-12-17T10:50:00Z", True, True, 60),
        ),
        now=NOW,
    )

    [event] = _events(history, "charging")
    assert event.end == _at("2026-12-17T10:50:00+00:00")


def _activity_day(day: str, slots: str) -> dict:
    return {"day": day, "timestamp": f"{day}T04:00:00.000+01:00", "class_5_min": slots,
            "met": {"interval": 60.0, "timestamp": f"{day}T04:00:00.000+01:00", "items": []}}


def test_ring_off_runs_cross_days_and_need_ten_minutes():
    """A run open at coverage start counts minutes but is no event; a lone slot is under 10 minutes."""
    day1 = "0" * 3 + "1" * 280 + "0" + "1" * 2 + "00"
    day2 = "000" + "1" * 10 + "0" + "1" * 5
    data = {
        "activity": {
            "coverage_start": _at("2026-12-15T04:00:00+01:00"),
            "data": [_activity_day("2026-12-16", day2), _activity_day("2026-12-15", day1)],
        }
    }

    history = build_history(data, now=_at("2026-12-17T00:00:00+00:00"))

    [event] = _events(history, "ring_off")
    assert (event.start, event.end) == (
        _at("2026-12-16T02:50:00+00:00"),
        _at("2026-12-16T03:15:00+00:00"),
    )
    non_wear = _series(history, "non_wear").hours
    assert non_wear[_at("2026-12-15T03:00:00+00:00")] == 15
    assert non_wear[_at("2026-12-16T02:00:00+00:00")] == 10
    assert non_wear[_at("2026-12-16T03:00:00+00:00")] == 15
    assert non_wear[_at("2026-12-15T12:00:00+00:00")] == 0


def test_records_become_events():
    coverage = _at("2026-12-17T00:00:00+01:00")
    data = {
        "workout": {"coverage_start": coverage, "data": [{
            "id": "w1", "activity": "walking", "calories": 120.4, "distance": 2500.0,
            "intensity": "moderate", "day": "2026-12-17",
            "start_datetime": "2026-12-17T17:00:00.000+01:00",
            "end_datetime": "2026-12-17T17:30:00.000+01:00"}]},
        "session": {"coverage_start": coverage, "data": [{
            "id": "m1", "type": "meditation", "day": "2026-12-17",
            "start_datetime": "2026-12-17T08:00:00+01:00",
            "end_datetime": "2026-12-17T08:10:00+01:00"}]},
        "rest_mode": {"coverage_start": coverage, "data": [{
            "id": "r1", "start_day": "2026-12-17",
            "start_time": "2026-12-17T01:00:00+01:00", "end_time": None}]},
        "enhanced_tag": {"coverage_start": coverage, "data": [{
            "id": "t1", "tag_type_code": "tag_generic_caffeine", "custom_name": None,
            "comment": "espresso", "day": "2026-12-17",
            "start_time": "2026-12-17T09:00:00+01:00", "end_time": None}]},
    }

    history = build_history(data, now=NOW)

    by_kind = {e.kind: e for e in history.events}
    assert (by_kind["workout"].summary, by_kind["workout"].start, by_kind["workout"].end) == (
        "Walking", _at("2026-12-17T17:00:00+01:00"), _at("2026-12-17T17:30:00+01:00"))
    assert "120 kcal" in by_kind["workout"].description
    assert by_kind["session"].summary == "Meditation"
    assert by_kind["rest_mode"].end == NOW
    assert by_kind["tag"].summary == "Caffeine"
    assert by_kind["tag"].description == "espresso"
    assert by_kind["tag"].end - by_kind["tag"].start == timedelta(minutes=1)
    assert history.event_coverage == {
        "workout": coverage, "session": coverage, "rest_mode": coverage, "tag": coverage,
    }


def test_endpoints_without_coverage_produce_nothing():
    data = {
        "heartrate": {"data": [{"timestamp": "2026-12-16T06:01:00Z", "bpm": 60}]},
        "sleep_detail": {},
        "ring_battery_level": {"coverage_start": _at("2026-12-17T00:00:00+01:00"), "data": []},
    }

    history = build_history(data, now=NOW)

    assert history.means == []
    assert [s.series for s in history.sums] == ["charging"]
    assert history.events == []
    assert history.event_coverage == {"charging": _at("2026-12-17T00:00:00+01:00")}
