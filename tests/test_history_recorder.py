"""Intraday history written to a real recorder and read back through the calendar."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from homeassistant import bootstrap, config_entries, loader
from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import statistics_during_period
from homeassistant.components.recorder.tasks import SynchronizeTask
from homeassistant.core import HomeAssistant
from homeassistant.helpers import recorder as recorder_helper
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util

from custom_components.oura.calendar import OuraHistoryCalendar
from custom_components.oura.history import OuraEventStore, async_import_history

UTC = timezone.utc
ENTRY = MagicMock(entry_id="01JZ8Q2K4V6X9C3B5N7M1P0R2T")
PREFIX = "oura:01jz8q2k4v6x9c3b5n7m1p0r2t_"


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text)


@pytest.fixture
async def hass(tmp_path):
    hass = HomeAssistant(str(tmp_path))
    await hass.config.async_set_time_zone("UTC")
    hass.config_entries = config_entries.ConfigEntries(hass, {})
    loader.async_setup(hass)
    assert await bootstrap.async_load_base_functionality(hass)
    recorder_helper.async_initialize_recorder(hass)
    assert await async_setup_component(
        hass, "recorder", {"recorder": {"db_url": f"sqlite:///{tmp_path}/test.db", "commit_interval": 0}}
    )
    await hass.async_start()
    await hass.async_block_till_done()
    yield hass
    await hass.async_stop(force=True)


async def _import(hass, data: dict, now: str, store: OuraEventStore) -> None:
    """Import and wait for the commit; async_block_till_done returns while the last task still commits."""
    with patch("custom_components.oura.history.dt_util", new=SimpleNamespace(utcnow=lambda: _at(now))):
        await async_import_history(hass, ENTRY, data, store)
    written = hass.loop.create_future()
    get_instance(hass).queue_task(SynchronizeTask(written))
    await written


async def _rows(hass, series: str, types: set[str]) -> dict[datetime, dict]:
    sid = PREFIX + series
    stats = await get_instance(hass).async_add_executor_job(
        statistics_during_period, hass, _at("2026-12-01T00:00:00+00:00"), None, {sid}, "hour", None, types
    )
    return {dt_util.utc_from_timestamp(row["start"]): row for row in stats.get(sid, [])}


@pytest.mark.anyio
async def test_heart_rate_hours_become_mean_min_max_statistics(hass):
    store = OuraEventStore(hass, ENTRY.entry_id)
    data = {"heartrate": {"coverage_start": _at("2026-12-16T00:00:00+00:00"), "data": [
        {"timestamp": "2026-12-16T06:01:00.000Z", "bpm": 60},
        {"timestamp": "2026-12-16T06:31:00.000Z", "bpm": 71},
        {"timestamp": "2026-12-16T07:10:00.000Z", "bpm": 80},
    ]}}

    await _import(hass, data, "2026-12-16T09:00:00+00:00", store)

    rows = await _rows(hass, "heart_rate", {"mean", "min", "max"})
    assert {start: (r["mean"], r["min"], r["max"]) for start, r in rows.items()} == {
        _at("2026-12-16T06:00:00+00:00"): (pytest.approx(65.5), 60, 71),
        _at("2026-12-16T07:00:00+00:00"): (80, 80, 80),
    }


def _sleep(phases: str) -> dict:
    return {"id": "s1", "type": "long_sleep", "day": "2026-12-17",
            "bedtime_start": "2026-12-16T23:00:00+00:00",
            "bedtime_end": "2026-12-17T03:00:00+00:00",
            "sleep_phase_5_min": phases}


@pytest.mark.anyio
async def test_overlapping_imports_keep_one_sum_chain_through_a_corrected_hour(hass):
    """Oura re-analyses the night and the 01:00 hour loses its deep sleep."""
    store = OuraEventStore(hass, ENTRY.entry_id)
    first = "1" * 12 + "1" * 6 + "2" * 6 + "1" * 6 + "2" * 6 + "2" * 12
    await _import(hass, {"sleep_detail": {"coverage_start": _at("2026-12-16T00:00:00+00:00"),
                                          "data": [_sleep(first)]}}, "2026-12-17T04:00:00+00:00", store)
    corrected = "1" * 12 + "1" * 6 + "2" * 6 + "2" * 12 + "2" * 12
    await _import(hass, {"sleep_detail": {"coverage_start": _at("2026-12-17T00:00:00+00:00"),
                                          "data": [_sleep(corrected)]}}, "2026-12-17T05:00:00+00:00", store)

    rows = await _rows(hass, "deep_sleep", {"state", "sum"})
    tail = {start: (r["state"], r["sum"]) for start, r in rows.items() if start >= _at("2026-12-16T22:00:00+00:00")}
    assert tail == {
        _at("2026-12-16T22:00:00+00:00"): (0, 0),
        _at("2026-12-16T23:00:00+00:00"): (60, 60),
        _at("2026-12-17T00:00:00+00:00"): (30, 90),
        _at("2026-12-17T01:00:00+00:00"): (0, 90),
        _at("2026-12-17T02:00:00+00:00"): (0, 90),
        _at("2026-12-17T03:00:00+00:00"): (0, 90),
        _at("2026-12-17T04:00:00+00:00"): (0, 90),
    }
    assert len(rows) == 29


def _battery(*samples) -> dict:
    return {"ring_battery_level": {"coverage_start": _at("2026-12-17T00:00:00+00:00"), "data": [
        {"timestamp": ts, "charging": on, "in_charger": on, "level": level} for ts, on, level in samples
    ]}}


@pytest.mark.anyio
async def test_reimport_with_more_samples_merges_charging_events(hass):
    """A late upload fills the gap between two charges: the ring went straight back into the charger."""
    store = OuraEventStore(hass, ENTRY.entry_id)
    calendar = OuraHistoryCalendar(SimpleNamespace(entry=ENTRY, events=store))
    early = [
        ("2026-12-17T08:00:00Z", False, 40),
        ("2026-12-17T08:10:00Z", True, 41),
        ("2026-12-17T08:20:00Z", False, 50),
        ("2026-12-17T08:25:00Z", True, 52),
        ("2026-12-17T08:30:00Z", False, 60),
    ]
    await _import(hass, _battery(*early), "2026-12-17T10:00:00+00:00", store)
    window = (_at("2026-12-17T08:00:00+00:00"), _at("2026-12-17T09:00:00+00:00"))
    assert len(await calendar.async_get_events(hass, *window)) == 2

    await _import(hass, _battery(*early, ("2026-12-17T08:21:00Z", True, 51)), "2026-12-17T10:00:00+00:00", store)

    events = await calendar.async_get_events(hass, *window)
    assert [(e.start, e.end, e.summary) for e in events] == [
        (_at("2026-12-17T08:10:00+00:00"), _at("2026-12-17T08:30:00+00:00"), "Charging"),
    ]
    charging = await _rows(hass, "charging", {"state"})
    assert charging[_at("2026-12-17T08:00:00+00:00")]["state"] == 20

    restarted = OuraEventStore(hass, ENTRY.entry_id)
    await restarted.async_load()
    assert restarted.events(*window) == store.events(*window)
