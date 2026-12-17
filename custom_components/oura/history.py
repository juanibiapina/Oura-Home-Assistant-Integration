"""Oura intraday history: hourly external statistics and calendar events."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import (
    StatisticData,
    StatisticMeanType,
    StatisticMetaData,
    async_add_external_statistics,
    statistics_during_period,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import PERCENTAGE, UnitOfTime
from homeassistant.core import CALLBACK_TYPE, CoreState, HomeAssistant, callback
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import DOMAIN
from .statistics import _get_baseline_sum, _get_unit_class

HOUR = timedelta(hours=1)
SLOT = timedelta(minutes=5)
CHARGER_GAP = timedelta(minutes=2)
MIN_RING_OFF_SLOTS = 2
STORAGE_VERSION = 1

MEAN_SERIES: dict[str, tuple[str, str | None]] = {
    "heart_rate": ("Oura Heart Rate", "bpm"),
    "sleep_hrv": ("Oura Sleep HRV", "ms"),
    "met": ("Oura MET", "MET"),
    "ring_battery": ("Oura Ring Battery", PERCENTAGE),
}
SUM_SERIES: dict[str, str] = {
    "deep_sleep": "Oura Deep Sleep",
    "light_sleep": "Oura Light Sleep",
    "rem_sleep": "Oura REM Sleep",
    "awake": "Oura Awake",
    "charging": "Oura Charging",
    "non_wear": "Oura Non-Wear",
}
SLEEP_PHASES = {"1": "deep_sleep", "2": "light_sleep", "3": "rem_sleep", "4": "awake"}
SLEEP_SUMMARIES = {"long_sleep": "Sleep", "sleep": "Sleep", "late_nap": "Nap", "rest": "Rest"}


@dataclass(frozen=True)
class HourlyMean:
    series: str
    unit: str | None
    coverage_start: datetime
    hours: dict[datetime, tuple[float, float, float]]


@dataclass(frozen=True)
class HourlySum:
    series: str
    coverage_start: datetime
    hours: dict[datetime, float]


@dataclass(frozen=True)
class OuraEvent:
    uid: str
    kind: str
    start: datetime
    end: datetime
    summary: str
    description: str


@dataclass(frozen=True)
class OuraHistory:
    means: list[HourlyMean]
    sums: list[HourlySum]
    events: list[OuraEvent]
    event_coverage: dict[str, datetime]


def _statistic_id(entry_id: str, series: str) -> str:
    """Return the external statistic id of a series for a config entry."""
    return f"{DOMAIN}:{entry_id.lower()}_{series}"


def _parse(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _hour(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def _covered_hours(coverage_start: datetime, now: datetime) -> list[datetime]:
    """Whole UTC hours starting at or after coverage start that ended by ``now``."""
    hour = _hour(coverage_start)
    if hour < coverage_start:
        hour += HOUR
    hours = []
    while hour + HOUR <= now:
        hours.append(hour)
        hour += HOUR
    return hours


def _series_points(
    records: Iterable[dict[str, Any]], key: str
) -> Iterable[tuple[datetime, Any]]:
    """Yield (time, item) for Oura time series ``{timestamp, interval, items}``."""
    for record in records:
        series = record.get(key) or {}
        start = _parse(series.get("timestamp"))
        interval = series.get("interval")
        if start is None or not interval:
            continue
        for index, item in enumerate(series.get("items") or []):
            yield start + timedelta(seconds=interval * index), item


def _mean(
    series: str,
    coverage_start: datetime,
    now: datetime,
    points: Iterable[tuple[datetime, Any]],
) -> HourlyMean:
    covered = set(_covered_hours(coverage_start, now))
    buckets: dict[datetime, list[float]] = {}
    for moment, value in points:
        if value is None or moment < coverage_start:
            continue
        if (hour := _hour(moment)) in covered:
            buckets.setdefault(hour, []).append(float(value))
    return HourlyMean(
        series=series,
        unit=MEAN_SERIES[series][1],
        coverage_start=coverage_start,
        hours={
            hour: (sum(values) / len(values), min(values), max(values))
            for hour, values in sorted(buckets.items())
        },
    )


def _overlap_minutes(
    coverage_start: datetime, now: datetime, periods: Iterable[tuple[datetime, datetime]]
) -> dict[datetime, float]:
    hours = {hour: 0.0 for hour in _covered_hours(coverage_start, now)}
    for start, end in periods:
        hour = _hour(start)
        while hour < end:
            if hour in hours:
                overlap = min(end, hour + HOUR) - max(start, hour)
                hours[hour] += overlap.total_seconds() / 60
            hour += HOUR
    return hours


def _duration(seconds: Any) -> str:
    minutes = round((seconds or 0) / 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def _title(code: str) -> str:
    return code.replace("_", " ").strip().capitalize()


def _describe_sleep(record: dict[str, Any]) -> str:
    lines = [
        f"Total sleep {_duration(record.get('total_sleep_duration'))}",
        f"Deep {_duration(record.get('deep_sleep_duration'))}",
        f"REM {_duration(record.get('rem_sleep_duration'))}",
        f"Light {_duration(record.get('light_sleep_duration'))}",
        f"Awake {_duration(record.get('awake_time'))}",
    ]
    if (efficiency := record.get("efficiency")) is not None:
        lines.append(f"Efficiency {efficiency} %")
    if (heart_rate := record.get("average_heart_rate")) is not None:
        lines.append(f"Average heart rate {heart_rate:g} bpm")
    if (hrv := record.get("average_hrv")) is not None:
        lines.append(f"Average HRV {hrv:g} ms")
    if (readiness := (record.get("readiness") or {}).get("score")) is not None:
        lines.append(f"Readiness {readiness}")
    return "\n".join(lines)


def _sleep(data: dict[str, Any], now: datetime, history: OuraHistory) -> None:
    coverage = data.get("coverage_start")
    if coverage is None:
        return
    records = [r for r in data.get("data") or [] if r.get("type") != "deleted"]
    history.means.append(_mean("sleep_hrv", coverage, now, _series_points(records, "hrv")))

    stages = {series: dict.fromkeys(_covered_hours(coverage, now), 0.0) for series in SLEEP_PHASES.values()}
    for record in records:
        start = _parse(record.get("bedtime_start"))
        if start is None:
            continue
        for index, phase in enumerate(record.get("sleep_phase_5_min") or ""):
            moment = start + SLOT * index
            series = SLEEP_PHASES.get(phase)
            if series and moment >= coverage and (hour := _hour(moment)) in stages[series]:
                stages[series][hour] += 5
        end = _parse(record.get("bedtime_end"))
        if end is None or start < coverage:
            continue
        history.events.append(OuraEvent(
            uid=str(record.get("id") or f"sleep:{start.astimezone(UTC).isoformat()}"),
            kind="sleep",
            start=start,
            end=end,
            summary=SLEEP_SUMMARIES.get(record.get("type"), "Sleep"),
            description=_describe_sleep(record),
        ))
    history.event_coverage["sleep"] = coverage
    for series, hours in stages.items():
        history.sums.append(HourlySum(series, coverage, hours))


def _runs(
    samples: list[dict[str, Any]], times: list[datetime], on: Callable[[dict[str, Any]], bool]
) -> list[tuple[int, int, int | None]]:
    """Runs of ``on`` samples joined across off stretches shorter than CHARGER_GAP.

    Returns (first on index, last on index, index of the first off sample after it).
    """
    runs: list[tuple[int, int, int | None]] = []
    first = last = off = None
    for index, sample in enumerate(samples):
        if on(sample):
            if first is not None and off is not None and times[index] - times[off] >= CHARGER_GAP:
                runs.append((first, last, off))
                first = None
            if first is None:
                first = index
            last, off = index, None
        elif first is not None and off is None:
            off = index
    if first is not None:
        runs.append((first, last, off))
    return runs


def _battery(data: dict[str, Any], now: datetime, history: OuraHistory) -> None:
    coverage = data.get("coverage_start")
    if coverage is None:
        return
    pairs = sorted(
        ((moment, sample) for sample in data.get("data") or [] if (moment := _parse(sample.get("timestamp")))),
        key=lambda pair: pair[0],
    )
    times = [moment for moment, _ in pairs]
    samples = [sample for _, sample in pairs]
    history.means.append(_mean(
        "ring_battery", coverage, now, ((moment, s.get("level")) for moment, s in pairs)
    ))

    lead_ins = _runs(samples, times, lambda s: bool(s.get("charging") or s.get("in_charger")))
    periods = []
    previous_end = -1
    for first, last, off in _runs(samples, times, lambda s: bool(s.get("in_charger"))):
        enclosing = next(run for run in lead_ins if run[0] <= first <= run[1])
        start = next(
            index
            for index in range(max(enclosing[0], previous_end + 1), first + 1)
            if samples[index].get("charging") or samples[index].get("in_charger")
        )
        end = off if off is not None else last
        previous_end = end
        periods.append((times[start], times[end]))
        if start == 0 or times[start] < coverage:
            continue
        history.events.append(OuraEvent(
            uid=f"charging:{times[start].astimezone(UTC).isoformat()}",
            kind="charging",
            start=times[start],
            end=times[end],
            summary="Charging",
            description=f"Battery {samples[start].get('level')} % to {samples[end].get('level')} %",
        ))
    history.event_coverage["charging"] = coverage
    history.sums.append(HourlySum("charging", coverage, _overlap_minutes(coverage, now, periods)))


def _activity(data: dict[str, Any], now: datetime, history: OuraHistory) -> None:
    coverage = data.get("coverage_start")
    if coverage is None:
        return
    slots: list[tuple[datetime, str]] = []
    met_points: list[tuple[datetime, Any]] = []
    for record in data.get("data") or []:
        start = _parse(record.get("timestamp"))
        classes = record.get("class_5_min") or ""
        if start is None:
            continue
        synced_until = start + SLOT * len(classes)
        slots.extend((start + SLOT * index, value) for index, value in enumerate(classes))
        met_points.extend(
            (moment, value)
            for moment, value in _series_points([record], "met")
            if moment < synced_until
        )
    history.means.append(_mean("met", coverage, now, met_points))

    slots.sort(key=lambda slot: slot[0])
    periods = []
    run_start = previous = None
    run_length = 0
    first_slot = slots[0][0] if slots else None
    for moment, value in [*slots, (None, None)]:
        contiguous = previous is not None and moment == previous + SLOT
        if run_start is not None and (value != "0" or not contiguous):
            if run_length >= MIN_RING_OFF_SLOTS:
                end = previous + SLOT
                periods.append((run_start, end))
                if run_start != first_slot and run_start >= coverage:
                    history.events.append(OuraEvent(
                        uid=f"ring_off:{run_start.astimezone(UTC).isoformat()}",
                        kind="ring_off",
                        start=run_start,
                        end=end,
                        summary="Ring off",
                        description=f"Not worn for {_duration((end - run_start).total_seconds())}",
                    ))
            run_start, run_length = None, 0
        if value == "0":
            if run_start is None:
                run_start = moment
            run_length += 1
        previous = moment
    history.event_coverage["ring_off"] = coverage
    history.sums.append(HourlySum("non_wear", coverage, _overlap_minutes(coverage, now, periods)))


def _records(
    data: dict[str, Any],
    now: datetime,
    history: OuraHistory,
    kind: str,
    start_key: str,
    end_key: str,
    describe: Callable[[dict[str, Any]], tuple[str, str]],
    instant: timedelta | None = None,
) -> None:
    coverage = data.get("coverage_start")
    if coverage is None:
        return
    history.event_coverage[kind] = coverage
    for record in data.get("data") or []:
        start = _parse(record.get(start_key))
        if start is None or start < coverage:
            continue
        end = _parse(record.get(end_key)) or (start + instant if instant else now)
        summary, description = describe(record)
        history.events.append(OuraEvent(
            uid=str(record.get("id") or f"{kind}:{start.astimezone(UTC).isoformat()}"),
            kind=kind,
            start=start,
            end=max(end, start),
            summary=summary,
            description=description,
        ))


def _describe_workout(record: dict[str, Any]) -> tuple[str, str]:
    parts = []
    if record.get("label"):
        parts.append(str(record["label"]))
    if (intensity := record.get("intensity")) is not None:
        parts.append(f"Intensity {intensity}")
    if (calories := record.get("calories")) is not None:
        parts.append(f"{round(calories)} kcal")
    if (distance := record.get("distance")) is not None:
        parts.append(f"{round(distance)} m")
    return _title(record.get("activity") or "workout"), "\n".join(parts)


def _describe_session(record: dict[str, Any]) -> tuple[str, str]:
    mood = record.get("mood")
    return _title(record.get("type") or "session"), f"Mood {mood}" if mood else ""


def _describe_tag(record: dict[str, Any]) -> tuple[str, str]:
    code = (record.get("tag_type_code") or "tag").removeprefix("tag_generic_").removeprefix("tag_")
    return record.get("custom_name") or _title(code), record.get("comment") or ""


def build_history(data: dict[str, Any], now: datetime) -> OuraHistory:
    """Derive hourly series and events from fetched Oura payloads.

    Each endpoint payload carries the ``coverage_start`` its query guarantees;
    only hours and events from there up to the last hour that ended are emitted.
    """
    history = OuraHistory(means=[], sums=[], events=[], event_coverage={})
    heart_rate = data.get("heartrate") or {}
    if (coverage := heart_rate.get("coverage_start")) is not None:
        history.means.append(_mean(
            "heart_rate", coverage, now,
            ((moment, s.get("bpm")) for s in heart_rate.get("data") or [] if (moment := _parse(s.get("timestamp")))),
        ))
    _sleep(data.get("sleep_detail") or {}, now, history)
    _activity(data.get("activity") or {}, now, history)
    _battery(data.get("ring_battery_level") or {}, now, history)
    _records(data.get("workout") or {}, now, history, "workout", "start_datetime", "end_datetime", _describe_workout)
    _records(data.get("session") or {}, now, history, "session", "start_datetime", "end_datetime", _describe_session)
    _records(
        data.get("rest_mode") or {}, now, history, "rest_mode", "start_time", "end_time",
        lambda _record: ("Rest mode", ""),
    )
    _records(
        data.get("enhanced_tag") or {}, now, history, "tag", "start_time", "end_time",
        _describe_tag, instant=timedelta(minutes=1),
    )
    return replace(history, means=[mean for mean in history.means if mean.hours])


def _storage_key(entry_id: str) -> str:
    return f"{DOMAIN}.events.{entry_id}"


async def async_remove_store(hass: HomeAssistant, entry_id: str) -> None:
    """Delete the event store of a removed entry."""
    await Store(hass, STORAGE_VERSION, _storage_key(entry_id)).async_remove()


class OuraEventStore:
    """Calendar events derived from Oura data, kept across restarts."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        self._store: Store[dict[str, Any]] = Store(hass, STORAGE_VERSION, _storage_key(entry_id))
        self._events: dict[str, OuraEvent] = {}
        self._listeners: list[CALLBACK_TYPE] = []

    async def async_load(self) -> None:
        stored = await self._store.async_load() or {}
        self._events = {
            uid: OuraEvent(
                **{**event, "start": datetime.fromisoformat(event["start"]), "end": datetime.fromisoformat(event["end"])}
            )
            for uid, event in stored.get("events", {}).items()
        }

    def events(self, start: datetime, end: datetime) -> list[OuraEvent]:
        """Events overlapping [start, end), by start time."""
        return sorted(
            (e for e in self._events.values() if e.start < end and e.end > start),
            key=lambda e: e.start,
        )

    def current_or_next(self, now: datetime) -> OuraEvent | None:
        upcoming = [e for e in self._events.values() if e.end > now]
        return min(upcoming, key=lambda e: e.start, default=None)

    @callback
    def async_add_listener(self, listener: CALLBACK_TYPE) -> CALLBACK_TYPE:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener)

    async def async_merge(self, events: list[OuraEvent], coverage: dict[str, datetime]) -> None:
        """Upsert ``events`` and drop stored ones of a covered kind the fresh data no longer has."""
        fresh = {event.uid: event for event in events}
        merged = {
            uid: event
            for uid, event in self._events.items()
            if uid in fresh or event.kind not in coverage or event.start < coverage[event.kind]
        }
        merged.update(fresh)
        if merged == self._events:
            return
        self._events = merged
        await self._store.async_save({
            "events": {
                uid: {**asdict(event), "start": event.start.isoformat(), "end": event.end.isoformat()}
                for uid, event in merged.items()
            }
        })
        for listener in list(self._listeners):
            listener()


async def _async_baseline(hass: HomeAssistant, sid: str, before: datetime) -> float:
    """Cumulative sum stored right before ``before``; zero-filled hours keep it within a day."""
    rows = (await get_instance(hass).async_add_executor_job(
        statistics_during_period, hass, before - timedelta(days=1), before, {sid}, "hour", None, {"sum"}
    )).get(sid)
    if rows and rows[-1].get("sum") is not None:
        return float(rows[-1]["sum"])
    return await _get_baseline_sum(hass, sid, before)


async def async_import_history(
    hass: HomeAssistant, entry: ConfigEntry, data: dict[str, Any], events: OuraEventStore
) -> None:
    """Write every intraday series and event in ``data``, from each endpoint's coverage start on."""
    history = build_history(data, dt_util.utcnow())
    if not (history.means or history.sums or history.event_coverage):
        return

    if history.sums and hass.state is CoreState.running:
        await get_instance(hass).async_block_till_done()

    for mean in history.means:
        async_add_external_statistics(
            hass,
            StatisticMetaData(
                has_mean=True,
                has_sum=False,
                mean_type=StatisticMeanType.ARITHMETIC,
                name=MEAN_SERIES[mean.series][0],
                source=DOMAIN,
                statistic_id=_statistic_id(entry.entry_id, mean.series),
                unit_class=_get_unit_class(mean.unit),
                unit_of_measurement=mean.unit,
            ),
            [
                StatisticData(start=hour, mean=avg, min=low, max=high)
                for hour, (avg, low, high) in mean.hours.items()
            ],
        )

    for series in history.sums:
        if not series.hours:
            continue
        sid = _statistic_id(entry.entry_id, series.series)
        hours = sorted(series.hours.items())
        running = await _async_baseline(hass, sid, hours[0][0])
        rows = []
        for hour, minutes in hours:
            running += minutes
            rows.append(StatisticData(start=hour, state=minutes, sum=running))
        async_add_external_statistics(
            hass,
            StatisticMetaData(
                has_mean=False,
                has_sum=True,
                mean_type=StatisticMeanType.NONE,
                name=SUM_SERIES[series.series],
                source=DOMAIN,
                statistic_id=sid,
                unit_class=_get_unit_class(UnitOfTime.MINUTES),
                unit_of_measurement=UnitOfTime.MINUTES,
            ),
            rows,
        )

    await events.async_merge(history.events, history.event_coverage)
