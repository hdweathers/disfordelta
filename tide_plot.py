#!/usr/bin/env python3
"""Plot NOAA tide predictions with daylight and night shading.

Inputs are a latitude/longitude and a local date range. Tide predictions come
from the nearest NOAA CO-OPS station that publishes them. Sunrise and sunset
come from the Sunrise-Sunset API for the requested coordinates. Every time on
the plot and in the printed summary is local to that location and uses a
24-hour clock.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from timezonefinder import TimezoneFinder

# Spyder: edit these values, then run this file. Command-line arguments override them.
SPYDER_LAT = 32.7157
SPYDER_LON = -117.1611
SPYDER_START = "2026-12-16"
SPYDER_END = "2026-12-18"
SPYDER_UNITS = "english"  # english = feet, metric = meters
SPYDER_OUTPUT = "tide_plot.png"

NOAA_STATIONS_URL = (
    "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json"
    "?type=tidepredictions"
)
NOAA_PREDICTIONS_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
SUNRISE_SUNSET_URL = "https://api.sunrise-sunset.org/json"
USER_AGENT = "tide-daylight-plot/1.0 (python; NOAA CO-OPS predictions)"
# The sunrise service allows 5 requests per second. Stay under that and reuse
# earlier answers so a second Spyder run does not get rate limited.
SUN_REQUEST_INTERVAL = 0.25
SUN_CACHE_PATH = Path(__file__).with_name(".sun_cache.json")
_sun_lock = Lock()
_sun_last_request = 0.0
_sun_cache: dict[str, dict] | None = None
EARTH_RADIUS_KM = 6371.0088
# NOAA caps one predictions request. Stay inside those caps when chunking.
INTERVAL_LIMITS = {
    "6": timedelta(days=28),
    "h": timedelta(days=360),
    "hilo": timedelta(days=360),
}
DAY_COLOR = "#F6D98A"
NIGHT_COLOR = "#1C2B4A"
TIDE_EDGE = "#0E3A5D"


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    state: str
    lat: float
    lon: float
    station_type: str  # "R" harmonic reference, "S" subordinate
    reference_id: str
    distance_km: float


@dataclass(frozen=True)
class TidePoint:
    time: datetime  # timezone-aware, location local time
    height: float


@dataclass(frozen=True)
class SunDay:
    day: date
    sunrise: datetime | None
    sunset: datetime | None
    condition: str  # "daylight", "polar_day", or "polar_night"


@dataclass(frozen=True)
class Span:
    start: datetime
    end: datetime
    kind: str  # "day" or "night"


class TidePlotError(RuntimeError):
    """Raised when inputs or remote data cannot produce a plot."""


def fetch_json(url: str, timeout: float = 45.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise TidePlotError(f"Request failed ({exc.code}) for {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise TidePlotError(f"Could not reach {url}: {exc.reason}") from exc
    try:
        data = json.loads(payload.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise TidePlotError(f"Response from {url} was not JSON") from exc
    if not isinstance(data, dict):
        raise TidePlotError(f"Unexpected response from {url}")
    return data


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def location_timezone(lat: float, lon: float) -> ZoneInfo:
    name = TimezoneFinder().timezone_at(lat=lat, lng=lon)
    if not name:
        name = TimezoneFinder().certain_timezone_at(lat=lat, lng=lon)
    if not name:
        # Open ocean and a few polar cells have no polygon. Use the nautical
        # offset so the clock still follows longitude. Etc/GMT signs are
        # inverted: Etc/GMT-8 means UTC+8.
        offset_hours = max(-12, min(14, int(round(lon / 15.0))))
        if offset_hours > 0:
            name = f"Etc/GMT-{offset_hours}"
        elif offset_hours < 0:
            name = f"Etc/GMT+{abs(offset_hours)}"
        else:
            name = "UTC"
    try:
        return ZoneInfo(name)
    except Exception as exc:
        raise TidePlotError(f"Unknown timezone {name!r} for {lat}, {lon}") from exc


def parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise TidePlotError(f"Dates must be YYYY-MM-DD, got {value!r}") from exc


def local_midnight(day: date, tz: ZoneInfo) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=tz)


def load_stations() -> list[dict]:
    data = fetch_json(NOAA_STATIONS_URL)
    stations = data.get("stations")
    if not stations:
        raise TidePlotError("NOAA returned no tide-prediction stations")
    return stations


def nearest_stations(lat: float, lon: float, stations: Sequence[dict], limit: int = 12) -> list[Station]:
    ranked: list[Station] = []
    for raw in stations:
        try:
            station_lat = float(raw["lat"])
            station_lon = float(raw["lng"])
        except (KeyError, TypeError, ValueError):
            continue
        ranked.append(
            Station(
                station_id=str(raw.get("id", "")),
                name=str(raw.get("name", "Unknown")),
                state=str(raw.get("state") or ""),
                lat=station_lat,
                lon=station_lon,
                station_type=str(raw.get("type") or ""),
                reference_id=str(raw.get("reference_id") or ""),
                distance_km=haversine_km(lat, lon, station_lat, station_lon),
            )
        )
    ranked.sort(key=lambda station: station.distance_km)
    if not ranked:
        raise TidePlotError("No usable NOAA tide-prediction stations were found")
    return ranked[:limit]


def _noaa_time(moment: datetime) -> str:
    utc = moment.astimezone(timezone.utc)
    return utc.strftime("%Y%m%d %H:%M")


def _parse_noaa_gmt(stamp: str, tz: ZoneInfo) -> datetime:
    naive = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    return naive.replace(tzinfo=timezone.utc).astimezone(tz)


def fetch_predictions(
    station_id: str,
    start_utc: datetime,
    end_utc: datetime,
    interval: str,
    tz: ZoneInfo,
    units: str,
) -> list[TidePoint]:
    if interval not in INTERVAL_LIMITS:
        raise TidePlotError(f"Unsupported prediction interval {interval!r}")
    points: list[TidePoint] = []
    cursor = start_utc
    limit = INTERVAL_LIMITS[interval]
    while cursor < end_utc:
        chunk_end = min(cursor + limit, end_utc)
        query = urllib.parse.urlencode(
            {
                "product": "predictions",
                "application": "tide_daylight_plot",
                "station": station_id,
                "begin_date": _noaa_time(cursor),
                "end_date": _noaa_time(chunk_end),
                "datum": "MLLW",
                "time_zone": "gmt",
                "units": units,
                "interval": interval,
                "format": "json",
            }
        )
        data = fetch_json(f"{NOAA_PREDICTIONS_URL}?{query}")
        if data.get("error"):
            message = data["error"]
            if isinstance(message, dict):
                message = message.get("message", message)
            raise TidePlotError(f"NOAA predictions for {station_id}: {message}")
        rows = data.get("predictions")
        if not rows:
            raise TidePlotError(
                f"NOAA returned no {interval} predictions for station {station_id}"
            )
        for row in rows:
            try:
                height = float(row["v"])
            except (KeyError, TypeError, ValueError):
                continue
            points.append(TidePoint(time=_parse_noaa_gmt(row["t"], tz), height=height))
        # Advance past the last returned stamp so chunks do not duplicate a point.
        cursor = chunk_end + timedelta(minutes=1)
    # NOAA end bounds are inclusive, so neighboring chunks can share a stamp.
    deduped: dict[datetime, TidePoint] = {}
    for point in points:
        deduped[point.time] = point
    ordered = [deduped[key] for key in sorted(deduped)]
    if len(ordered) < 2:
        raise TidePlotError(f"Station {station_id} returned too few tide predictions")
    return ordered


def interpolate_high_low(extremes: Sequence[TidePoint], step: timedelta = timedelta(minutes=6)) -> list[TidePoint]:
    """Cosine interpolation between NOAA high and low predictions.

    Subordinate stations publish only the high and low. A cosine from one
    extreme to the next is the usual way to draw that tide as a continuous line.
    """
    if len(extremes) < 2:
        raise TidePlotError("Need at least two high/low predictions to draw a tide line")
    ordered = sorted(extremes, key=lambda point: point.time)
    curve: list[TidePoint] = []
    for left, right in zip(ordered, ordered[1:]):
        span = (right.time - left.time).total_seconds()
        if span <= 0:
            continue
        moment = left.time
        while moment < right.time:
            fraction = (moment - left.time).total_seconds() / span
            # Cosine eases from the left extreme to the right extreme.
            height = left.height + (right.height - left.height) * (1 - math.cos(math.pi * fraction)) / 2
            curve.append(TidePoint(time=moment, height=height))
            moment += step
    curve.append(ordered[-1])
    return curve


def choose_tide_series(
    lat: float,
    lon: float,
    start_local: datetime,
    end_local: datetime,
    tz: ZoneInfo,
    units: str,
) -> tuple[Station, list[TidePoint], str, list[TidePoint]]:
    """Return the nearest station, a plottable series, a note, and hilo marks."""
    stations = nearest_stations(lat, lon, load_stations())
    # Pad the request so the line covers the full local window after conversion.
    # High/low stations need a wider pad so the curve can start before the first
    # extreme inside the window and finish after the last one.
    span = end_local - start_local
    continuous_interval = "6" if span <= timedelta(days=31) else "h"

    errors: list[str] = []
    closest = stations[0]
    for station in stations:
        try:
            if station.station_type == "R":
                start_utc = (start_local - timedelta(hours=2)).astimezone(timezone.utc)
                end_utc = (end_local + timedelta(hours=2)).astimezone(timezone.utc)
                series = fetch_predictions(
                    station.station_id, start_utc, end_utc, continuous_interval, tz, units
                )
                note = (
                    f"NOAA {continuous_interval}-minute predictions"
                    if continuous_interval == "6"
                    else "NOAA hourly predictions"
                )
            else:
                start_utc = (start_local - timedelta(days=2)).astimezone(timezone.utc)
                end_utc = (end_local + timedelta(days=2)).astimezone(timezone.utc)
                extremes = fetch_predictions(
                    station.station_id, start_utc, end_utc, "hilo", tz, units
                )
                series = interpolate_high_low(extremes)
                note = "Line interpolated between NOAA high and low predictions"
                if station.station_id != closest.station_id:
                    note += (
                        f". Nearest station {closest.station_id} did not return predictions"
                    )
                return station, series, note, extremes
            if station.station_id != closest.station_id:
                note += f". Nearest station {closest.station_id} did not return predictions"
            return station, series, note, []
        except TidePlotError as exc:
            errors.append(f"{station.station_id}: {exc}")
            continue
    detail = "; ".join(errors[:4])
    raise TidePlotError(f"No nearby NOAA station returned tide predictions. {detail}")


def _parse_sun_stamp(value: str | None) -> datetime | None:
    if not value or value.startswith("1970-01-01"):
        return None
    return datetime.fromisoformat(value)


def _sun_cache_key(lat: float, lon: float, day: date, tz: ZoneInfo) -> str:
    return f"{lat:.5f},{lon:.5f},{day.isoformat()},{tz.key}"


def _load_sun_cache() -> dict[str, dict]:
    global _sun_cache
    if _sun_cache is not None:
        return _sun_cache
    if SUN_CACHE_PATH.exists():
        try:
            loaded = json.loads(SUN_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = {}
        _sun_cache = loaded if isinstance(loaded, dict) else {}
    else:
        _sun_cache = {}
    return _sun_cache


def _store_sun_cache(key: str, payload: dict) -> None:
    cache = _load_sun_cache()
    cache[key] = payload
    try:
        SUN_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except OSError:
        pass


def _wait_for_sun_slot() -> None:
    global _sun_last_request
    with _sun_lock:
        wait = SUN_REQUEST_INTERVAL - (time.monotonic() - _sun_last_request)
        if wait > 0:
            time.sleep(wait)
        _sun_last_request = time.monotonic()


def _fetch_sun_json(url: str) -> dict:
    delay = 1.0
    last_error: Exception | None = None
    for attempt in range(6):
        _wait_for_sun_slot()
        try:
            data = fetch_json(url)
        except TidePlotError as exc:
            last_error = exc
            if "Request failed (429)" not in str(exc) or attempt == 5:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 8.0)
            continue
        if data.get("status") == "RATE_LIMITED":
            last_error = TidePlotError(data.get("message") or "Sunrise service rate limited")
            if attempt == 5:
                break
            time.sleep(delay)
            delay = min(delay * 2, 8.0)
            continue
        return data
    raise TidePlotError(str(last_error) if last_error else "Sunrise service rate limited")


def _julian_day(day: date) -> float:
    year, month, dom = day.year, day.month, day.day
    if month <= 2:
        year -= 1
        month += 12
    century = year // 100
    correction = 2 - century + century // 4
    return int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + dom + correction - 1524.5


def _sun_event_utc(lat: float, lon: float, day: date, sunrise: bool) -> datetime | None:
    """Return sunrise or sunset in UTC, or None during polar day or polar night."""
    julian = _julian_day(day)
    century = (julian - 2451545.0) / 36525.0
    geom_mean_long = (280.46646 + century * (36000.76983 + century * 0.0003032)) % 360
    geom_mean_anom = 357.52911 + century * (35999.05029 - 0.0001537 * century)
    eccent = 0.016708634 - century * (0.000042037 + 0.0000001267 * century)
    sun_eq = (
        math.sin(math.radians(geom_mean_anom)) * (1.914602 - century * (0.004817 + 0.000014 * century))
        + math.sin(math.radians(2 * geom_mean_anom)) * (0.019993 - 0.000101 * century)
        + math.sin(math.radians(3 * geom_mean_anom)) * 0.000289
    )
    sun_true_long = geom_mean_long + sun_eq
    omega = 125.04 - 1934.136 * century
    sun_app_long = sun_true_long - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    mean_obliq = 23 + (26 + (21.448 - century * (46.815 + century * (0.00059 - century * 0.001813))) / 60) / 60
    obliq_corr = mean_obliq + 0.00256 * math.cos(math.radians(omega))
    decl = math.degrees(math.asin(math.sin(math.radians(obliq_corr)) * math.sin(math.radians(sun_app_long))))
    var_y = math.tan(math.radians(obliq_corr / 2)) ** 2
    eq_time = 4 * math.degrees(
        var_y * math.sin(2 * math.radians(geom_mean_long))
        - 2 * eccent * math.sin(math.radians(geom_mean_anom))
        + 4 * eccent * var_y * math.sin(math.radians(geom_mean_anom)) * math.cos(2 * math.radians(geom_mean_long))
        - 0.5 * var_y * var_y * math.sin(4 * math.radians(geom_mean_long))
        - 1.25 * eccent * eccent * math.sin(2 * math.radians(geom_mean_anom))
    )
    cosine = (
        math.cos(math.radians(90.833)) / (math.cos(math.radians(lat)) * math.cos(math.radians(decl)))
        - math.tan(math.radians(lat)) * math.tan(math.radians(decl))
    )
    if cosine > 1 or cosine < -1:
        return None
    hour_angle = math.degrees(math.acos(cosine))
    if not sunrise:
        hour_angle = -hour_angle
    minutes = 720 - 4 * (lon + hour_angle) - eq_time
    seconds = int(round(minutes * 60))
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return midnight + timedelta(seconds=seconds)


def _sun_hour_cosine(lat: float, day: date) -> float:
    julian = _julian_day(day)
    century = (julian - 2451545.0) / 36525.0
    geom_mean_long = (280.46646 + century * (36000.76983 + century * 0.0003032)) % 360
    geom_mean_anom = 357.52911 + century * (35999.05029 - 0.0001537 * century)
    sun_eq = (
        math.sin(math.radians(geom_mean_anom)) * (1.914602 - century * (0.004817 + 0.000014 * century))
        + math.sin(math.radians(2 * geom_mean_anom)) * (0.019993 - 0.000101 * century)
        + math.sin(math.radians(3 * geom_mean_anom)) * 0.000289
    )
    sun_true_long = geom_mean_long + sun_eq
    omega = 125.04 - 1934.136 * century
    sun_app_long = sun_true_long - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    mean_obliq = 23 + (26 + (21.448 - century * (46.815 + century * (0.00059 - century * 0.001813))) / 60) / 60
    obliq_corr = mean_obliq + 0.00256 * math.cos(math.radians(omega))
    decl = math.degrees(math.asin(math.sin(math.radians(obliq_corr)) * math.sin(math.radians(sun_app_long))))
    return (
        math.cos(math.radians(90.833)) / (math.cos(math.radians(lat)) * math.cos(math.radians(decl)))
        - math.tan(math.radians(lat)) * math.tan(math.radians(decl))
    )


def calculate_sun_day(lat: float, lon: float, day: date, tz: ZoneInfo) -> SunDay:
    """Estimate sunrise and sunset when the online service is unavailable."""
    cosine = _sun_hour_cosine(lat, day)
    if cosine > 1:
        return SunDay(day=day, sunrise=None, sunset=None, condition="polar_night")
    if cosine < -1:
        return SunDay(day=day, sunrise=None, sunset=None, condition="polar_day")
    sunrise = _sun_event_utc(lat, lon, day, sunrise=True)
    sunset = _sun_event_utc(lat, lon, day, sunrise=False)
    if sunrise is not None:
        sunrise = sunrise.astimezone(tz)
    if sunset is not None:
        sunset = sunset.astimezone(tz)
    return SunDay(day=day, sunrise=sunrise, sunset=sunset, condition="daylight")


def _sun_day_from_payload(day: date, payload: dict, tz: ZoneInfo) -> SunDay:
    results = payload.get("results") or payload
    day_length = results.get("day_length")
    try:
        length = int(day_length)
    except (TypeError, ValueError):
        length = -1
    sunrise = _parse_sun_stamp(results.get("sunrise"))
    sunset = _parse_sun_stamp(results.get("sunset"))
    if sunrise is not None:
        if sunrise.tzinfo is None:
            sunrise = sunrise.replace(tzinfo=timezone.utc)
        sunrise = sunrise.astimezone(tz)
    if sunset is not None:
        if sunset.tzinfo is None:
            sunset = sunset.replace(tzinfo=timezone.utc)
        sunset = sunset.astimezone(tz)
    if length == 0 or (sunrise is None and sunset is None and length <= 0):
        return SunDay(day=day, sunrise=None, sunset=None, condition="polar_night")
    if length >= 86400 or (sunrise is None and sunset is None):
        return SunDay(day=day, sunrise=None, sunset=None, condition="polar_day")
    if sunrise is None or sunset is None:
        condition = "polar_day" if sunrise is None else "polar_night"
        return SunDay(day=day, sunrise=sunrise, sunset=sunset, condition=condition)
    return SunDay(day=day, sunrise=sunrise, sunset=sunset, condition="daylight")


def fetch_sun_day(lat: float, lon: float, day: date, tz: ZoneInfo) -> SunDay:
    key = _sun_cache_key(lat, lon, day, tz)
    cached = _load_sun_cache().get(key)
    if isinstance(cached, dict) and cached.get("status") == "OK":
        return _sun_day_from_payload(day, cached, tz)

    # tzid makes `date` the local civil date at the requested location.
    query = urllib.parse.urlencode(
        {
            "lat": f"{lat:.6f}",
            "lng": f"{lon:.6f}",
            "date": day.isoformat(),
            "formatted": 0,
            "tzid": str(tz),
        }
    )
    try:
        data = _fetch_sun_json(f"{SUNRISE_SUNSET_URL}?{query}")
    except TidePlotError:
        return calculate_sun_day(lat, lon, day, tz)
    if data.get("status") != "OK":
        raise TidePlotError(f"Sunrise/sunset lookup failed for {day}: {data.get('status')}")
    _store_sun_cache(key, data)
    return _sun_day_from_payload(day, data, tz)


def fetch_sun_days(lat: float, lon: float, start: date, end: date, tz: ZoneInfo) -> list[SunDay]:
    days: list[date] = []
    cursor = start
    while cursor <= end:
        days.append(cursor)
        cursor += timedelta(days=1)
    return [fetch_sun_day(lat, lon, day, tz) for day in days]


def _condition_at(moment: datetime, sun_days: Sequence[SunDay], tz: ZoneInfo) -> str:
    local_day = moment.astimezone(tz).date()
    by_day = {item.day: item for item in sun_days}
    info = by_day.get(local_day)
    if info and info.condition == "polar_day":
        return "day"
    if info and info.condition == "polar_night":
        return "night"
    # Walk sunrise/sunset events. Before the first sunrise of a civil day the
    # sky is still night, unless the previous sunset has not happened yet.
    events: list[tuple[datetime, str]] = []
    for item in sun_days:
        if item.sunrise is not None:
            events.append((item.sunrise, "day"))
        if item.sunset is not None:
            events.append((item.sunset, "night"))
    events.sort(key=lambda event: event[0])
    state = "night"
    for when, kind in events:
        if when <= moment:
            state = kind
        else:
            break
    return state


def daylight_spans(start: datetime, end: datetime, sun_days: Sequence[SunDay], tz: ZoneInfo) -> list[Span]:
    if end <= start:
        raise TidePlotError("Plot window end must be after the start")
    boundaries = {start, end}
    for item in sun_days:
        for event in (item.sunrise, item.sunset):
            if event is not None and start < event < end:
                boundaries.add(event)
        # Polar stretches change at local midnight.
        midnight = local_midnight(item.day, tz)
        if start < midnight < end:
            boundaries.add(midnight)
    ordered = sorted(boundaries)
    spans: list[Span] = []
    for left, right in zip(ordered, ordered[1:]):
        if right <= left:
            continue
        midpoint = left + (right - left) / 2
        kind = _condition_at(midpoint, sun_days, tz)
        if spans and spans[-1].kind == kind:
            spans[-1] = Span(start=spans[-1].start, end=right, kind=kind)
        else:
            spans.append(Span(start=left, end=right, kind=kind))
    return spans


def _tick_setup(ax, start: datetime, end: datetime, tz: ZoneInfo) -> None:
    span = end - start
    if span <= timedelta(days=1):
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2, tz=tz))
        ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1, tz=tz))
        formatter = "%H:%M"
    elif span <= timedelta(days=8):
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18], tz=tz))
        formatter = "%m-%d\n%H:%M"
    elif span <= timedelta(days=45):
        ax.xaxis.set_major_locator(mdates.DayLocator(tz=tz))
        formatter = "%m-%d\n%H:%M"
    else:
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(tz=tz))
        formatter = "%Y-%m-%d"
    ax.xaxis.set_major_formatter(mdates.DateFormatter(formatter, tz=tz))
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("center")


def plot_tides(
    *,
    lat: float,
    lon: float,
    start_day: date,
    end_day: date,
    station: Station,
    series: Sequence[TidePoint],
    extremes: Sequence[TidePoint],
    spans: Sequence[Span],
    sun_days: Sequence[SunDay],
    tz: ZoneInfo,
    units: str,
    note: str,
    output: Path | None,
    show: bool,
) -> Path | None:
    start = local_midnight(start_day, tz)
    end = local_midnight(end_day + timedelta(days=1), tz)
    unit_label = "feet" if units == "english" else "meters"

    fig, ax = plt.subplots(figsize=(12.5, 6.2), layout="constrained")
    fig.patch.set_facecolor("#F7F4EE")
    ax.set_facecolor("#F7F4EE")

    for span in spans:
        color = DAY_COLOR if span.kind == "day" else NIGHT_COLOR
        alpha = 0.55 if span.kind == "day" else 0.42
        ax.axvspan(span.start, span.end, color=color, alpha=alpha, lw=0, zorder=0)

    times = [point.time for point in series if start <= point.time <= end]
    heights = [point.height for point in series if start <= point.time <= end]
    if len(times) < 2:
        # The fetched series is padded; if clipping removed everything, plot it all.
        times = [point.time for point in series]
        heights = [point.height for point in series]
    ax.plot(times, heights, color=TIDE_EDGE, lw=3.4, solid_capstyle="round", zorder=3)
    ax.plot(times, heights, color="#E07A3D", lw=1.8, solid_capstyle="round", zorder=4)

    visible_extremes = [point for point in extremes if start <= point.time <= end]
    if visible_extremes:
        ax.scatter(
            [point.time for point in visible_extremes],
            [point.height for point in visible_extremes],
            s=28,
            color="#E07A3D",
            edgecolors=TIDE_EDGE,
            linewidths=0.6,
            zorder=5,
        )

    ax.set_xlim(start, end)
    ymin = min(heights)
    ymax = max(heights)
    pad = max(0.4, (ymax - ymin) * 0.12)
    ax.set_ylim(ymin - pad, ymax + pad)
    _tick_setup(ax, start, end, tz)

    place = f"{station.name}, {station.state}".strip(", ")
    ax.set_title(
        f"Predicted tide  ·  {lat:.4f}, {lon:.4f}\n"
        f"{place}  ({station.station_id})  ·  {station.distance_km:.1f} km away",
        loc="left",
        fontsize=13,
        color="#1B2430",
        pad=10,
    )
    ax.set_ylabel(f"Tide height ({unit_label}, MLLW)")
    ax.set_xlabel(f"Local time, 24-hour  ·  {tz.key}")
    ax.grid(True, axis="y", color="#FFFFFF", alpha=0.35, zorder=1)
    ax.tick_params(colors="#1B2430")
    for spine in ax.spines.values():
        spine.set_color("#C9C1B2")

    handles = [
        Line2D([0], [0], color="#E07A3D", lw=2.2, label="Predicted tide"),
        Patch(facecolor=DAY_COLOR, edgecolor="none", alpha=0.7, label="Daylight (sunrise to sunset)"),
        Patch(facecolor=NIGHT_COLOR, edgecolor="none", alpha=0.55, label="Night (sunset to sunrise)"),
    ]
    legend = ax.legend(handles=handles, loc="upper right", frameon=True, fancybox=False)
    legend.get_frame().set_facecolor("#F7F4EE")
    legend.get_frame().set_edgecolor("#C9C1B2")

    sun_lines = []
    for item in sun_days:
        if start_day <= item.day <= end_day and item.condition == "daylight":
            sun_lines.append(
                f"{item.day.isoformat()}   sunrise {item.sunrise.strftime('%H:%M')}   "
                f"sunset {item.sunset.strftime('%H:%M')}"
            )
        elif start_day <= item.day <= end_day and item.condition == "polar_day":
            sun_lines.append(f"{item.day.isoformat()}   polar day, sun stays up")
        elif start_day <= item.day <= end_day:
            sun_lines.append(f"{item.day.isoformat()}   polar night, sun stays down")
    caption = note
    if sun_lines and len(sun_lines) <= 8:
        caption = note + "\n" + "    ".join(sun_lines[:4])
        if len(sun_lines) > 4:
            caption += "\n" + "    ".join(sun_lines[4:])
    fig.text(0.01, -0.02, caption, ha="left", va="top", fontsize=8, color="#3E4A59")

    saved = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
        saved = output
    if show:
        plt.show()
    else:
        plt.close(fig)
    return saved


def format_summary(
    *,
    lat: float,
    lon: float,
    tz: ZoneInfo,
    station: Station,
    note: str,
    sun_days: Iterable[SunDay],
    start_day: date,
    end_day: date,
    output: Path | None,
) -> str:
    lines = [
        f"Location: {lat:.5f}, {lon:.5f}",
        f"Timezone: {tz.key}",
        f"Station: {station.station_id}  {station.name}, {station.state}  "
        f"({station.distance_km:.1f} km, {'harmonic' if station.station_type == 'R' else 'subordinate'})",
        f"Tide source: {note}",
        "Sunrise and sunset (local, 24-hour):",
    ]
    for item in sun_days:
        if not (start_day <= item.day <= end_day):
            continue
        if item.condition == "daylight" and item.sunrise and item.sunset:
            lines.append(
                f"  {item.day.isoformat()}  sunrise {item.sunrise.strftime('%H:%M')}  "
                f"sunset {item.sunset.strftime('%H:%M')}"
            )
        elif item.condition == "polar_day":
            lines.append(f"  {item.day.isoformat()}  polar day (sun does not set)")
        else:
            lines.append(f"  {item.day.isoformat()}  polar night (sun does not rise)")
    if output is not None:
        lines.append(f"Plot: {output}")
    return "\n".join(lines)


def build_plot(
    lat: float,
    lon: float,
    start_day: date,
    end_day: date,
    *,
    units: str = "english",
    output: Path | None = None,
    show: bool = False,
) -> str:
    if not -90 <= lat <= 90:
        raise TidePlotError("Latitude must be between -90 and 90")
    if not -180 <= lon <= 180:
        raise TidePlotError("Longitude must be between -180 and 180")
    if end_day < start_day:
        raise TidePlotError("End date must be on or after the start date")
    if (end_day - start_day).days > 366:
        raise TidePlotError("Date range cannot exceed 366 days")
    if units not in {"english", "metric"}:
        raise TidePlotError("Units must be english or metric")

    tz = location_timezone(lat, lon)
    start_local = local_midnight(start_day, tz)
    end_local = local_midnight(end_day + timedelta(days=1), tz)

    station, series, note, extremes = choose_tide_series(
        lat, lon, start_local, end_local, tz, units
    )
    sun_days = fetch_sun_days(
        lat, lon, start_day - timedelta(days=1), end_day + timedelta(days=1), tz
    )
    spans = daylight_spans(start_local, end_local, sun_days, tz)
    if station.distance_km > 150:
        note += f". Nearest station is {station.distance_km:.0f} km away"
    saved = plot_tides(
        lat=lat,
        lon=lon,
        start_day=start_day,
        end_day=end_day,
        station=station,
        series=series,
        extremes=extremes,
        spans=spans,
        sun_days=sun_days,
        tz=tz,
        units=units,
        note=note,
        output=output,
        show=show,
    )
    return format_summary(
        lat=lat,
        lon=lon,
        tz=tz,
        station=station,
        note=note,
        sun_days=sun_days,
        start_day=start_day,
        end_day=end_day,
        output=saved,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot NOAA tide predictions for the station nearest a latitude and "
            "longitude, with the background shaded by local daylight and night."
        )
    )
    parser.add_argument("--lat", type=float, required=True, help="Latitude in decimal degrees")
    parser.add_argument("--lon", type=float, required=True, help="Longitude in decimal degrees")
    parser.add_argument("--start", required=True, help="Start date, YYYY-MM-DD, local to the location")
    parser.add_argument("--end", required=True, help="End date, YYYY-MM-DD, inclusive, local to the location")
    parser.add_argument(
        "--output",
        default="tide_plot.png",
        help="Image path to write (default: tide_plot.png). Use --show to also open a window.",
    )
    parser.add_argument(
        "--units",
        choices=("english", "metric"),
        default="english",
        help="english = feet, metric = meters (default: english)",
    )
    parser.add_argument("--show", action="store_true", help="Open the plot in a window")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write an image; requires --show",
    )
    return parser.parse_args(argv)


def plot_tide(
    lat: float,
    lon: float,
    start: str,
    end: str,
    *,
    units: str = "english",
    output: str | Path | None = "tide_plot.png",
    show: bool = True,
) -> str:
    """Plot tides from the Spyder console.

    Example:
        plot_tide(32.7157, -117.1611, "2026-12-16", "2026-12-18")
    """
    summary = build_plot(
        lat,
        lon,
        parse_iso_date(start),
        parse_iso_date(end),
        units=units,
        output=None if output is None else Path(output),
        show=show,
    )
    print(summary)
    return summary


def run_spyder_inputs() -> int:
    print(
        "Running with the values at the top of tide_plot.py: "
        f"lat={SPYDER_LAT}, lon={SPYDER_LON}, start={SPYDER_START}, end={SPYDER_END}"
    )
    try:
        plot_tide(
            SPYDER_LAT,
            SPYDER_LON,
            SPYDER_START,
            SPYDER_END,
            units=SPYDER_UNITS,
            output=SPYDER_OUTPUT,
            show=True,
        )
    except TidePlotError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        return run_spyder_inputs()
    args = parse_args(raw)
    if args.no_save and not args.show:
        print("Nothing to do: pass --show when using --no-save", file=sys.stderr)
        return 2
    output = None if args.no_save else Path(args.output)
    try:
        summary = build_plot(
            args.lat,
            args.lon,
            parse_iso_date(args.start),
            parse_iso_date(args.end),
            units=args.units,
            output=output,
            show=args.show,
        )
    except TidePlotError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
