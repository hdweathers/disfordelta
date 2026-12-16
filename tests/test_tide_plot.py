import unittest
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from tide_plot import (
    Station,
    SunDay,
    TidePoint,
    calculate_sun_day,
    daylight_spans,
    haversine_km,
    interpolate_high_low,
    local_midnight,
    nearest_stations,
)


TZ = ZoneInfo("America/Los_Angeles")


class TidePlotTests(unittest.TestCase):
    def test_haversine_san_diego_to_la_jolla(self):
        distance = haversine_km(32.7157, -117.1611, 32.8670, -117.2570)
        self.assertGreater(distance, 15)
        self.assertLess(distance, 25)

    def test_nearest_station_orders_by_distance(self):
        stations = [
            {"id": "far", "name": "Far", "state": "CA", "lat": 37.8, "lng": -122.4, "type": "R"},
            {"id": "near", "name": "Near", "state": "CA", "lat": 32.71, "lng": -117.17, "type": "S", "reference_id": "9410170"},
        ]
        ranked = nearest_stations(32.7157, -117.1611, stations)
        self.assertEqual(ranked[0].station_id, "near")
        self.assertIsInstance(ranked[0], Station)

    def test_daylight_runs_from_sunrise_to_sunset(self):
        start = local_midnight(date(2026, 12, 16), TZ)
        end = local_midnight(date(2026, 12, 17), TZ)
        sun = [
            SunDay(
                day=date(2026, 12, 15),
                sunrise=datetime(2026, 12, 15, 6, 43, tzinfo=TZ),
                sunset=datetime(2026, 12, 15, 16, 45, tzinfo=TZ),
                condition="daylight",
            ),
            SunDay(
                day=date(2026, 12, 16),
                sunrise=datetime(2026, 12, 16, 6, 44, tzinfo=TZ),
                sunset=datetime(2026, 12, 16, 16, 44, tzinfo=TZ),
                condition="daylight",
            ),
            SunDay(
                day=date(2026, 12, 17),
                sunrise=datetime(2026, 12, 17, 6, 45, tzinfo=TZ),
                sunset=datetime(2026, 12, 17, 16, 44, tzinfo=TZ),
                condition="daylight",
            ),
        ]
        spans = daylight_spans(start, end, sun, TZ)
        kinds = [(span.kind, span.start.strftime("%H:%M"), span.end.strftime("%H:%M")) for span in spans]
        self.assertEqual(
            kinds,
            [
                ("night", "00:00", "06:44"),
                ("day", "06:44", "16:44"),
                ("night", "16:44", "00:00"),
            ],
        )

    def test_polar_night_is_night_all_day(self):
        start = local_midnight(date(2026, 12, 16), ZoneInfo("America/Anchorage"))
        end = start + timedelta(days=1)
        tz = ZoneInfo("America/Anchorage")
        sun = [
            SunDay(day=date(2026, 12, 15), sunrise=None, sunset=None, condition="polar_night"),
            SunDay(day=date(2026, 12, 16), sunrise=None, sunset=None, condition="polar_night"),
            SunDay(day=date(2026, 12, 17), sunrise=None, sunset=None, condition="polar_night"),
        ]
        spans = daylight_spans(start, end, sun, tz)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].kind, "night")

    def test_calculated_sunrise_matches_san_diego_morning(self):
        sun = calculate_sun_day(32.7157, -117.1611, date(2026, 12, 16), TZ)
        self.assertEqual(sun.condition, "daylight")
        self.assertIsNotNone(sun.sunrise)
        self.assertIsNotNone(sun.sunset)
        self.assertLess(abs((sun.sunrise.hour * 60 + sun.sunrise.minute) - (6 * 60 + 44)), 3)
        self.assertLess(abs((sun.sunset.hour * 60 + sun.sunset.minute) - (16 * 60 + 44)), 3)

    def test_high_low_interpolation_hits_the_extremes(self):
        extremes = [
            TidePoint(datetime(2026, 12, 16, 1, 0, tzinfo=TZ), 0.2),
            TidePoint(datetime(2026, 12, 16, 7, 0, tzinfo=TZ), 5.4),
            TidePoint(datetime(2026, 12, 16, 13, 0, tzinfo=TZ), 1.1),
        ]
        curve = interpolate_high_low(extremes, step=timedelta(minutes=30))
        self.assertAlmostEqual(curve[0].height, 0.2)
        peak = max(curve, key=lambda point: point.height)
        self.assertAlmostEqual(peak.height, 5.4, places=5)
        self.assertEqual(peak.time, datetime(2026, 12, 16, 7, 0, tzinfo=TZ))


if __name__ == "__main__":
    unittest.main()
