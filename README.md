# Tide plot with daylight shading

Python tool that plots NOAA tide predictions for a location and date range. The tide is drawn as a line. The background is shaded for daylight (sunrise to sunset) and night (sunset to sunrise). All times are local to the requested latitude and longitude and use a 24-hour clock.

## Setup

### Anaconda and Spyder

```bash
conda env create -f environment.yml
conda activate tide-planning
spyder
```

In Spyder, open `tide_plot.py`, edit the `SPYDER_LAT`, `SPYDER_LON`, `SPYDER_START`, and `SPYDER_END` values near the top of the file, and run the file with F5.

The IPython console expects Python, not a shell command. These both work there:

```python
%run tide_plot.py --lat 32.7157 --lon -117.1611 --start 2026-12-16 --end 2026-12-18 --show
```

```python
from tide_plot import plot_tide
plot_tide(32.7157, -117.1611, "2026-12-16", "2026-12-18")
```

To use an existing Spyder install instead, choose this environment as the interpreter in **Tools > Preferences > Python interpreter**. The environment includes `spyder-kernels` for that.

### pip

```bash
pip install -r requirements.txt
```

## Usage

```bash
python tide_plot.py --lat 32.7157 --lon -117.1611 --start 2026-12-16 --end 2026-12-18
```

That writes `tide_plot.png` and prints the station, timezone, and each day's sunrise and sunset.

| Argument | Meaning |
| --- | --- |
| `--lat`, `--lon` | Location in decimal degrees |
| `--start`, `--end` | Inclusive local dates, `YYYY-MM-DD` |
| `--output` | Image path (default `tide_plot.png`) |
| `--units` | `english` for feet (default) or `metric` for meters |
| `--show` | Also open the plot in a window |

## Data

- Tide predictions come from the nearest NOAA CO-OPS tide-prediction station. Harmonic stations are plotted from NOAA's 6-minute predictions (hourly when the range is longer than 31 days). Subordinate stations publish only high and low tides, so the line is a cosine curve through those NOAA highs and lows, and the highs and lows are marked.
- Heights are relative to MLLW.
- Sunrise and sunset are fetched for the requested coordinates, one day at a time, and saved in `.sun_cache.json` so a repeat run does not hit the sunrise service again. If that service is rate limited, the plot uses a local sunrise and sunset calculation. Daylight is sunrise to sunset. Night is sunset to the next sunrise.
- The clock is the IANA timezone of the latitude and longitude, including daylight saving time.

NOAA tide predictions cover United States coastal stations. A location far inland still uses the nearest station, and the plot notes that distance.
