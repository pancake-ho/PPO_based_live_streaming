"""Build constant-rate chunk estimates for the bundled static DASH manifests."""

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from math import isfinite
from pathlib import Path

from proposed.config.cli import positive


def convert(source: Path, dest: Path, seconds: float = 2.0):
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected positive chunk duration")
    root = ET.parse(source).getroot()
    periods = root.findall("{*}Period")
    if len(periods) != 1 or root.get("type", "static") != "static":
        raise ValueError("Expected one static DASH period")
    period = periods[0]
    duration = root.get("mediaPresentationDuration") or period.get("duration", "")
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", duration)
    if not match:
        raise ValueError("Unsupported media duration")
    hours, minutes, secs = [float(v or 0) for v in match.groups()]
    count = int((3600 * hours + 60 * minutes + secs) // seconds)
    rates = []
    for group in period.findall("{*}AdaptationSet"):
        for rep in group.findall("{*}Representation"):
            kind = (
                rep.get("mimeType")
                or group.get("mimeType")
                or group.get("contentType", "")
            )
            if kind.startswith("video") or (not kind and "width" in rep.attrib):
                rates.append(int(rep.attrib["bandwidth"]))
    if not rates or min(rates) < 1000 or count < 1:
        raise ValueError("Missing video representations or complete segments")
    with dest.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["chunk_idx", "rep_idx", "size_bytes", "duration_sec", "bitrate_kbps"]
        )
        for i in range(1, count + 1):
            for k, rate in enumerate(sorted(rates)):
                writer.writerow([i, k, int(rate * seconds / 8), seconds, rate // 1000])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seconds", type=positive, default=2.0)
    args = p.parse_args()
    convert(args.source, args.dest, args.seconds)
