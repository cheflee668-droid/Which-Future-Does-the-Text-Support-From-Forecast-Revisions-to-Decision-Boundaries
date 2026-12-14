import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).parent
raw = root / "raw"
raw.mkdir(exist_ok=True)


def fetch(name, url):
    dst = raw / name
    if not dst.exists():
        for attempt in range(3):
            r = subprocess.run(
                [
                    "curl.exe" if sys.platform == "win32" else "curl",
                    "--max-time",
                    "60",
                    "--connect-timeout",
                    "12",
                    "--fail",
                    "-sSL",
                    "--compressed",
                    url,
                ],
                stdout=subprocess.PIPE,
            )
            if not r.returncode and r.stdout:
                dst.write_bytes(r.stdout)
                break
            time.sleep(2)
    info = {"url": url}
    if dst.is_file():
        b = dst.read_bytes()
        info.update(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    (raw / (name + ".json")).write_text(json.dumps(info), encoding="utf-8")
    print(name, info.get("bytes"), flush=True)


def schedule():
    date = dt.date(2025, 6, 10)
    while date <= dt.date(2026, 11, 30):
        yield date
        date += dt.timedelta(days=9)


if __name__ == "__main__":
    fetch(
        "obs.csv",
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=DSM&data=tmpf&year1=2025&month1=6&day1=1&year2=2026&month2=12&day2=1&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3",
    )
    for date in schedule():
        prev = date - dt.timedelta(days=1)
        fetch(
            str(date) + ".txt",
            f"https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?pil=ZFPDMX&sdate={prev}&edate={date}&fmt=text&limit=100",
        )
