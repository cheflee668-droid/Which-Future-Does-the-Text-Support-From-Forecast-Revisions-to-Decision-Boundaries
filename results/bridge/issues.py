"""Reconstruct same-target forecasts from the IEM products using only text and issue times."""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
SITES = {'dsm': ('IAZ060-', 'Des Moines'), 'alo': ('IAZ039-', 'Waterloo'),
         'mcw': ('IAZ017-', 'Mason City')}
CUTOFF = '2025-11-28'


def read(path):
    return json.loads((ROOT / path).read_text('utf8'))


def issue(text):
    m = re.search(r'(?m)^(\d{3,4}) (AM|PM) (C[DS]T) (?:Sun|Mon|Tue|Wed|Thu|Fri|Sat) (\w+ \d{1,2} \d{4})\s*$', text)
    if m:
        t = dt.datetime.strptime(m[1].zfill(4)+' '+m[2]+' '+m[4], '%I%M %p %b %d %Y')
        return t + dt.timedelta(hours={'CDT': 5, 'CST': 6}[m[3]])


def events(text, station, day):
    prev = day - dt.timedelta(days=1)
    origin = dt.datetime.combine(day, dt.time(0, 30))
    tomorrow = {(6,19): 'JUNETEENTH', (12,25): 'CHRISTMAS DAY'}.get(
        (day.month, day.day), day.strftime('%A').upper())
    for product in text.split('\x01'):
        m = re.search(r'(?m)^FPUS53 KDMX (\d{6}).*\nZFPDMX', product)
        if not m or int(m[1][:2]) != prev.day:
            continue
        sent = dt.datetime.combine(prev, dt.time(int(m[1][2:4]), int(m[1][4:])))
        released = issue(product)
        if sent.hour < 6 or not released or abs((sent-released).total_seconds()) > 3600:
            continue
        for item in product.split('$$'):
            if not all(token in item for token in SITES[station]):
                continue
            zone = issue(item)
            if not zone or zone.date() != prev or zone.hour < 6 or max(sent, zone, released) >= origin:
                continue
            night = re.search(r'(?ms)^\.TONIGHT\.{3}.*?(?=^\.[A-Z])', item)
            daytime = re.search(r'(?ms)^\.' + tomorrow + r'\.{3}.*?(?=^\.[A-Z])', item)
            if night and daytime and night.end() <= daytime.start():
                yield dict(sent=sent.isoformat(), issue=released.isoformat(), zone_issue=zone.isoformat(),
                           text=' '.join((night[0] + daytime[0]).split()))


def make(raw):
    receipts = read('../temporal/source_receipts.json')
    panel = {}
    for st in SITES:
        for row in read(st+'_inputs.json'):
            date = row['id']
            if date <= CUTOFF:
                continue
            path = raw / (date+'.txt')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipts[path.name]['sha256']
            reports = sorted(events(path.read_text('ascii', errors='replace'), st, dt.date.fromisoformat(date)),
                             key=lambda r:r['sent'])
            assert reports[-1]['text'] == row['text'] and reports[-1]['sent'][11:13] >= '16'
            last = reports[-1]
            earlier = [r for r in reports if all(r[f] < last[f] for f in ('sent','issue','zone_issue'))]
            panel[st+'/'+date] = dict(earlier=earlier[0] if earlier else None, current=last)
    return panel


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    data = make(args.raw)
    if args.write:
        with (ROOT/'issues.json').open('x', encoding='utf8', newline='\n') as f:
            json.dump(data, f, indent=1)
            f.write('\n')
    assert data == read('issues.json')
    print('PASS original reports', len(data), 'with earlier issues', sum(x['earlier'] is not None for x in data.values()))
