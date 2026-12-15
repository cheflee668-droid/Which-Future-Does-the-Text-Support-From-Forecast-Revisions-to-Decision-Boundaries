"""Apply the original issue and observation filters to the same IEM products at Mason City."""
from pathlib import Path
import argparse, re, json, csv, sys, hashlib, datetime as dt, subprocess
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'temporal'))
from fetch import schedule
raw=Path(sys.argv[1])
obsfile=Path(sys.argv[2])
import numpy as np

def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()
def save(name,obj):
    (root/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')
def issue(text):
    v=re.search(r'(?m)^(\d{3,4}) (AM|PM) (C[DS]T) (?:Sun|Mon|Tue|Wed|Thu|Fri|Sat) (\w+ \d{1,2} \d{4})\s*$',text)
    if not v:return None
    t=dt.datetime.strptime(v[1].zfill(4)+' '+v[2]+' '+v[4],'%I%M %p %b %d %Y')
    return t+dt.timedelta(hours={'CDT':5,'CST':6}[v[3]])
def report(date):
    d=date-dt.timedelta(days=1)
    text=(raw/(str(date)+'.txt')).read_text(encoding='ascii',errors='replace')
    choices=[]
    for product in re.split('\x01',text):
        m=re.search(r'(?m)^FPUS53 KDMX (\d{6}).*\nZFPDMX',product)
        if not m or int(m[1][:2])!=d.day:continue
        sent=dt.datetime.combine(d,dt.time(int(m[1][2:4]),int(m[1][4:])))
        if sent.hour<16:continue
        released=issue(product)
        if not released or abs((sent-released).total_seconds())>3600:continue
        for item in product.split('$$'):
            if 'IAZ017-' not in item or 'Mason City' not in item:continue
            local=issue(item)
            if local is None or local.date()!=d:continue
            first=re.search(r'(?ms)^\.TONIGHT\.{3}.*?(?=^\.[A-Z])',item)
            daytime=re.search(r'(?ms)^\.'+{(6,19):'JUNETEENTH',(12,25):'CHRISTMAS DAY'}.get((date.month,date.day),date.strftime('%A').upper())+r'\.{3}.*?(?=^\.[A-Z])',item)
            if not first or not daytime or daytime.start()<first.end():continue
            event=' '.join((first[0]+daytime[0]).split())
            origin=dt.datetime.combine(date,dt.time(0,30))
            if max(sent,local,released)>=origin:continue
            choices.append((sent,local,released,event))
    if choices:
        return max(choices,key=lambda x:x[0])

def panel():
    data={}
    with (obsfile).open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            assert row['station']=='MCW'
            t=dt.datetime.strptime(row['valid'],'%Y-%m-%d %H:%M')
            if t.minute>=45 and row['tmpf'] not in ('','M'):
                hr=t.replace(minute=0)
                data[hr]=max(data.get(hr,(dt.datetime.min,0)),(t,float(row['tmpf'])))
    cases=[]; jobs=[];miss=[]
    for date in schedule():
        day=dt.datetime.combine(date,dt.time(0))
        issue_data=report(date)
        if not issue_data:miss.append([str(date),'no qualifying bulletin']);continue
        sent,local,released,event=issue_data
        hourly=[day+dt.timedelta(hours=k) for k in range(-168,24)]
        missing=[i for i,h in enumerate(hourly) if h not in data]
        if 0 in missing or len(missing)>2 or any(i>=168 for i in missing):
            miss.append([str(date),'incomplete observations',missing]);continue
        obs=[]
        for h in hourly:
            obs.append(data[h] if h in data else obs[-1])
        origin=day+dt.timedelta(minutes=30)
        assert obs[167][0]<origin<obs[168][0] and sent<origin
        assert sent>dt.datetime(2025,6,1) and obs[0][0]>dt.datetime(2025,6,1)
        assert not cases or cases[-1]['end']<obs[0][0].isoformat()
        history=[(v-32)*5/9 for _,v in obs[:168]]
        target=[(v-32)*5/9 for _,v in obs[168:]]
        info=dict(date=str(date),product=sent.strftime('%Y%m%d%H%M-KDMX-FPUS53-ZFPDMX'),sent=sent.isoformat(),zone_issue=local.isoformat(),issue=released.isoformat(),origin=origin.isoformat(),start=obs[0][0].isoformat(),last=obs[167][0].isoformat(),first=obs[168][0].isoformat(),end=obs[-1][0].isoformat(),filled=missing,text_sha256=digest(event),history_sha256=digest(json.dumps(history)),target=target)
        cases.append(info)
        jobs.append(dict(id=str(date),text=event,history=history))
    assert len(set(x['text_sha256'] for x in cases))==len(cases)
    save('mcw_inputs.json',jobs)
    save('mcw_ledger.json',dict(cases=cases,exclusions=miss,obs_sha256=hashlib.sha256(obsfile.read_bytes()).hexdigest(),url=url))
    print('weather',len(cases),'of',len(list(schedule())),'filled histories',sum(bool(c['filled']) for c in cases),'exclusions',miss)
    print('issue lead hours',np.array([(dt.datetime.fromisoformat(c['origin'])-dt.datetime.fromisoformat(c['sent'])).seconds/3600 for c in cases])[[0,-1]])

url='https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=MCW&data=tmpf&year1=2025&month1=6&day1=1&year2=2026&month2=12&day2=1&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3'
receipt=json.loads((root.parent/'temporal/source_receipts.json').read_text('utf8'))
for d in schedule():
    key=str(d)+'.txt'
    assert hashlib.sha256((raw/key).read_bytes()).hexdigest()==receipt[key]['sha256']
panel()
