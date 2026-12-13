"""Bounded public-profile import through Apify; no Instagram credentials."""
import re
from urllib.parse import urlparse
import requests

API='https://api.apify.com/v2'

def username(value):
    value=value.strip()
    if '://' in value:
        parsed=urlparse(value)
        if parsed.hostname not in ('instagram.com','www.instagram.com'):raise ValueError('Use an Instagram profile URL.')
        value=parsed.path.strip('/')
    value=value.lstrip('@')
    if not re.fullmatch(r'[A-Za-z0-9_.]{1,30}',value) or value in ('p','reel','explore'):raise ValueError('Enter one public Instagram username.')
    return value

def request(token,method,path,**kwargs):
    try:
        response=requests.request(method,API+path,headers={'Authorization':'Bearer '+token},timeout=30,**kwargs)
        if not response.ok:raise ValueError(f'Apify returned HTTP {response.status_code}. Check token, credits and Actor access.')
        return response.json()
    except requests.RequestException:
        raise ValueError('Apify connection failed. Check the existing run before starting another.') from None

def start_import(token,account):
    account=username(account)
    return request(token,'POST','/acts/apify~instagram-scraper/runs',
        params={'maxTotalChargeUsd':0.10,'timeout':180},
        json={'directUrls':['https://www.instagram.com/'+account+'/'],
              'resultsType':'posts','resultsLimit':12,'addParentData':False})['data']

def check_import(token,run_id):
    if not re.fullmatch(r'[A-Za-z0-9]+',run_id):raise ValueError('Invalid run ID')
    run=request(token,'GET','/actor-runs/'+run_id)['data']
    if run['status']!='SUCCEEDED':return run,[]
    rows=request(token,'GET','/datasets/'+run['defaultDatasetId']+'/items',params={'clean':'true','limit':12})
    photos=[];seen=set()
    for row in rows:
        if row.get('type')=='Video':continue
        children=row.get('childPosts') or [row]
        for child in children:
            url=child.get('displayUrl')
            if child.get('type')=='Video' or not url or url in seen:continue
            host=urlparse(url).hostname or ''
            if urlparse(url).scheme!='https' or not (host.endswith('.cdninstagram.com') or host.endswith('.fbcdn.net')):continue
            seen.add(url);photos.append({'url':url,'post':row.get('url','')})
            if len(photos)>=12:return run,photos
    return run,photos

def download_photo(url):
    from candidates.images import load_upload
    host=urlparse(url).hostname or ''
    if urlparse(url).scheme!='https' or not (host.endswith('.cdninstagram.com') or host.endswith('.fbcdn.net')):raise ValueError('Unsupported media host')
    try:
        with requests.get(url,timeout=20,stream=True,allow_redirects=False) as response:
            if response.status_code!=200:raise ValueError('Photo expired or unavailable. Fetch a new preview.')
            data=bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data)>20*1024*1024:raise ValueError('Photo exceeds 20 MB')
        return load_upload(bytes(data))
    except requests.RequestException:raise ValueError('Photo download failed.') from None
