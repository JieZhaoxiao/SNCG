"""Generate new private candidates using an OpenAI-compatible multimodal API.

Credentials are read only from environment variables. This script is never
called by preparation, evaluation or import. It makes requests only when run.
"""
import argparse,base64,csv,io,json,os,re,time
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def input_rows(data_root):
    data_root=Path(data_root)
    with (data_root/'labels.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'filename','label'}.issubset(reader.fieldnames or []):
            raise ValueError('labels.csv must contain filename and label columns')
        rows=list(reader)
    if len(rows)!=1000 or len({r['filename'] for r in rows})!=1000:
        raise ValueError('Main protocol requires exactly 1000 distinct images')
    for r in rows:
        name=r['filename']
        if not name or name in ('.','..') or '/' in name or '\\' in name or ':' in name:
            raise ValueError('Unsafe image name')
        r['label']=int(r['label'])
        if not 0<=r['label']<1000:raise ValueError('Labels must be zero-based')
        if not (data_root/'images'/name).is_file():raise FileNotFoundError(name)
    return rows

def norm(s):return re.sub(r'\s+',' ',s.strip().casefold())
def parse_response(text,categories,true_label,aliases):
    text=text.strip()
    if text.startswith('```'):text=re.sub(r'^```(?:json)?\s*|\s*```$','',text)
    obj=json.loads(text)
    if set(obj)!= {'classes'} or not isinstance(obj['classes'],list) or len(obj['classes'])!=10:
        raise ValueError('Return exactly ten classes in the requested JSON object')
    lookup={}
    for i,name in enumerate(categories):lookup.setdefault(norm(name),[]).append(i)
    excluded={norm(categories[true_label])}
    excluded.update(norm(s) for s in aliases[true_label]['description'].split(','))
    ids=[]
    for name in obj['classes']:
        if not isinstance(name,str) or norm(name) in excluded:raise ValueError('True class or its synonym is not allowed')
        match=lookup.get(norm(name),[])
        if len(match)!=1:raise ValueError('Use an unambiguous name from the fixed class list')
        ids.append(match[0])
    if len(set(ids))!=10 or true_label in ids:raise ValueError('Candidates must be distinct and exclude the true class')
    return ids

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True);p.add_argument('--output',default='api/api_candidates.local.json')
    a=p.parse_args();here=Path(__file__).resolve().parent;dest=Path(a.output)
    key=os.environ.get('API_KEY','');base=os.environ.get('API_BASE_URL','').rstrip('/');model=os.environ.get('API_MODEL','')
    if not key or not base or not model:raise ValueError('Set API_KEY, API_BASE_URL and API_MODEL in your environment')
    import requests
    from PIL import Image
    categories=read(here/'categories.json')['categories'];aliases=read(here/'class_aliases.json')
    rows=input_rows(a.data_root)
    prompt=(here/'prompt.txt').read_text(encoding='utf-8')
    result=read(dest) if dest.exists() else {'model':model,'records':{}}
    if result.get('model')!=model:raise ValueError('Use a new output file for a different model')
    # Existing valid records are kept; an invalid or failed response is never
    # filled with random classes, proxy predictions or changed labels.
    for r in rows:
        if r['filename'] in result['records']:continue
        with Image.open(Path(a.data_root)/'images'/r['filename']) as im:
            clean=im.resize((224,224),Image.Resampling.BICUBIC).convert('RGB');stream=io.BytesIO();clean.save(stream,format='PNG')
        content=[{'type':'text','text':prompt.replace('{true_class}',categories[r['label']])},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')}}]
        messages=[{'role':'user','content':content}];last_error=None
        for attempt in range(3):
            response=requests.post(base+'/chat/completions',headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},json={'model':model,'messages':messages,'stream':False},timeout=180)
            if response.status_code!=200:
                # Do not print request headers or raw errors containing secrets.
                raise RuntimeError('API request failed with HTTP '+str(response.status_code))
            text=response.json()['choices'][0]['message']['content']
            try:ids=parse_response(text,categories,r['label'],aliases);break
            except (ValueError,TypeError,KeyError) as error:
                last_error=str(error);messages.extend([{'role':'assistant','content':text},{'role':'user','content':last_error+'. Use only names from the original fixed list. Output only the requested JSON.'}])
        else:raise RuntimeError('Candidate validation failed for '+r['filename']+': '+str(last_error))
        result['records'][r['filename']]={'ids':ids}
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(dest)
        print(json.dumps({'complete':len(result['records']),'total':len(rows)}),flush=True)
    print('Candidate preparation complete. The local output is ignored by Git.')

if __name__=='__main__':main()
