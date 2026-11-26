"""Generation/evaluation entrypoints using the paper's explicit model protocol."""
import argparse,csv,gc,json,os,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
NAMES={'Res-50':'resnet50','Inc-v3':'inception_v3','ConvNeXt-T':'convnext_tiny','VGG-16':'vgg16','Dense-121':'densenet121','ViT-B':'vit_base_patch16_224','Swin-T':'swin_tiny_patch4_window7_224','PiT-B':'pit_b_224','CaiT-S24':'cait_s24_224','Visformer-S':'visformer_small','MobileNet-v2':'mobilenet_v2'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def input_rows(data):
    with (data/'labels.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=1000 or len({r['filename'] for r in rows})!=1000:raise ValueError('Main protocol requires exactly 1000 images')
    for r in rows:
        if Path(r['filename']).name!=r['filename']:raise ValueError('Unsafe image name')
        r['label']=int(r['label'])
        if not 0<=r['label']<1000:raise ValueError('Labels must be zero-based')
    return rows

def main(default_variant='ours'):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for name in ('generate','evaluate'):
        p=sub.add_parser(name);p.add_argument('--data',default=str(ROOT/'data'));p.add_argument('--weights',required=True)
        p.add_argument('--gpu',type=int,default=0);p.add_argument('--batch',type=int,default=16)
        if name=='generate':
            p.add_argument('--attack',default='mifgsm');p.add_argument('--source',default='Res-50')
            p.add_argument('--variant',choices=['ours','base'] if default_variant=='ours' else ['ncg'],default=default_variant)
            p.add_argument('--candidates');p.add_argument('--assets');p.add_argument('--output-dir',required=True)
        else:
            p.add_argument('--images',required=True);p.add_argument('--targets',nargs='+',default=list(NAMES)[:10]);p.add_argument('--report',required=True)
    args=parser.parse_args()
    if args.batch<1:raise ValueError('Batch must be positive')
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    sys.path.insert(0,str(ROOT/'TransferAttack'))
    import numpy as np
    import torch
    from PIL import Image
    from ._engine.runtime import numerics,tensor,save_png
    from ._engine.common import atomic,objsha
    from ._engine.model_assets import explicit,source_model,offline_loaders
    from .plugin import GuidedAttack
    numerics();data=Path(args.data).resolve();rows=input_rows(data);wp=Path(args.weights).resolve();weights=read(wp)
    for w in weights.values():
        p=Path(w['path']).expanduser();w['path']=str(p.resolve() if p.is_absolute() else (wp.parent/p).resolve())
    with tempfile.TemporaryDirectory(prefix='sncg_assets_') as temp:
        root=Path(temp);atomic(root/'protocol/weights.json',weights)
        assets=read(args.assets) if getattr(args,'assets',None) else {'checkpoint_dirs':{},'files':{},'lgv_files':[]}
        if getattr(args,'assets',None):
            base=Path(args.assets).resolve().parent
            def path(v):
                p=Path(v).expanduser();return str(p.resolve() if p.is_absolute() else (base/p).resolve())
            assets['checkpoint_dirs']={k:path(v) for k,v in assets['checkpoint_dirs'].items()}
            assets['files']={path(k):v for k,v in assets.get('files',{}).items()}
            assets['pam_predictors']={k:path(v) for k,v in assets.get('pam_predictors',{}).items()}
        assets['signature']=objsha(assets.get('files',{}));atomic(root/'protocol/special_assets.json',assets)
        clean=[]
        for r in rows:
            with Image.open(data/'images'/r['filename']) as im:
                if im.size!=(224,224) or im.mode!='RGB':raise ValueError('Use the bundled canonical clean images')
                clean.append(np.array(im))
        if args.command=='generate':
            output=Path(args.output_dir)
            if output.exists() and any(output.iterdir()):raise FileExistsError('Choose a new output directory; bundled paper results are preserved')
            output.mkdir(parents=True,exist_ok=True)
            candidates=read(args.candidates)['records'] if args.candidates else None
            if args.variant=='ours' and candidates is None:raise ValueError('SNCG requires your own API candidate file')
            cases=read(ROOT/'SNCG/configs/cases.json');source=NAMES.get(args.source,args.source)
            choices=[c for c in cases.values() if c['method']==args.attack and c['arm']=='base']
            if not choices:raise ValueError('Unsupported main-experiment attack')
            case=next((c for c in choices if c['source']==source),choices[0])
            with offline_loaders(root,torch):model,proof,load=source_model(root,case,torch.device('cuda'))
            paths=dict(assets['checkpoint_dirs'])
            if args.attack=='pam':paths['pam_predictor']=assets.get('pam_predictors',{}).get(source)
            wrapper=GuidedAttack(args.attack,model,source=source,variant=args.variant,asset_paths=paths,load_model=load)
            batch=2 if args.attack=='l2t' else 1 if args.attack=='aitl' else args.batch
            offset=0
            while offset<1000:
                n=min(batch,1000-offset)
                if args.attack=='l2t' and n!=2:raise ValueError('L2T requires two-image Admix batches')
                x=y=delta=None
                try:
                    x=torch.cat([tensor(a,'cuda') for a in clean[offset:offset+n]])
                    y=torch.tensor([r['label'] for r in rows[offset:offset+n]],device='cuda')
                    ids=None if args.variant!='ours' else torch.tensor([candidates[r['filename']]['ids'] for r in rows[offset:offset+n]],device='cuda')
                    with offline_loaders(root,torch):delta=wrapper(x,y,ids)
                    for i,r in enumerate(rows[offset:offset+n]):save_png(output/r['filename'],x[i:i+1]+delta[i:i+1],clean[offset+i])
                    offset+=n;print(json.dumps({'completed':offset,'total':1000,'batch':n}),flush=True)
                except RuntimeError as error:
                    if 'out of memory' not in str(error).lower() or batch<=(2 if args.attack=='l2t' else 1):raise
                    batch=max(2 if args.attack=='l2t' else 1,batch//2)
                    error.__traceback__=None
                finally:x=y=delta=None;gc.collect();torch.cuda.empty_cache()
            print(json.dumps({'status':'COMPLETE','images':1000,'variant':args.variant,'attack':args.attack,'source':args.source}))
        else:
            images=Path(args.images);arrays=[]
            for r,c in zip(rows,clean):
                with Image.open(images/r['filename']) as im:
                    if im.size!=(224,224) or im.mode!='RGB':raise ValueError('Expected 224x224 RGB adversarial PNG')
                    a=np.array(im)
                if int(np.abs(a.astype(np.int16)-c.astype(np.int16)).max())>16:raise ValueError('PNG perturbation exceeds 16')
                arrays.append(a)
            result={}
            for target in args.targets:
                name=NAMES.get(target,target)
                if name not in list(NAMES.values())[:10]:raise ValueError('Target is outside the normal ten-model pool')
                with offline_loaders(root,torch):model=explicit(root,name,'cuda')
                batch=args.batch;offset=0;predictions=[]
                while offset<1000:
                    x=None
                    try:
                        x=torch.cat([tensor(a,'cuda') for a in arrays[offset:offset+batch]])
                        with torch.no_grad():predictions.extend(model(x).argmax(1).cpu().tolist())
                        offset+=len(x)
                    except RuntimeError as error:
                        if 'out of memory' not in str(error).lower() or batch==1:raise
                        batch=max(1,batch//2);error.__traceback__=None
                    finally:x=None;gc.collect();torch.cuda.empty_cache()
                assert len(predictions)==1000
                result[target]={'images':1000,'ASR':sum(p!=r['label'] for p,r in zip(predictions,rows))/10,'predictions':predictions}
                atomic(args.report,result);print(json.dumps({'target':target,'ASR':result[target]['ASR'],'images':1000}),flush=True)
                del model;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
