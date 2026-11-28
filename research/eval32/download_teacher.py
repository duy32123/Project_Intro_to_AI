"""Fetch a pinned official Windows teacher release, preserving all metadata."""
import argparse
import json
import urllib.request
import zipfile
import subprocess
from pathlib import Path
from common import ROOT,digest,dump


def main():
    out=ROOT/'tools/pikafish-eval32';out.mkdir(parents=True,exist_ok=True)
    req=urllib.request.Request('https://api.github.com/repos/official-pikafish/Pikafish/releases/tags/Pikafish-2026-09-06',headers={'User-Agent':'XiangqiLab-research'})
    release=json.load(urllib.request.urlopen(req,timeout=60))
    assets=[x for x in release['assets'] if ('windows' in x['name'].lower() or x['name'].lower().endswith('.7z')) and x['name'].lower().endswith(('.zip','.7z'))]
    if not assets:
        dump(out/'release.json',release)
        raise RuntimeError('No Windows ZIP asset: '+str([(x['name'],x['size']) for x in release['assets']]))
    asset=min(assets,key=lambda x:x['size'])
    dump(out/'release.json',release)
    path=out/asset['name']
    if not path.exists():
        print('Downloading',asset['browser_download_url'],asset['size'],flush=True)
        tmp=path.with_suffix('.download')
        urllib.request.urlretrieve(asset['browser_download_url'],tmp);tmp.replace(path)
    expected=asset.get('digest')
    if expected and expected.startswith('sha256:') and digest(path)!=expected.split(':',1)[1]:
        raise ValueError('Release asset digest mismatch')
    if path.suffix=='.7z':
        listing=subprocess.check_output(['tar','-tf',str(path)],text=True)
        for name in listing.splitlines():
            if not (out/name).resolve().is_relative_to(out.resolve()):raise ValueError('Unsafe archive member')
        subprocess.run(['tar','-xf',str(path),'-C',str(out)],check=True)
    else:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                target=(out/name).resolve()
                if not target.is_relative_to(out.resolve()):raise ValueError('Unsafe ZIP member')
            z.extractall(out)
    print(json.dumps({'tag':release['tag_name'],'archive':str(path),'sha256':digest(path),
                      'executables':[str(p) for p in out.rglob('*.exe')],
                      'networks':[str(p) for p in out.rglob('*.nnue')]},indent=2),flush=True)

if __name__=='__main__':main()
