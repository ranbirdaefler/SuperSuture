import json, os, sys, random, secrets, subprocess, glob
R='../../..'
vids=[]
if os.path.exists('zipidx.json'): idx=json.load(open('zipidx.json'))
else:
    idx={}
    for z in sorted(glob.glob(f'{R}/zips/Package*.zip')):
        for f in subprocess.run(['unzip','-Z1',z],capture_output=True,text=True).stdout.split(): idx[f[:-4]]=z
    json.dump(idx,open('zipidx.json','w'))
def padok(v):
    p=f'{R}/skill/pad/aix_{v}.pad.json'; return os.path.exists(p) and json.load(open(p))['ok']
for v in sys.argv[1:]:
    out=f'src/aix_{v}.mp4'
    if os.path.exists(out): continue
    tmp=os.environ.get('TMPDIR','/tmp')+f'/{v}.mp4'
    with open(tmp,'wb') as fh: subprocess.run(['unzip','-p',idx[v],f'{v}.mp4'],stdout=fh,check=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',tmp,'-an','-vf','scale=960:540,fps=15','-c:v','libx264','-preset','veryfast','-crf','28','-pix_fmt','yuv420p','-map_metadata','-1','-movflags','+faststart','-f','mp4',out+'.part'],check=True)
    os.replace(out+'.part',out); os.remove(tmp); print('ok',v,flush=True)
