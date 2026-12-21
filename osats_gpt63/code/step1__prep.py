import json, os, sys, random, secrets, subprocess, glob
R='../../..'
vids=[l.strip() for l in open('../test_split_46.csv').read().split()[1:]]
idx={}
for z in sorted(glob.glob(f'{R}/zips/Package*.zip')):
    for f in subprocess.run(['unzip','-Z1',z],capture_output=True,text=True).stdout.split(): idx[f[:-4]]=z
def padok(v):
    p=f'{R}/skill/pad/aix_{v}.pad.json'; return os.path.exists(p) and json.load(open(p))['ok']
if not os.path.exists('plan.json'):
    random.seed(20261217); ok=[v for v in vids if padok(v)]
    rep=sorted(random.sample(ok,10)); json.dump({'videos':vids,'repeat_masked':rep},open('plan.json','w'),indent=1)
plan=json.load(open('plan.json'))
for v in sys.argv[1:]:
    out=f'src/aix_{v}.mp4'
    if os.path.exists(out): continue
    tmp=os.environ.get('TMPDIR','/tmp')+f'/{v}.mp4'
    with open(tmp,'wb') as fh: subprocess.run(['unzip','-p',idx[v],f'{v}.mp4'],stdout=fh,check=True)
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',tmp,'-an','-vf','scale=960:540,fps=15','-c:v','libx264','-preset','veryfast','-crf','28','-pix_fmt','yuv420p','-map_metadata','-1','-movflags','+faststart',out],check=True)
    os.remove(tmp); print('ok',v,flush=True)
