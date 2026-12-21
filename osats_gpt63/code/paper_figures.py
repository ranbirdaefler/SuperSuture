"""Render data panels from the final statistics at 300 dpi, preserving Figures 1a/b and 3a."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
from merge_labels import ROOT, RESULTS, ITEMS
P=ROOT/'paper'
data=json.loads((RESULTS/'paper_numbers.json').read_bytes())
def val(k):return data[k]['value']
def error(k):
    d=data[k]
    return [[d['value']-d['ci_low']],[d['ci_high']-d['value']]]
red='#bf1e3b'
gray='#858585'
blue='#006cac'
orange='#c95500'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.8,'axes.titlesize':11,'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9})
def panel(w,h):return plt.figure(figsize=(w/300,h/300),dpi=300)
def save(fig,name,keep=0):
    path=P/(name+'.png')
    fig.canvas.draw()
    im=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).copy()
    if keep:
        with Image.open(path) as old:
            assert old.size==im.size
            im.paste(old.crop((0,0,old.width,keep)),(0,0))
    im.save(path,dpi=(300,300))
    plt.close(fig)

def overview():
    f=panel(2797,2392)
    f.text(.014,.38,'c',weight='bold',size=13)
    for left,keys,names,colors,rect,title,xlabel in [
        (True,['test.count.r','test.status_count.r','pra.r','test.gpt.r'],
         ['Stitch count alone','Count + training status','PRA (published)','GPT-6.3, zero-shot'],
         ['#adadad','#777777','#474747',red],[.232,.102,.244,.23],'Official test split','Pearson r with raters\n(46 test videos)'),
        (False,['all.status_count.matched','all.gpt.matched','all.rater.matched'],
         ['Count + status','GPT-6.3, zero-shot','Single human rater'],
         ['#999999',red,'#333333'],[.746,.102,.218,.23],'Beyond count and status','Partial rank correlation\n(126 videos)')]:
        a=f.add_axes(rect)
        a.set_title(title,loc='left')
        a.axvline(0,color='0.6',lw=.8)
        for i,(k,c) in enumerate(zip(keys,colors)):
            a.barh(i,val(k),color=c,height=.58)
            x=val(k)
            if not left or k=='test.gpt.r':
                a.errorbar(x,i,xerr=error(k),fmt='none',ecolor='black',lw=1.2)
                x=data[k]['ci_high']
            a.text(x+.014,i,f'{val(k):.2f}',va='center',size=9)
        a.set_yticks(range(len(keys)),names)
        a.invert_yaxis()
        a.set_xlim((0,1.15) if left else (-.18,.7))
        a.set_xlabel(xlabel)
    save(f,'fig1_overview',1400)

def forest():
    f=panel(2320,1940)
    a=f.add_axes([.475,.125,.467,.85])
    labels=[
        ('','GPT-6.3, zero-shot'),('test.gpt.partial','Official test split (46 videos)'),
        ('rep.gpt.partial','Replication set (80 videos)'),('all.gpt.partial','All 126 videos'),
        ('','Alternative adjustments (126)'),('all.flex','Flexible curve in stitch count'),
        ('all.cells','Count, status and set cells'),('all.arm','+ teaching method'),
        ('all.counts','+ model stitch and knot counts'),('motion.partial','+ instrument motion (119 videos)'),
        ('strata.dynamic','Equal-count groups (98 videos)'),('','Matched comparisons (126)'),
        ('all.gpt.matched','GPT-6.3 vs two raters'),('all.rater.matched','Third rater vs two raters'),
        ('','Supervised models (126)'),('all.four.partial','Four layers, GRS target'),
        ('all.four_res.partial','Four layers, residual target'),('all.status_count.partial','Count + training status')]
    a.axvline(0,color='0.6',lw=1)
    a.set(xlim=(-.26,.88),ylim=(len(labels)-.45,-.65),yticks=[])
    a.spines['left'].set_visible(False)
    for i,(k,label) in enumerate(labels):
        a.text(-.025,i,label,ha='right',va='center',transform=a.get_yaxis_transform(),weight='normal' if k else 'bold')
        if not k:continue
        c=red if i<11 else '#333333' if i<14 else gray
        if k in data:
            a.errorbar(val(k),i,xerr=error(k),fmt='o',color=c,mfc='white' if i>=13 else c,mew=1.6,ms=7,lw=2)
            a.text(1.015,i,f'{val(k):.2f}',transform=a.get_yaxis_transform(),va='center')
    a.set_xlabel('Correlation with raters beyond\nstitch count and training status')
    save(f,'fig2_beyond_count')

def grounding():
    f=panel(2616,2003)
    a=f.add_axes([.112,.108,.317,.236])
    f.text(.04,.38,'b',weight='bold',size=13)
    o=pd.read_csv(RESULTS/'grounding_observations.csv').dropna(subset=['dist','dist0','mm_per_px'])
    for k,c,label in [('dist0',gray,'Shifted time'),('dist',red,'Cited time')]:
        z=o[k]*o.mm_per_px
        a.hist(z,bins=np.geomspace(.8,480,38),histtype='step',color=c,label=label,lw=1.4)
        a.axvline(z.median(),ls='--',lw=.8,color=c)
    a.set_xscale('log')
    a.set_xticks([1,3,10,30,100,300],['1','3','10','30','100','300'])
    a.set_xlabel('Distance to nearest tip (mm)')
    a.set_ylabel('Observations')
    a.set_title('Cited points track instruments',loc='left')
    a.legend(frameon=False,loc='upper left',fontsize=8,handlelength=1)
    m=data['ground.distance.planned']
    a.text(.99,.85,"Ratio %.2f\n[%.2f, %.2f]"%(m['value'],m['ci_low'],m['ci_high']),ha='right',va='top',transform=a.transAxes,fontsize=8)
    a=f.add_axes([.657,.108,.316,.213])
    f.text(.454,.38,'c',weight='bold',size=13)
    names=['Respect for tissue','Time and motion','Instrument handling','Suture handling','Flow of operation','Knowledge of procedure','Overall performance','Final product']
    order=sorted(range(8),key=lambda i:-val('profile.gpt.'+ITEMS[i]))
    a.axvline(0,lw=.8,color='0.65')
    for i,j in enumerate(order):
        k=ITEMS[j]
        human=[val('profile.'+r+'.'+k) for r in 'ABC']
        a.plot([min(human),max(human)],[i,i],lw=4,color='#bdbdbd',solid_capstyle='round')
        a.plot(val('profile.gpt.'+k),i,'o',color=red,ms=6)
    a.set_yticks(range(8),[names[i] for i in order])
    a.invert_yaxis()
    a.tick_params(axis='y',length=0)
    a.set_xlim(-.2,.6)
    a.set_xlabel('Relative item correlation (r)')
    a.set_title('Matched item profiles',pad=20,loc='left')
    a.legend([a.lines[2],a.lines[1]],['GPT vs two','Human range'],frameon=False,loc='lower left',bbox_to_anchor=(-.07,.96),ncol=2,fontsize=8,columnspacing=1,handlelength=1)
    save(f,'fig3_grounding',1201)

def viewing():
    f=panel(2799,1168)
    keys=['F','C','W','main','M']
    labels=['Last 3\nframes','32\nframes','120\nframes','Video\ntool','ID\nblurred']
    for i,(metric,title,ylabel,ylim) in enumerate([('r','Correlation with the raters','Pearson r',(.50,1)),('partial','Beyond count and status','Partial rank correlation',(-.1,.91))]):
        a=f.add_axes([.083+.49*i,.265,.4,.63])
        f.text(.013+.49*i,.92,'ab'[i],weight='bold',size=14)
        a.set_title(title,loc='left')
        a.axhline(0,color='0.6',lw=.8)
        for j,arm in enumerate(keys):
            k='test.'+('gpt' if arm=='main' else arm)+'.'+metric
            c=gray if j<3 else red
            a.errorbar(j,val(k),yerr=error(k),fmt='o',ms=7,color=c,mew=1.4,mfc='white' if arm=='M' else c,lw=1.6)
            a.text(j+.12,val(k),f'{val(k):.2f}',va='center',fontsize=9)
        a.set_xticks(range(5),[label+'\n%.0fk tok\n$%.2f'%(val('view.'+k+'.inputs')/1000,val('view.'+k+'.cost')) for k,label in zip(keys,labels)])
        a.set(xlim=(-.5,4.75),ylim=ylim,ylabel=ylabel)
    save(f,'figS3_viewing')


def edits():
    f=panel(2790,1233)
    w=pd.read_csv(RESULTS/'causal_per_video.csv')
    a=f.add_axes([.11,.19,.335,.664])
    f.text(.015,.91,'a',weight='bold',size=13)
    f.text(.495,.91,'b',weight='bold',size=13)
    a.set_title('Score after cutting 20% of the video',loc='left')
    a.set_ylabel('Change in GRS from intact video')
    a.axhline(0,color='.6',ls='--',lw=.8)
    a.plot((w[['NEG','RAND','POS']].values-w.FULL.values[:,None]).T,color='0.86',lw=.9)
    for j,(arm,c) in enumerate(zip(['NEG','RAND','POS'],[orange,gray,blue])):
        k='edits.'+arm+'_main'
        a.errorbar(j,val(k),yerr=error(k),fmt='o',color=c,lw=2,ms=7)
        a.text(j+.12,val(k),f'{val(k):+.2f}',va='center',size=9)
    a.set_xticks(range(3),['Criticised\ncut','Random\ncut','Praised\ncut'])
    a.set_xlim(-.4,2.76)
    a=f.add_axes([.718,.19,.25,.664])
    a.axvline(0,color='.65',lw=.8)
    a.set_title('Item changes')
    for k,c,m in [('POS',blue,'s'),('NEG',orange,'o')]:
        a.plot([val('edits.'+k+'.'+i) for i in ITEMS],range(8),m,color=c,ms=6)
    a.set_yticks(range(8),['Respect for tissue','Time and motion','Instrument handling','Suture handling','Flow of operation','Knowledge of procedure','Overall performance','Final product'])
    a.set_ylim(7.6,-1.5)
    a.set_xlim(-.43,.43)
    a.tick_params(axis='y',length=0)
    a.set_xlabel('Item change vs random cuts')
    a.text(-.23,-.9,'Praised',color=blue,ha='center',size=9)
    a.text(.23,-.9,'Criticised',color=orange,ha='center',size=9)
    save(f,'fig4_editing')

def labels():
    # Keep the original flow diagram, scatter points and Figure 1b; relabel titles only.
    from matplotlib.font_manager import findfont
    from PIL import ImageDraw,ImageFont
    for file,box,label,size in [
        ('figS1_flow',(94,856,682,920),'and settings (49 calls)',42),
        ('figS2_scores',(1495,0,2560,100),'Count + training status',52),
        ('fig1_overview',(1350,30,2601,96),'Same 5\u00bd stitches after training, different ratings',50)]:
        path=P/(file+'.png')
        im=Image.open(path).convert('RGBA')
        draw=ImageDraw.Draw(im)
        draw.rectangle(box,fill='white')
        draw.text(((box[0]+box[2])/2,(box[1]+box[3])/2),label,font=ImageFont.truetype(findfont('DejaVu Sans'),size),anchor='mm',fill='black')
        im.save(path,dpi=(300,300))

if __name__=='__main__':
    if 'all.four.partial' not in data:raise SystemExit('Run the full analysis with --features before rendering Fig 2.')
    overview()
    forest()
    grounding()
    edits()
    viewing()
    labels()

