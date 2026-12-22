"""Draws the figures of the paper and of the extended analyses from the files in results/.

    python code/paper_figures.py [/path/to/OSATS.xlsx]

Figures 1 and 3 show single videos' ratings and stitch counts, so they need your own copy of the label file. Without it the
other figures are drawn and these two are left as they are. Supplementary Figure S3 is kept artwork (paper/fig3a_artwork.png),
because it was drawn from the instrument tracks, which are not in this release.
"""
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
def later():
    """Gemini 4 Carbon (Addendum J) and the retrained models over 126 videos (Addendum I), from their own result files."""
    out={}
    def load(name):
        f=RESULTS/name
        return json.loads(f.read_bytes()) if f.exists() else {}
    arm,leak,tr=load('gemini_arm.json'),load('gemini_leakage.json').get('gemini-4-carbon',{}),load('sota_126.json')
    for new,part,old in [('all.gem.partial','V','gemini.partial'),('test.gem.partial','V','gemini.test_split'),('rep.gem.partial','V','gemini.replication'),
                         ('all.gem.matched','V','gemini.matched'),('test.gem.r','V','gemini.test.r'),('test.gemW.partial','W','gemini.partial'),('test.gemW.r','W','gemini.r')]:
        if part in arm:out[new]=arm[part][old]
    for new,part in [('test.gemM','blurred_identifier'),('test.gemF','last_three_frames')]:
        for m in ('partial','r'):
            if 'other.'+m in leak.get(part,{}):out[f'{new}.{m}']=leak[part]['other.'+m]
    for m in ('I3D','SP'):
        if m+'.main' in tr:out[f'all.{m}.partial']=tr[m+'.main'];out[f'all.{m}.rho']=tr[m+'.rho']
    same=load('gemini_paper_numbers.json')                    # paper_numbers.py run on Gemini's replies
    if 'all.gpt.rho' in same:out['all.gem.rho']=same['all.gpt.rho']
    out.update({'gem2.'+k:same[k] for k in ('all.flex','all.cells','all.arm','all.counts','motion.partial','strata.dynamic') if k in same})
    return out
data.update(later())
extra=json.loads((RESULTS/'gemini_extra.json').read_bytes()) if (RESULTS/'gemini_extra.json').exists() else {}   # Gemini's cited points
def val(k):return data[k]['value']
def error(k):
    d=data[k]
    return [[d['value']-d['ci_low']],[d['ci_high']-d['value']]]
gpt='#d97b00'   # GPT-6.3 Astra
gray='#858585'
praise='#1b7837'   # footage the model praised
gem='#3d6fb6'    # Gemini 4 Carbon
crit='#7b3294'     # footage the model criticised
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.8,'axes.titlesize':11,'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9})
def panel(w,h):return plt.figure(figsize=(w/300,h/300),dpi=300)
def save(fig,name,art=None,cut=None):
    """Save at 300 dpi; art pastes a preserved artwork file at the top; cut removes a blank band of rows."""
    path=P/(name+'.png')
    fig.canvas.draw()
    im=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).copy()
    if art:
        with Image.open(P/art) as old:
            assert old.width==im.width
            im.paste(old.convert(im.mode),(0,0))
    if cut:
        a=np.asarray(im)
        assert (a[cut[0]:cut[1],:,:3]>=250).all(), 'band to cut is not blank'
        im=Image.fromarray(np.concatenate([a[:cut[0]],a[cut[1]:]]))
    im.save(path,dpi=(300,300))
    plt.close(fig)

SMALL={'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':8,'legend.fontsize':7.5}
STUDENTS=[('Student A',35.7,32.0,21.0,
           ('3.5\u20137.5 s','The first needle pass crosses the incision in one controlled movement, with little visible displacement of the pad and no apparent tearing.'),
           ('0\u20135.5 s','Holds the needle driver in a stable tripod grip with thumb and ring finger partially in the rings and index finger extended along the shank to guide the jaws.')),
          ('Student B',23.3,24.0,19.0,
           ('0\u20138.7 s','The driver repeatedly changes angle and opens and closes around the needle at the first entry site, with little initial advancement.'),
           ('4.3\u20138.7 s','Inserts thumb and fingers deep past the knuckles into the needle driver rings, causing awkward wrist flexion and ulnar deviation while driving the needle.'))]
ORANGE_TEXT='#a65e00'

def overview(points):
    """Figure 1: the question. Needs the raters' mean and the stitch count of the 126 videos."""
    import textwrap
    from matplotlib import patheffects
    from matplotlib.patches import FancyBboxPatch
    y=np.array(points['grs3'])/3;x=np.array(points['s2'])/2;after=np.arange(len(x))%2==1
    W,H=6.8,3.42
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(W,H),dpi=400)
        head=lambda l,X,t:(f.text(X,.945,l,weight='bold',size=10.5,va='baseline'),f.text(X+.026,.945,t,size=9,va='baseline'))
        # a, stitches against the raters' score
        head('a',.004,'More stitches, higher score')
        a=f.add_axes([.072,.135,.335,.76])
        jit=np.random.default_rng(3).uniform(-.09,.09,len(x))
        a.plot([0,8],[9.01,9.01+3.57*8],color='0.72',lw=1.1,ls='--',zorder=1)
        a.plot((x+jit)[~after],y[~after],'o',ms=3.4,color='#a9a9a9',mec='white',mew=.3,label='before training')
        a.plot((x+jit)[after],y[after],'s',ms=3.3,color='#4a4a4a',mec='white',mew=.3,label='after training')
        for n,l in [('A',101),('B',95)]:
            a.plot((x+jit)[l],y[l],'o',ms=9,mfc='none',mec='black',mew=1.1)
            a.annotate(n,((x+jit)[l],y[l]),xytext=(-13,0),textcoords='offset points',va='center',weight='bold',size=9.5,path_effects=[patheffects.withStroke(linewidth=2.2,foreground='white')])
        a.set(xlim=(0,8),ylim=(7,40),yticks=[10,20,30,40],xlabel='Stitches completed in 5 minutes',ylabel='Raters\u2019 score (8\u201340 points)')
        a.legend(frameon=False,loc='lower right',handletextpad=.2,borderaxespad=.1,labelspacing=.3)
        # b, two students with the same count, and one comment from each model on the first needle pass
        head('b',.442,'Same count, 12 points apart')
        c=f.add_axes([0,0,1,1]);c.axis('off');c.set(xlim=(0,W),ylim=(0,H))
        X,w,h=3.03,3.7,1.47
        for Y,(name,r,g1,g2,o1,o2) in zip([1.63,.05],STUDENTS):
            c.add_patch(FancyBboxPatch((X+.04,Y+.04),w-.08,h-.08,boxstyle='round,pad=.04,rounding_size=.06',fc='#f7f7f7',ec='#c4c4c4',lw=.8))
            top=Y+h-.165
            c.text(X+.1,top,name,weight='bold',size=9,va='center')
            for x0,lab,v,col in [(.98,'Raters',r,'black'),(1.78,'GPT-6.3',g1,ORANGE_TEXT),(2.68,'Gemini 4',g2,gem)]:
                tx=c.text(X+x0,top,lab,size=8,va='center',color=col)
                c.text(X+x0+{'Raters':.41,'GPT-6.3':.49,'Gemini 4':.54}[lab],top,f'{v:.1f}',size=8,va='center',weight='bold',color=col)
            for y0,lab,(when,obs),col in [(top-.2,'GPT-6.3',o1,ORANGE_TEXT),(top-.755,'Gemini 4',o2,gem)]:
                c.text(X+.1,y0,lab+', '+when,size=6.9,va='center',color=col)
                c.text(X+.1,y0-.07,'\n'.join(textwrap.wrap('\u201c'+obs+'\u201d',63)),size=7.2,va='top',linespacing=1.22)
        f.savefig(P/'fig1_question.png',dpi=400);plt.close(f)

def beyond():
    """Figure 2: the usual measure next to the beyond-count correlation (BCC), and a human rater on the same footing."""
    dark='#5a5a5a';light='#a6a6a6'
    lines=[('Baseline (stitch count\nand training status)','status_count',light),('GPT-6.3','gpt',gpt),('Gemini 4','gem',gem),('I3D, trained','I3D',dark),('Surg-Pico, trained','SP',dark)]
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(6.8,2.7),dpi=400)
        def rows(a,items):
            for q,k,c,filled in items:
                d=data[k]
                a.errorbar(d['value'],q,xerr=error(k),fmt='o',ms=5.5,color=c,mfc=c if filled else 'white',mew=1.3,lw=1.7,zorder=3)
                a.text(1.03,q,f"{d['value']:.2f}",transform=a.get_yaxis_transform(),va='center',size=8)
        def panel_(l,x,left,width,title):
            a=f.add_axes([left,.205,width,.575]);f.text(x,.945,l,weight='bold',size=10.5,va='baseline');f.text(x+.026,.945,title,size=9,va='baseline')
            a.tick_params(axis='y',length=0);return a
        a=panel_('a',.004,.215,.17,'Usual measure (rank correlation)')
        top=json.loads((RESULTS/'ceilings.json').read_bytes())['all.grs_ceiling']
        for ax,c in ((a,top),):
            c=c['value'] if isinstance(c,dict) else c
            ax.axvline(c,color='0.45',lw=1,ls=(0,(3,2)));ax.text(c,-.72,'estimated\nmaximum',ha='center',va='bottom',size=7,color='0.35',linespacing=1.05)
        rows(a,[(q,f'all.{k}.rho',c,True) for q,(n,k,c) in enumerate(lines)])
        a.set_yticks(range(5),[l[0] for l in lines])
        a.set(xlim=(0,1.05),ylim=(4.55,-.65),xticks=[0,.5,1],xticklabels=['0','0.5','1'],xlabel='Rank correlation with\nthe raters\u2019 total score')
        b=panel_('b',.455,.48,.19,'Beyond the stitch count')
        lim=data['reliability.approx_ceiling']
        b.axvline(lim['value'],color='0.45',lw=1,ls=(0,(3,2)));b.text(lim['value'],-.72,'estimated\nmaximum',ha='center',va='bottom',size=7,color='0.35',linespacing=1.05);b.axvline(0,color='0.6',lw=.8)
        rows(b,[(q,f'all.{k}.partial',c,True) for q,(n,k,c) in enumerate(lines)])
        b.set_yticks(range(5),['']*5);b.set(xlim=(-.2,.95),ylim=(4.55,-.65),xticks=[0,.25,.5,.75],xticklabels=['0','0.25','0.5','0.75'],xlabel='Beyond-count\ncorrelation (BCC)')
        c=panel_('c',.745,.835,.115,'Next to a human rater')
        c.axvline(0,color='0.6',lw=.8)
        rows(c,[(1,'all.gpt.matched',gpt,True),(2,'all.gem.matched',gem,True),(3,'all.rater.matched','black',False)])
        c.set_yticks([1,2,3],['GPT-6.3','Gemini 4','One rater']);c.set(xlim=(-.05,.6),ylim=(4.55,-.65),xticks=[0,.5],xticklabels=['0','0.5'],xlabel='BCC against the\nother two raters')
        f.savefig(P/'fig2_beyond_count.png',dpi=400);plt.close(f)

def adjustments():
    """Extended analyses: BCC when the count is removed in other ways, for both models (126 videos unless noted)."""
    lines=[('BCC as in the paper','all.gpt.partial','all.gem.partial'),('Flexible curve in stitch count','all.flex','gem2.all.flex'),
           ('A separate level for every\ncount, status and set','all.cells','gem2.all.cells'),('Curve, and the teaching method','all.arm','gem2.all.arm'),
           ('Curve, and the model\u2019s own counts','all.counts','gem2.all.counts'),('Curve, and instrument\nmovement (119 videos)','motion.partial','gem2.motion.partial'),
           ('Only videos with the same count\nand status (98 videos)','strata.dynamic','gem2.strata.dynamic')]
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(6.8,3.2),dpi=400)
        a=f.add_axes([.37,.14,.4,.78]);a.axvline(0,color='0.6',lw=.8)
        for q,(n,k1,k2) in enumerate(lines):
            for dy,k,c,m,X in [(-.17,k1,gpt,'o',1.03),(.17,k2,gem,'s',1.03)]:
                if k not in data:continue
                d=data[k];a.errorbar(d['value'],q+dy,xerr=error(k),fmt=m,ms=4.6,color=c,lw=1.5)
                a.text(X,q+dy*1.15,f"{d['value']:.2f} [{d['ci_low']:.2f}, {d['ci_high']:.2f}]".replace('-','\u2212'),transform=a.get_yaxis_transform(),va='center',size=7.2,color='#a65e00' if c==gpt else gem)
        a.set_yticks(range(len(lines)),[l[0] for l in lines]);a.tick_params(axis='y',length=0)
        a.set(xlim=(-.05,.85),ylim=(len(lines)-.5,-.6),xlabel='Agreement beyond the count')
        for m,c,n in [('o',gpt,'GPT-6.3'),('s',gem,'Gemini 4')]:a.plot([],[],m,color=c,ms=4.6,label=n)
        a.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.01,.985),ncol=2,handletextpad=.2,columnspacing=1.2,borderaxespad=0)
        f.savefig(P/'extended_adjustments.png',dpi=400);plt.close(f)

def verdicts():
    """Figure 4: Gemini's verdict where GPT-6.3 criticised or praised, on the same moment and in similar students' videos (Addendum K)."""
    q=json.loads((RESULTS/'addendum_k.json').read_bytes())['moments']['plain'];dark='#333333'
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(3.35,1.62),dpi=400);a=f.add_axes([.2,.236,.475,.727])
        for k,c,tone,mk,ls,label in [('control',gray,'0.4','s','--','similar\nstudents\u2019 videos'),('real',dark,dark,'o','-','same moment')]:
            v=[q[n][k] for n in ('critical_where_criticised','critical_where_praised')];y=[d['value'] for d in v]
            a.errorbar([0,1],y,yerr=[[d['value']-d['ci_low'] for d in v],[d['ci_high']-d['value'] for d in v]],color=c,marker=mk,ls=ls,ms=5,lw=1.4,elinewidth=1.6)
            a.text(-.1,y[0],f'{y[0]:.0f}%',ha='right',va='center',size=8,color=tone)
            a.text(1.1,y[1],f'{y[1]:.0f}%',ha='left',va='center',size=8,color=tone);a.text(1.46,y[1],label,ha='left',va='center',size=8,color=tone)
        a.set_xticks([0,1],['GPT-6.3\ncriticised it','GPT-6.3\npraised it']);a.set(xlim=(-.42,1.35),ylim=(45,100),ylabel='Gemini\u2019s comments\nthat are critical (%)');a.set_yticks([50,60,70,80,90,100])
        f.savefig(P/'fig4_verdicts.png',dpi=400);plt.close(f)

def comments():
    """Figure 5: distance from each cited point to the nearest instrument (both models), and GPT-6.3's score after cutting footage."""
    o=pd.read_csv(RESULTS/'grounding_observations.csv').dropna(subset=['dist','dist0','mm_per_px'])
    bins=np.geomspace(.8,480,30)
    own={'cited':o.dist*o.mm_per_px,'shifted':o.dist0*o.mm_per_px}
    rows=[('a','GPT-6.3\u2019s comments',gpt,{'cited':np.histogram(own['cited'],bins)[0],'shifted':np.histogram(own['shifted'],bins)[0],'median':[own[k].median() for k in ('cited','shifted')]},bins)]
    if extra:rows.append(('b','Gemini 4\u2019s comments',gem,extra['hist'],np.geomspace(.8,480,len(extra['hist']['cited'])+1)))
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(6.8,2.35),dpi=400)
        for n,(l,title,c,h,edges) in enumerate(rows):
            left=.066+.325*n
            a=f.add_axes([left,.205,.265,.615])
            f.text(left-.06,.93,l,weight='bold',size=10.5,va='baseline');f.text(left-.034,.93,title,size=9,va='baseline')
            for k,col,med,ha,shift in [('shifted',gray,h['median'][1],'left',1.09),('cited',c,h['median'][0],'right',.91)]:
                share=100*np.asarray(h[k])/np.sum(h[k])/np.diff(np.log10(edges))*np.log10(480/.8)/29       # percent per bin of equal width
                a.stairs(share,edges,color=col,lw=1.3);a.axvline(med,ls='--',lw=.8,color=col)
                dark=ORANGE_TEXT if col==gpt else col
                a.text(med*shift,23.6,f'{med:.0f} mm',color=dark,ha=ha,va='center',size=8)
            a.text(.02,.72,'at the time\nnamed',transform=a.transAxes,color=ORANGE_TEXT if c==gpt else c,size=7.5,va='center')
            a.text(.98,.72,'at other\ntimes',transform=a.transAxes,color='0.4',size=7.5,va='center',ha='right')
            a.set_xscale('log');a.set_xticks([1,3,10,30,100,300],['1','3','10','30','100','300']);a.minorticks_off()
            a.set(xlim=(.8,480),ylim=(0,25.5),xlabel='Distance to nearest instrument (mm)',ylabel='Comments (%)' if n==0 else '')
        w=pd.read_csv(RESULTS/'causal_per_video.csv')
        a=f.add_axes([.755,.205,.24,.615])
        f.text(.69,.93,'c',weight='bold',size=10.5,va='baseline');f.text(.716,.93,'GPT-6.3 after cutting footage',size=9,va='baseline')
        a.axhline(0,color='.6',ls='--',lw=.8)
        a.plot((w[['NEG','RAND','POS']].values-w.FULL.values[:,None]).T,color='0.86',lw=.8)
        for j,(arm,c) in enumerate(zip(['NEG','RAND','POS'],[crit,gray,praise])):
            k='edits.'+arm+'_main'
            a.errorbar(j,val(k),yerr=error(k),fmt='o',color=c,lw=1.8,ms=5.5,zorder=4)
            a.text(j+.13,val(k)+.12,f'{val(k):+.1f}'.replace('-','\u2212'),va='bottom',size=8,color=c if c!=gray else '0.35',weight='bold',zorder=5)
        a.set_xticks(range(3),['criticised','random','praised']);a.set(xlim=(-.35,2.95),ylim=(-6.4,4.4),xlabel='Moments removed',ylabel='Change in score (points)')
        f.savefig(P/'fig5_comments.png',dpi=400);plt.close(f)

def example():
    """Supplementary Figure S3: GPT-6.3 on one test video (kept artwork, with its blank band removed)."""
    with Image.open(P/'fig3a_artwork.png') as im:
        a=np.asarray(im.convert('RGB'))
    assert (a[420:532]>=250).all(),'band to cut is not blank'
    b=np.concatenate([a[:420],a[532:]]);b[40:100,140:210]=255                    # the panel letter is not needed here
    Image.fromarray(b).save(P/'figS3_example.png',dpi=(300,300))

def calibration():
    """Supplementary Figure S1: how many rated videos the linear regression needs (Addendum G)."""
    g=json.loads((RESULTS/'addendum_g.json').read_bytes());ks=[6,10,20,40,80]
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(3.6,2.5),dpi=400);a=f.add_axes([.14,.17,.83,.79]);h=[]
        for m,c,mk,sc,lab in [('linear',gpt,'o',1/1.06,'linear regression'),('shift',gray,'s',1.06,'constant shift only')]:
            q=[g[f'calib.{m}.k{k}.mae'] for k in ks];med=np.array([v['median'] for v in q])
            h.append(a.errorbar(np.array(ks)*sc,med,yerr=[med-[v['p2_5'] for v in q],[v['p97_5'] for v in q]-med],fmt=mk+'-',color=c,ms=4,lw=1.1,elinewidth=1.1,label=lab))
        h.append(a.axhline(g['calib.none.mae'],color=gpt,ls='--',lw=.9,label='no regression'))
        h.append(a.axhline(val('test.status_count.mae'),color='#333333',ls=':',lw=1.1,label='baseline'))
        a.legend(handles=h,loc='upper right',frameon=False,handlelength=1.6,borderaxespad=.2)
        a.set_xscale('log');a.set_xticks(ks,[str(k) for k in ks]);a.minorticks_off()
        a.set(xlim=(4.8,100),ylim=(1.9,4.7),xlabel='Rated videos used for the regression',ylabel='Average error (points)')
        f.savefig(P/'figS1_calibration.png',dpi=400);plt.close(f)

def viewing():
    """Extended analyses: both models when they are given less of the video."""
    f=panel(2799,1168)
    keys=['F','C','W','main','M']
    second={'F':'gemF','W':'gemW','main':'gem','M':'gemM'}        # Gemini 4 Carbon in the same conditions
    pair='test.gem.partial' in data
    labels=['Last 3\nframes','32\nframes','120\nframes','Own\nviewing','ID\nblurred']
    for i,(metric,title,ylabel,ylim) in enumerate([('r','Correlation with the raters','Pearson r',(.50,1)),('partial','Beyond the count','BCC',(-.1,.91))]):
        a=f.add_axes([.083+.49*i,.265,.4,.63])
        f.text(.013+.49*i,.92,'ab'[i],weight='bold',size=14)
        a.set_title(title,loc='left')
        a.axhline(0,color='0.6',lw=.8)
        for j,arm in enumerate(keys):
            k='test.'+('gpt' if arm=='main' else arm)+'.'+metric
            c=gray if j<3 else gpt
            if pair:c=gpt
            above=lambda x,k:a.text(x,data[k]['ci_high']+.012*(ylim[1]-ylim[0]),f'{val(k):.2f}',ha='center',va='bottom',fontsize=8.5)
            x=j-.22*pair
            a.errorbar(x,val(k),yerr=error(k),fmt='o',ms=6 if pair else 7,color=c,mew=1.4,mfc='white' if arm=='M' else c,lw=1.6)
            if pair:above(x,k)
            else:a.text(j+.12,val(k),f'{val(k):.2f}',va='center',fontsize=9)
            g='test.'+second.get(arm,'none')+'.'+metric
            if pair and g in data:
                a.errorbar(j+.22,val(g),yerr=error(g),fmt='s',ms=5.5,color=gem,mew=1.4,mfc='white' if arm=='M' else gem,lw=1.6)
                above(j+.22,g)
        a.set_xticks(range(5),[label+'\n%.0fk tok\n$%.2f'%(val('view.'+k+'.inputs')/1000,val('view.'+k+'.cost')) for k,label in zip(keys,labels)])
        a.set(xlim=(-.5,4.75),ylim=ylim,ylabel=ylabel)
        if pair and i==0:
            for m,c,n in [('o',gpt,'GPT-6.3'),('s',gem,'Gemini 4 Carbon')]:a.plot([],[],m,color=c,ms=5.5,label=n)
            a.legend(frameon=False,loc='lower right',fontsize=9,handletextpad=.2,borderaxespad=.2)
    save(f,'extended_viewing')


def edits():
    """Extended analyses: the editing test, total score and single items."""
    f=panel(2790,1233)
    w=pd.read_csv(RESULTS/'causal_per_video.csv')
    a=f.add_axes([.11,.19,.335,.664])
    f.text(.015,.91,'a',weight='bold',size=13)
    f.text(.495,.91,'b',weight='bold',size=13)
    a.set_title('Score after cutting 20% of the video',loc='left')
    a.set_ylabel('Change in score (points)')
    a.axhline(0,color='.6',ls='--',lw=.8)
    a.plot((w[['NEG','RAND','POS']].values-w.FULL.values[:,None]).T,color='0.86',lw=.9)
    for j,(arm,c) in enumerate(zip(['NEG','RAND','POS'],[crit,gray,praise])):
        k='edits.'+arm+'_main'
        a.errorbar(j,val(k),yerr=error(k),fmt='o',color=c,lw=2,ms=7)
        a.text(j+.12,val(k),f'{val(k):+.2f}'.replace('-','\u2212'),va='center',size=9,bbox=dict(fc='white',ec='none',pad=1,alpha=.85))
    a.set_xticks(range(3),['criticised\nmoments','random\nmoments','praised\nmoments'])
    a.set_xlim(-.4,2.76)
    a=f.add_axes([.718,.19,.25,.664])
    a.axvline(0,color='.65',lw=.8)
    a.set_title('All eight items move together',loc='left')
    for k,c,m in [('POS',praise,'s'),('NEG',crit,'o')]:
        a.plot([val('edits.'+k+'.'+i) for i in ITEMS],range(8),m,color=c,ms=6)
    a.set_yticks(range(8),['Respect for tissue','Time and motion','Instrument handling','Suture handling','Flow of operation','Knowledge of procedure','Overall performance','Final product'])
    a.set_ylim(7.6,-1.5)
    a.set_xlim(-.43,.43)
    a.tick_params(axis='y',length=0)
    a.set_xlabel('Change compared with random cuts')
    a.text(-.23,-.9,'Praised',color=praise,ha='center',size=9)
    a.text(.23,-.9,'Criticised',color=crit,ha='center',size=9)
    save(f,'extended_editing')

def addendum_g():
    """Extended analyses: BCC of single items (Addendum G), and left-over scores against instrument movement for the raters and three models."""
    g=json.loads((RESULTS/'addendum_g.json').read_bytes());m=json.loads((RESULTS/'trained_extras.json').read_bytes())['motion']['all']
    dark='#333333'
    ci=lambda v:[[v['value']-v['ci_low']],[v['ci_high']-v['value']]]
    with plt.rc_context(SMALL):
        f=plt.figure(figsize=(6.8,2.7),dpi=400)
        for x,l,title in [(.005,'a','BCC of each item, GPT-6.3 (126 videos)'),(.52,'b','Left-over scores and movement (119 videos)')]:
            f.text(x,.935,l,weight='bold',size=10.5);f.text(x+.027,.935,title,size=9)
        a=f.add_axes([.215,.17,.26,.7])
        names=['Respect for tissue','Time and motion','Instrument handling','Suture handling','Flow of operation','Knowledge (control)','Overall performance','Quality of final product']
        a.axvline(0,color='.65',lw=.8)
        for i,k in enumerate(ITEMS):
            v=g['all.item.'+k]
            a.errorbar(v['value'],i,xerr=ci(v),fmt='o',color=gpt,mfc='white' if k=='KNOWLEDGE' else gpt,mew=1.2,ms=4.6,lw=1.3)
        a.set_yticks(range(8),names);a.tick_params(axis='y',length=0)
        a.set(ylim=(7.6,-.6),xlim=(-.1,.7),xticks=[0,.2,.4,.6],xlabel='BCC')
        a=f.add_axes([.645,.17,.34,.7]);a.axvline(0,color='.65',lw=.8)
        who=[('grs','raters',dark,'o',dark),('gpt','GPT-6.3',gpt,'s',gpt),('I3D','I3D',gray,'^',gray),('SP','Surg-Pico',gray,'D','white')]
        for n,(k,lab,c,mk,fill) in enumerate(who):
            for i,q in enumerate(['moves','path_1s_mm','mean_speed','idle_frac']):
                v=m[f'{k}.{q}']
                a.errorbar(v['value'],i+(n-1.5)*.19,xerr=ci(v),fmt=mk,color=c,mfc=fill,mew=1,ms=4,lw=1.1,label=lab if i==0 else None)
        a.legend(frameon=False,loc='upper right',handletextpad=.3,borderaxespad=0,labelspacing=.25,bbox_to_anchor=(1.02,1.02))
        a.set_yticks(range(4),['Movements','Path length','Mean speed','Time still']);a.tick_params(axis='y',length=0)
        a.set(ylim=(3.5,-.5),xlim=(-.6,.75),xticks=[-.4,0,.4],xlabel='Correlation with the left-over score')
        f.savefig(P/'extended_addendum_g.png',dpi=400);plt.close(f)

def flow():
    """Supplementary Figure S2: videos and model runs."""
    f=panel(2879,1500)
    a=f.add_axes([0,0,1,1]);a.set(xlim=(0,2879),ylim=(1500,0));a.axis('off')
    from matplotlib.patches import FancyBboxPatch
    pale='#fdeedd';edge='#666666'
    def box(x,y,w,h,fill):a.add_patch(FancyBboxPatch((x+14,y+14),w-28,h-28,boxstyle='round,pad=14,rounding_size=18',fc=fill,ec=edge,lw=1.2))
    def arrow(x0,y0,x1,y1):a.annotate('',(x1,y1),(x0,y0),arrowprops=dict(arrowstyle='-|>',color=edge,lw=1.3,shrinkA=0,shrinkB=0,mutation_scale=11))
    box(930,60,1019,170,'#f2f2f2')
    a.text(1440,145,'AIxSuture: 314 videos, 157 students\n(before and after a training course)',ha='center',va='center',weight='bold',size=9.5)
    W,X=640,[65,768,1471,2174]
    head=[('Development\n10 videos, 10 students','white'),('Official test split\n46 videos, 23 students',pale),('Replication set\n80 videos, 40 students',pale),('Not scored\n178 train/val videos','#f2f2f2')]
    body=[[('GPT-6.3 Astra',['choosing the prompt and','settings (49 calls):','high or medium effort, with','or without the counts request;','memorisation probes']),
           ('Gemini 4 Carbon',['one trial call'])],
          [('GPT-6.3 Astra',['46 main runs','10 repeat runs','10 identifier-blurred runs','later: identifier blurred, 46','viewing conditions, 3 \u00d7 46','editing test, 11 videos \u00d7 3']),
           ('Gemini 4 Carbon',['46 main runs','identifier blurred, 46','120 frames, 46','last three frames, 46'])],
          [('GPT-6.3 Astra',['80 main runs','editing test, 9 videos \u00d7 3']),('Gemini 4 Carbon',['80 main runs']),
           ('Used for',['replication of the main result;','with the test split (63 pairs),','improvement within students','and agreement as a rater'])],
          [('Used for',['with the other train/val videos,','fitting the baseline and the','video probes, and training','the trained video models'])]]
    for x,(t,fill),parts in zip(X,head,body):
        box(x,340,W,196,fill);a.text(x+W/2,438,t,ha='center',va='center',weight='bold',size=9.2)
        box(x,610,W,830,'white')
        arrow(1440,232,x+W/2,336);arrow(x+W/2,540,x+W/2,604)
        n=sum(1+len(l) for _,l in parts)
        y=610+415-(n*58+(len(parts)-1)*44)/2+29
        for title,lines in parts:
            a.text(x+W/2,y,title,ha='center',va='center',size=8.6,weight='bold',color={'GPT-6.3 Astra':'#a65e00','Gemini 4 Carbon':gem}.get(title,'black'));y+=58
            for l in lines:a.text(x+W/2,y,l,ha='center',va='center',size=8.4);y+=58
            y+=44
    save(f,'figS2_flow')

def scores(points):
    """Figure 3: scores against the raters' mean on the 46 test videos. Needs the dataset's ratings."""
    x=np.array(points['grs']);after=np.array(points['after'])==1
    f=panel(2790,1060)
    for n,(k,title,ylabel) in enumerate([('gpt','GPT-6.3: right order,\ntoo narrow a range','GPT-6.3\u2019s score (points)'),('gem','Gemini 4: far too strict\n','Gemini 4\u2019s score (points)'),('cs','Baseline: stitch count and\ntraining status','Baseline\u2019s prediction (points)')]):
        a=f.add_axes([.062+.325*n,.165,.262,.675])
        f.text(.012+.325*n,.915,'abc'[n],weight='bold',size=12)
        a.set_title(title,loc='left',fontsize=10)
        for lo,hi,lab,tx in [(6,16,'novice',11),(24,40,'proficient',32)]:
            a.axvspan(lo,hi,color='#f0f0f0',lw=0,zorder=0);a.text(tx,38.6,lab,ha='center',va='center',size=8,color='0.4')
        a.plot([6,40],[6,40],ls='--',color='0.6',lw=1)
        y=np.array(points[k])
        a.plot(x[~after],y[~after],'o',color='#999999',ms=4.2,label='before training')
        a.plot(x[after],y[after],'s',color='#4a4a4a',ms=4,label='after training')
        if k in points['cal']:
            b,c=points['cal'][k];e=np.array([6.,40.])         # the map gives the raters' score for a model score; drawn as model score against raters
            a.plot(e,(e-c)/b,color=gpt if k=='gpt' else gem,lw=1.5,label='regression')
        off='off by %.1f points'%np.abs(x-y).mean()
        if k in points['cal']:off+='\n(%.1f after regression)'%np.abs(x-(points['cal'][k][0]*y+points['cal'][k][1])).mean()
        a.text(39,7.2,off,ha='right',va='bottom',size=8.5)
        a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.01,.945),fontsize=8,handlelength=1.2,labelspacing=.3,borderaxespad=.1)
        a.set(xlim=(6,40),ylim=(6,40),xticks=range(10,41,10),yticks=range(10,41,10),xlabel='Raters\u2019 score (points)',ylabel=ylabel)
    save(f,'fig3_scores')

def points(labels):
    """Raters' scores, stitch counts and model scores per video, in the order of paper_numbers.py."""
    from gemini_replies import replies
    from merge_labels import merge
    from paper_numbers import scores as items
    d,_,_=merge(labels);t=d.iloc[:46]
    got=replies(ROOT/'outputs_gemini');gem=np.array([items(got['V',v]).sum() for v in d.index])
    cal={k:[float(c) for c in np.polyfit(x[46:],d.grs[46:],1)] for k,x in (('gpt',d.gpt.to_numpy()),('gem',gem))}
    return {'all':{'grs3':d[['rA','rB','rC']].sum(axis=1).tolist(),'s2':(2*d.sutures).tolist()},
            'test':{'grs':t.grs.tolist(),'gpt':t.gpt.tolist(),'gem':gem[:46].tolist(),'cs':t.status_count.tolist(),'after':t.time.tolist(),'cal':cal}}

if __name__=='__main__':
    import sys
    given=sys.argv[1] if len(sys.argv)>1 else None
    if given:
        q=json.loads(Path(given).read_bytes()) if given.endswith('.json') else points(given)      # a .json file holds the same points, already exported
        overview(q['all']);scores(q['test'])
    beyond();verdicts();comments()                            # paper
    calibration();flow();example()                            # supplement
    adjustments();viewing();edits();addendum_g()   # extended analyses
