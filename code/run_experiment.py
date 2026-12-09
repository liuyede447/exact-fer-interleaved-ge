"""Stationary GE channel, rectangular block interleaving, exhaustive theory.
Run: python run_experiment.py. No downloads; outputs are deterministic.
"""
from pathlib import Path
import csv, json, time, hashlib, sys
import numpy as np
import scipy
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
P = .015
PG, PB = .001, .30
PI = (P-PG)/(PB-PG)
DEPTHS = 2**np.arange(11)
LENGTHS = [4,16,64,256]
SEEDS = 24
NWORDS = 131072
DATA = [2,4,5,6]
MASKS = ((np.arange(128)[:,None] >> np.arange(7)) & 1).astype(np.uint8)
WEIGHTS = 2**np.arange(7)

def decode(c):
    c = c.copy()
    syndrome = np.bitwise_xor.reduce(c * np.arange(1,8,dtype=np.uint8),axis=1)
    rows = np.flatnonzero(syndrome)
    c[rows,syndrome[rows]-1] ^= 1
    return c[:,DATA]

def encode(u):
    c = np.zeros((len(u),7),dtype=np.uint8)
    c[:,DATA] = u
    c[:,0] = u[:,0]^u[:,1]^u[:,3]
    c[:,1] = u[:,0]^u[:,2]^u[:,3]
    c[:,3] = u[:,1]^u[:,2]^u[:,3]
    return c

RESIDUAL = decode(MASKS)
BITLOSS = RESIDUAL.sum(axis=1)
CWLOSS = BITLOSS > 0

def parameters(L):
    b = 1/L
    a = PI*b/(1-PI)
    return a,b,1-a-b

def theory(D,L=None,p=P):
    if L is None:
        probs = np.prod(np.where(MASKS,p,1-p),axis=1)
    else:
        a,b,_ = parameters(L)
        transition = np.linalg.matrix_power(np.array([[1-a,a],[b,1-b]]),int(D))
        v = np.tile([1-PI,PI],(128,1))
        for j in range(7):
            emission = np.where(MASKS[:,j,None], [PG,PB], [1-PG,1-PB])
            v *= emission
            if j < 6:
                v = v @ transition
        probs = v.sum(axis=1)
    assert abs(probs.sum()-1)<1e-10
    return float(probs@BITLOSS/4),float(probs@CWLOSS)

def channel(rng,L):
    n = NWORDS*7
    if L is None:
        e = (rng.random(n)<P).astype(np.uint8)
        return e, float('nan'),float('nan'),float('nan')
    a,b,_ = parameters(L)
    first = int(rng.random()<PI)
    # Alternating geometric holding times implement the stationary Markov chain.
    count = max(1024,int(n*2*a*(1-PI)*1.3)+100)
    pieces=[]
    total=0
    offset=0
    while total<n:
        states=(first+offset+np.arange(count))%2
        runs=rng.geometric(np.where(states,b,a))
        pieces.append(np.repeat(states.astype(np.uint8),runs))
        total+=int(runs.sum()); offset+=count
    s=np.concatenate(pieces)[:n]
    e=(rng.random(n)<np.where(s,PB,PG)).astype(np.uint8)
    ga=np.sum((s[:-1]==0)&(s[1:]==1))/np.sum(s[:-1]==0)
    bb=np.sum((s[:-1]==1)&(s[1:]==0))/np.sum(s[:-1]==1)
    return e,float(s.mean()),float(ga),float(bb)

def validate():
    u=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.uint8)
    c=encode(u)
    for mask in MASKS[:]:
        assert np.array_equal(decode(c^mask),u^decode(mask[None,:]))
    for j in range(7):
        q=c.copy();q[:,j]^=1
        assert np.array_equal(decode(q),u)
    assert np.array_equal(decode(c),u)
    for d in DEPTHS:
        x=np.arange(int(d)*7).reshape(int(d),7)
        assert np.array_equal(x.T.ravel().reshape(7,int(d)).T,x)
    for p in [.001,.015,.1,.5]:
        assert abs(theory(1,p=p)[1]-(1-(1-p)**7-7*p*(1-p)**6))<1e-12
    return {'all_16_messages_x_128_error_patterns':'passed',
            'all_single_errors':'passed','interleaver_round_trip':'passed',
            'BSC_codeword_failure_identity':'passed'}

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run():
    start=time.time()
    checks=validate()
    rows=[]
    for li,L in enumerate([None]+LENGTHS):
        name='BSC' if L is None else f'GE{L}'
        for seed in range(SEEDS):
            rng=np.random.default_rng(np.random.SeedSequence([20261025,li,seed]))
            e,occupancy,ahat,bhat=channel(rng,L)
            # Same physical channel trace for every depth: paired comparisons.
            for D in DEPTHS:
                recovered=e.reshape(-1,7,int(D)).transpose(0,2,1).reshape(-1,7)
                idx=recovered@WEIGHTS
                losses=BITLOSS[idx]
                rows.append(dict(channel=name,L=0 if L is None else L,seed=seed,D=int(D),
                    raw_ber=float(e.mean()),ber=float(losses.mean()/4),
                    cwer=float(np.mean(losses>0)),fer128=float(np.mean(losses.reshape(-1,32).sum(axis=1)>0)),
                    bad_occupancy=occupancy,a_hat=ahat,b_hat=bhat))
        print(f'{name}: {SEEDS} seeds finished ({time.time()-start:.1f}s)',flush=True)
    write_csv(OUT/'replicates.csv',rows)
    summary=[]
    for L in [None]+LENGTHS:
        name='BSC' if L is None else f'GE{L}'
        for D in DEPTHS:
            r=[x for x in rows if x['channel']==name and x['D']==D]
            s=dict(channel=name,L=0 if L is None else L,D=int(D))
            for metric in ['raw_ber','ber','cwer','fer128']:
                vals=np.array([x[metric] for x in r])
                s[metric]=float(vals.mean())
                s[metric+'_ci95']=float(t.ppf(.975,SEEDS-1)*vals.std(ddof=1)/np.sqrt(SEEDS))
            s['exact_ber'],s['exact_cwer']=theory(D,L)
            summary.append(s)
    write_csv(OUT/'summary.csv',summary)
    paired=[]
    for name in ['BSC']+[f'GE{L}' for L in LENGTHS]:
        for low,high in [(1,32),(32,128),(32,1024)]:
            for metric in ['ber','fer128']:
                x=np.array([r[metric] for r in rows if r['channel']==name and r['D']==low])
                y=np.array([r[metric] for r in rows if r['channel']==name and r['D']==high])
                delta=y-x
                paired.append(dict(channel=name,D_from=low,D_to=high,metric=metric,
                    delta=float(delta.mean()),ci95=float(t.ppf(.975,SEEDS-1)*delta.std(ddof=1)/np.sqrt(SEEDS))))
    write_csv(OUT/'paired_comparisons.csv',paired)
    design=[]
    floor=theory(1)[0]
    for L in LENGTHS:
        candidates=np.arange(1,8193)
        exact=np.array([theory(d,L)[0] for d in candidates])
        for target in [1.10*floor,.003]:
            feasible=np.flatnonzero(exact<=target)
            d=int(candidates[feasible[0]])
            design.append(dict(L=L,target_ber=target,minimum_integer_D=d,buffer_bits=7*d,
                block_transmission_ms_at_1Mbps=7*d/1000,exact_ber=float(exact[d-1]),
                state_residual_correlation=float(parameters(L)[2]**d)))
    write_csv(OUT/'design_thresholds.csv',design)
    checks['theory_vs_mc_max_abs_z']=max(abs(s['ber']-s['exact_ber'])/(s['ber_ci95']/t.ppf(.975,SEEDS-1)) for s in summary)
    metadata=dict(p=P,p_G=PG,p_B=PB,pi_B=PI,seeds=SEEDS,words_per_seed=NWORDS,
        information_bits_per_cell=4*NWORDS*SEEDS,depths=DEPTHS.tolist(),bad_state_lengths=LENGTHS,
        seed_entropy=[20261025,'channel_index','replicate_index'],checks=checks,
        versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__),
        seconds=time.time()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    plot(summary,design)
    print(json.dumps(metadata,indent=2),flush=True)

def plot(summary,design):
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial'],
        'svg.fonttype':'none','pdf.fonttype':42,'font.size':11,'axes.spines.right':False,
        'axes.spines.top':False,'axes.linewidth':1.2,'legend.frameon':False,
        'savefig.dpi':400})
    colors=['#0072B2','#009E73','#E69F00','#CC79A7']
    def get(name,key):return np.array([s[key] for s in summary if s['channel']==name])
    def save(fig,name):
        for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    def label(ax,letter,title):ax.set_title(f'{letter}   {title}',loc='left',fontweight='bold',fontsize=12,pad=12)
    floor=theory(1)[0]
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for L,c in zip(LENGTHS,colors):
        name=f'GE{L}'
        for ax,key,exact in [(axs[0],'ber','exact_ber'),(axs[1],'cwer','exact_cwer')]:
            ax.plot(DEPTHS,get(name,exact),color=c,lw=1.6)
            ax.errorbar(DEPTHS,get(name,key),yerr=get(name,key+'_ci95'),fmt='o',ms=4,color=c,capsize=2,label=f'$L_B={L}$')
    for ax,key in zip(axs,['ber','cwer']):
        ax.errorbar(DEPTHS,get('BSC',key),yerr=get('BSC',key+'_ci95'),fmt='x',ms=4,color='.2',label='BSC simulation')
        ax.axhline(theory(1)[0 if key=='ber' else 1],color='.35',ls='--',label='BSC exact limit')
        ax.set(xscale='log',yscale='log',xlabel='Interleaving depth $D$');ax.grid(alpha=.15)
    axs[0].axhline(P,color='black',ls=':',label='Uncoded BER')
    axs[0].set_ylabel('Decoded information BER');axs[1].set_ylabel('Codeword error rate')
    axs[0].legend(fontsize=8,ncol=2)
    axs[0].set_ylim(top=.045)
    label(axs[0],'a','Equal raw BER, different memory');label(axs[1],'b','Exact theory and Monte Carlo')
    save(fig,'fig1_depth_performance')
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    x=np.geomspace(.001,20,350)
    for L,c in zip(LENGTHS,colors):
        lam=parameters(L)[2];tau=-1/np.log(lam)
        axs[0].plot(DEPTHS/tau,get(f'GE{L}','exact_ber')/floor,'o-',color=c,ms=4,label=f'$L_B={L}$')
    axs[0].set(xscale='log',yscale='log',xlabel=r'Normalized depth $D/\tau$, $\tau=-1/\ln\lambda$',ylabel='Decoded BER / BSC decoded BER')
    axs[0].axhline(1.1,color='.4',ls='--');axs[0].legend(fontsize=9)
    ps=np.geomspace(.0001,.2,150)
    axs[1].plot(ps,[theory(1,p=p)[0] for p in ps],color=colors[0],label='Decoded information BER')
    axs[1].plot(ps,[theory(1,p=p)[1] for p in ps],color=colors[2],label=r'$P_{\geq 2}$ = codeword error rate')
    axs[1].plot(ps,ps,color='.3',ls=':',label='Uncoded BER')
    axs[1].set(xscale='log',yscale='log',xlabel='BSC crossover probability $p$',ylabel='Error probability');axs[1].legend(fontsize=9)
    label(axs[0],'a','Correlation time controls depth');label(axs[1],'b','BER is not codeword failure')
    for ax in axs:ax.grid(alpha=.15)
    save(fig,'fig2_mechanism')
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for L,c in zip(LENGTHS,colors):
        name=f'GE{L}'
        axs[0].errorbar(DEPTHS,get(name,'fer128'),yerr=get(name,'fer128_ci95'),color=c,fmt='o-',ms=4,capsize=2,label=f'$L_B={L}$')
        axs[1].plot(DEPTHS,get(name,'fer128')/(1-(1-get(name,'cwer'))**32),'o-',color=c,ms=4)
    bscfer=1-(1-theory(1)[1])**32
    axs[0].axhline(bscfer,color='.3',ls='--',label='Independent-codeword reference')
    axs[1].axhline(1,color='.3',ls='--')
    axs[0].set(xscale='log',xlabel='Interleaving depth $D$',ylabel='Frame error rate (128 information bits)')
    axs[1].set(xscale='log',xlabel='Interleaving depth $D$',ylabel='Measured FER / independence estimate')
    axs[0].legend(fontsize=8,ncol=2)
    label(axs[0],'a','Application frames retain dependence');label(axs[1],'b','Independent-frame formula can mislead')
    for ax in axs:ax.grid(alpha=.15)
    save(fig,'fig3_frame_dependence')
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for L,c in zip(LENGTHS,colors):
        axs[0].plot(7*DEPTHS/1000,get(f'GE{L}','exact_ber'),'o-',color=c,ms=4,label=f'$L_B={L}$')
    axs[0].axhline(1.1*floor,color='.3',ls='--',label='Within 10% of BSC BER')
    axs[0].set(xscale='log',yscale='log',xlabel='Block transmission time at 1 Mbit/s (ms)',ylabel='Exact decoded BER');axs[0].legend(fontsize=8,ncol=2)
    axs[0].set_ylim(top=.045)
    vals=[r for r in design if np.isclose(r['target_ber'],1.1*floor)]
    axs[1].plot([r['L'] for r in vals],[r['minimum_integer_D'] for r in vals],'o-',color=colors[0])
    for r in vals:axs[1].annotate(str(r['minimum_integer_D']),(r['L'],r['minimum_integer_D']),xytext=(0,8),textcoords='offset points',ha='center')
    axs[1].set(xscale='log',yscale='log',xlabel='Mean bad-state duration $L_B$ (channel bits)',ylabel='Minimum integer depth $D$');axs[1].set_ylim(8,2400)
    label(axs[0],'a','Performance versus buffering time');label(axs[1],'b','Depth is a channel-specific decision')
    for ax in axs:ax.grid(alpha=.15)
    save(fig,'fig4_design_tradeoff')

if __name__=='__main__':run()
