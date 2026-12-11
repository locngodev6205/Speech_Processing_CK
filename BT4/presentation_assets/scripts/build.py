"""Build BT4 exhibits from frozen models, real WAVs and experiment tables."""
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.special import logsumexp
from scipy.signal import spectrogram
from scipy.fft import dct
A=Path(__file__).resolve().parents[1]
R=A.parent
sys.path.insert(0,str(R))
from src import recognition,dataset
from src.preprocessing import read_wav,segment
from src.feature_extraction import mfcc
D=Path(sys.argv[1])
lock,models=recognition.load(R/'models/final/words.npz')
mock_lock,mock=recognition.load(R/'models/mock/words.npz')
cfg=lock['config']; words=lock['vocabulary']; codes=list(words)
assert (lock['states'],lock['mixtures'],cfg['max_iter'],cfg['dimensions'],cfg['frame_size'],cfg['hop'],cfg['edge_margin'])==(9,1,45,39,400,160,1600)
assert recognition.pipeline_hash()==lock['pipeline_sha256']
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def rows(path):
    with (R/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(fig, name):
    dest=A/name;dest.parent.mkdir(exist_ok=True)
    for ext in ('png','svg'):fig.savefig(dest.with_suffix('.'+ext),dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def graph(folder,title,stages):
    fig,ax=plt.subplots(figsize=(13,1+len(stages)*.7),layout='constrained')
    ax.axis('off');ax.set_title(title,loc='left',fontweight='bold')
    for j,(head,body) in enumerate(stages):
        y=1-(j+.5)/len(stages)
        ax.text(.04,y,head,va='center',weight='bold',color='#116779',transform=ax.transAxes)
        ax.text(.33,y,body,va='center',transform=ax.transAxes)
        if j<len(stages)-1:ax.text(.015,y-.5/len(stages),'↓',ha='center',va='center',transform=ax.transAxes)
    save(fig,folder)
def get(name):
    signal=read_wav(D/'train'/name,16000);s=segment(signal,cfg)
    return signal,s,*mfcc(s,cfg,trace=True)
def heat(x,label,name):
    fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
    im=ax.imshow(x.T,origin='lower',aspect='auto',extent=(7.5,7.5+10*len(x),-.5,x.shape[1]-.5),cmap='RdBu_r')
    ax.set(xlabel='Tâm frame từ đầu vùng giữ (ms)',ylabel='Chỉ số hệ số',title=label)
    fig.colorbar(im,ax=ax,label='Giá trị hệ số');save(fig,name)
def write(name,value):
    (A/'data'/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
mapping={r['speaker']:int(r['fold']) for r in rows('results/speaker_folds.csv')}
pred=rows('experiments/selection/validation_predictions.csv')
assert len(mapping)==20 and len(pred)==1040 and sum(r['correct']=='True' for r in pred)==867
graph('01_dataset/mapping','Từ cấu trúc Train đến nhãn theo TextLabels',[
    ('20 speaker A–T','Mỗi thư mục có 52 WAV · 1.040 WAV'),
    ('A/A07.wav','Hậu tố 07 → VC007 → '+words['VC007']),
    ('50.000 mẫu không cố định','Mỗi WAV có thời lượng riêng · PCM mono 16 kHz')][:-1]+[('WAV','PCM mono 16-bit · 16 kHz · thời lượng thay đổi')])
graph('01_dataset/folds','5-fold độc lập speaker · 832 WAV Train và 208 WAV Validation mỗi fold',
      [(f'Fold {f} · '+''.join(s for s in mapping if mapping[s]==f),
        'Train '+ ' '.join(s for s in mapping if mapping[s]!=f)+
        f'   ·   Đúng {sum(mapping[r["speaker"]]==f and r["correct"]=="True" for r in pred)}/208')
       for f in range(1,6)]+[('Gộp dự đoán ngoài fold','867/1.040 · 83,37%')])
raw,s,x,trace=get('O/O37.wav')
a,b=s.bounds
active=s.energy_starts[s.energy>s.threshold]
graph('02_preprocessing/flow','Tiền xử lý BT4 · O/O37.wav',[
    ('DC removal','Trừ mean waveform PCM đã đưa về số thực'),
    ('STE','Hamming 480 mẫu / 30 ms · dịch 160 mẫu / 10 ms'),
    ('Biên phát hiện',f'STE > mean(E)/2 · [{active[0]/16:g}, {(active[-1]+480)/16:g}] ms'),
    ('Đệm giới hạn theo WAV',f'100 ms mỗi biên · [{a/16:g}, {b/16:g}] ms'),
    ('RMS rồi framing',f'{len(x)} × 400 mẫu · hop 160, overlap 240')])
fig,ax=plt.subplots(4,1,figsize=(11,8),sharex=True,layout='constrained')
for axis,w,title in ((ax[0],raw,'Waveform gốc'),(ax[1],s.x,'Sau DC removal')):
    axis.plot(np.arange(len(w))/16,w,lw=.7);axis.set(ylabel='Biên độ',title=title)
ax[2].plot((s.energy_starts+240)/16,s.energy)
ax[2].axhline(s.threshold,color='#b54e48',ls='--',label='mean(E)/2')
ax[2].axhline(.01*s.energy.max(),color='#745098',ls=':',label='1% đỉnh STE · audit')
ax[2].legend();ax[2].set(ylabel='STE')
ax[3].plot(np.arange(a,b)/16,s.x[a:b]/np.sqrt(np.mean(s.x[a:b]**2)),lw=.7);ax[3].set(ylabel='x / RMS',xlabel='Thời gian gốc (ms)')
for axis in ax:
    axis.axvspan(a/16,b/16,color='#0b8578',alpha=.12)
    for ix in (active[0],active[-1]+480):axis.axvline(ix/16,color='#a25f31',ls='--',lw=1)
save(fig,'02_preprocessing/edges')
graph('02_preprocessing/audit','Hai ngưỡng phục vụ hai phép tính · O37 vẫn có cờ ở cả bốn mức',[
 ('Ngưỡng phát hiện','mean(E)/2 → chọn khung hoạt động đầu/cuối'),
 ('Đệm 100 ms','Mở hai biên, giữ cả khoảng vô thanh bên trong'),
 ('Cờ hậu kiểm','Đỉnh STE của khung nằm hoàn toàn ngoài vùng quan sát ≥ 1% đỉnh toàn WAV')])
name='A/A07.wav';raw,s,x,tr=get(name); k=len(x)//2
j=np.arange(k-2,k+3); tel=(s.starts+200)/16
fig,ax=plt.subplots(2,1,figsize=(10,5),layout='constrained')
idx=np.arange(s.starts[k],s.starts[k+1]+400)
ax[0].plot(idx/16,s.x[idx]);ax[0].set(xlabel='Thời gian gốc (ms)',ylabel='Biên độ',title=f'{name} · hai frame 400 mẫu, chồng 240 mẫu')
for h in (k,k+1):ax[0].axvspan(s.starts[h]/16,(s.starts[h]+400)/16,alpha=.2)
ax[1].plot(np.arange(400)/16,tr['frame'][k],label='RMS')
ax[1].plot(np.arange(400)/16,tr['windowed'][k],label='Nhân Hamming')
ax[1].plot(np.arange(400)/16,np.hamming(400),label='Trọng số Hamming')
ax[1].legend();ax[1].set(xlabel='ms từ đầu frame',ylabel='Giá trị')
save(fig,'03_mfcc/framing')
fig,ax=plt.subplots(2,1,figsize=(10,5),layout='constrained')
ax[0].plot(np.arange(512),np.pad(tr['windowed'][k],(0,112)));ax[0].axvspan(399.5,511.5,alpha=.2,color='#af6840')
ax[0].set(xlabel='Chỉ số mẫu',ylabel='Biên độ',title='400 mẫu Hamming + 112 mẫu zero-padding')
hz=np.fft.rfftfreq(512,1/16000);ax[1].plot(hz,tr['power'][k]);ax[1].set(xlabel='Hz',ylabel='|FFT|² / 512',title='257 bin một phía · 31,25 Hz giữa hai bin')
save(fig,'03_mfcc/power')
fig,ax=plt.subplots(2,2,figsize=(11,6),layout='constrained')
ax[0,0].plot(hz,tr['power'][k]);ax[0,0].set(xlabel='Hz',ylabel='Power')
ax[0,1].plot(hz,tr['bank'].T);ax[0,1].set(xlabel='Hz',ylabel='Trọng số Slaney',title='26 × 257')
ax[1,0].stem(np.arange(26),tr['energies'][k]);ax[1,0].set(xlabel='Chỉ số dải Mel',ylabel='Năng lượng')
ax[1,1].stem(np.arange(26),tr['logmel'][k]);ax[1,1].set(xlabel='Chỉ số dải Mel',ylabel='Log-Mel (dB)')
save(fig,'03_mfcc/mel')
cep=dct(tr['logmel'][k],type=2,norm='ortho');np.testing.assert_allclose(cep[:13],x[k,:13])
fig,ax=plt.subplots(2,1,figsize=(10,5),layout='constrained')
ax[0].stem(np.arange(26),tr['logmel'][k]);ax[0].set(xlabel='Dải Mel',ylabel='dB')
ax[1].stem(np.arange(26),cep);ax[1].axvspan(-.5,12.5,color='#159482',alpha=.16);ax[1].set(xlabel='Hệ số cepstrum',ylabel='DCT-II',title='Giữ c0–c12')
save(fig,'03_mfcc/dct')
for z,h in ((1,'delta'),(14,'delta_delta')):
    v=x[j,z]; result=((v[3]-v[1])+2*(v[4]-v[0]))/10
    np.testing.assert_allclose(result,x[k,z+13])
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained');ax.plot(tel[j],v,'o-')
    for time,val in zip(tel[j],v):ax.annotate(f'{val:.3f}',(time,val),xytext=(0,7),textcoords='offset points',ha='center')
    ax.set(xlabel='Tâm frame (ms)',ylabel='c1' if z==1 else 'Delta c1',title=f'[(v[t+1] − v[t−1]) + 2(v[t+2] − v[t−2])] / 10 = {result:.5f}')
    save(fig,'03_mfcc/'+h)
for u,v,label in ((0,13,'static'),(13,26,'dynamic'),(26,39,'acceleration'),(0,39,'combined')):
    heat(x[:,u:v],f'{name} · {label} · {len(x)} × {v-u}','03_mfcc/'+label)
np.savetxt(A/'data/mfcc_A07.csv',x,delimiter=',',header=','.join(f'{g}{c}' for g in ('c','d','dd') for c in range(13)),comments='')
write('mfcc_frame.json',dict(file=name,index=k,centers_ms=tel[j].tolist(),power=tr['power'][k].tolist(),mel=tr['energies'][k].tolist(),logmel=tr['logmel'][k].tolist(),dct=cep.tolist(),c1=x[j,1].tolist(),delta_c1=x[j,14].tolist(),delta=float(x[k,14]),delta_delta=float(x[k,27])))
vc='VC007'
path=R/'experiments/selection/current/results/gaussians_VC007.npz'
with np.load(path) as z: snapshots={k:z[k] for k in z.files}
model=models[vc]
np.testing.assert_array_equal(snapshots['means'][-1],model.means_)
np.testing.assert_array_equal(snapshots['covars'][-1],model.covars_)
records=[r for r in dataset.discover(D/'train',words) if r.code==vc]
seq=[get(r.file)[2] for r in records]
phase=[np.array_split(z,9) for z in seq]
pools=[np.concatenate([p[j] for p in phase]) for j in range(9)]
write('initialization.json',dict(word=words[vc],full_train_sequences=20,fold_fit_sequences=16,
    files=[dict(file=r.file,frames=len(v),state_frames=[len(t) for t in p]) for r,v,p in zip(records,seq,phase)],
    pools=[len(p) for p in pools],means=snapshots['means'][0,:,0,:3].tolist(),variances=snapshots['covars'][0,:,0,:3].tolist()))
choices=list(dict.fromkeys([int(np.argmin(list(map(len,seq)))),len(seq)//2,int(np.argmax(list(map(len,seq))))]))
fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
for y,i in enumerate(choices):
    start=0
    for j,p in enumerate(phase[i]):
        ax.barh(y,len(p),left=start,color=plt.get_cmap('tab10')(j))
        ax.text(start+len(p)/2,y,f'S{j+1}',ha='center',va='center',color='white',fontsize=9)
        start+=len(p)
ax.set(yticks=range(len(choices)),yticklabels=[records[i].file for i in choices],xlabel='Chỉ số frame từ đầu chuỗi',title=words[vc]+' · np.array_split thành 9 pha trước EM')
save(fig,'04_initialization/phase_split')
graph('04_initialization/pools','VC007 · Gom theo pha, không nối chuỗi khi tính transition',[
 ('Chuỗi huấn luyện','16 WAV mỗi từ phía Train của fold · 20 WAV mỗi từ khi refit'),
 ('Chia từng chuỗi','Phần dư được cấp cho những pha đầu theo np.array_split'),
 ('Gom theo state',' · '.join(f'S{i+1} {len(p)}' for i,p in enumerate(pools))),
 ('Gaussian diagonal','Mỗi state nhận Nₛ × 39 · 1 mean và variance theo từng chiều')])
fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
def ellipse(axis, mean,var,color):
    axis.add_patch(Ellipse(mean[1:3],*list(2*np.sqrt(var[1:3])),fill=False,color=color,lw=2))
    axis.scatter(*mean[1:3],color=color,marker='+',s=85)
for axis,j in zip(ax,(0,4,8)):
    m=snapshots['means'][0,j,0];v=snapshots['covars'][0,j,0]
    axis.scatter(*pools[j][:,1:3].T,s=8,alpha=.25);ellipse(axis,m,v,'#b55c39')
    axis.set(xlabel='c1',ylabel='c2',title=f'S{j+1} · μ=({m[1]:.1f}, {m[2]:.1f})\nσ²=({v[1]:.1f}, {v[2]:.1f})')
save(fig,'04_initialization/gaussians')
fig,ax=plt.subplots(figsize=(14,3),layout='constrained');ax.set(xlim=(-.6,8.7),ylim=(-.9,1.35));ax.axis('off')
for j in range(9):
    ax.text(j,0,f'S{j+1}',ha='center',va='center',bbox=dict(boxstyle='circle',fc='#deedf1',ec='#17697e'))
    ax.text(j,.60,f'↻ {model.transmat_[j,j]:.3f}',ha='center')
    ax.text(j,-.6,'G1 · 39D',ha='center')
    if j<8:
        ax.annotate('',(j+.77,0),(j+.23,0),arrowprops={'arrowstyle':'->'})
        ax.text(j+.5,.21,f'{model.transmat_[j,j+1]:.3f}',ha='center',fontsize=9)
ax.set_title('VC007 refit · π = (1, 0, …, 0) · giá trị transition sau EM',loc='left')
save(fig,'05_hmm_topology/topology')
fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for axis,mat,title in zip(ax,(snapshots['transmat'][0],model.transmat_),('Khởi tạo','Sau EM')):
    im=axis.imshow(mat,vmin=0,vmax=1,cmap='Blues')
    for j,l in zip(*np.nonzero(mat)):axis.text(l,j,f'{mat[j,l]:.2f}',ha='center',va='center',color='white' if mat[j,l]>.57 else 'black',fontsize=9)
    axis.set(xlabel='State đến',ylabel='State nguồn',title=title,xticks=range(9),yticks=range(9),xticklabels=range(1,10),yticklabels=range(1,10))
fig.colorbar(im,ax=ax,label='Xác suất');save(fig,'05_hmm_topology/transition')
graph('06_em_training/loop','Baum–Welch · VC007 · refit toàn Train',[
 ('Khởi tạo','π, A, μ, σ² từ topology và 9 pha'),
 ('E-step','Forward–backward trên mỗi WAV, gamma T × 9 và thống kê chuyển state'),
 ('M-step','Cập nhật A, mean và variance có prior · trọng số G1 = 1'),
 ('Monitor','Likelihood trước cập nhật · dừng nếu mức tăng < 0,05 hoặc đạt 45 vòng')])
x=get(name)[2]; xlog,posterior=model.score_samples(x)
np.testing.assert_allclose(posterior.sum(axis=1),1)
fig,ax=plt.subplots(figsize=(10,4),layout='constrained');im=ax.imshow(posterior.T,origin='lower',aspect='auto',vmin=0,vmax=1,extent=(7.5,7.5+10*len(x),.5,9.5))
ax.set(xlabel='Tâm frame từ đầu vùng giữ (ms)',ylabel='State',yticks=range(1,10),title=f'{name} · posterior smoothed của VC007 · mỗi cột tổng bằng 1')
fig.colorbar(im,ax=ax,label='γₜ(s)');save(fig,'06_em_training/posterior')
np.savetxt(A/'data/posterior_A07.csv',posterior,delimiter=',',header=','.join(f'S{j}' for j in range(1,10)),comments='')
levels=sorted(set([0,len(snapshots['means'])//2,len(snapshots['means'])-1]))
fig,axes=plt.subplots(3,3,figsize=(12,9),sharex=True,sharey=True,layout='constrained')
for row,j in zip(axes,(0,4,8)):
    for axis,k0 in zip(row,levels):
        axis.scatter(*pools[j][:,1:3].T,s=7,alpha=.2)
        ellipse(axis,snapshots['means'][k0,j,0],snapshots['covars'][k0,j,0],'#b55c39')
        axis.set(title=f'S{j+1} · vòng {k0}',xlabel='c1',ylabel='c2')
save(fig,'07_convergence/snapshots')
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for j in (0,4,8):
    for axis,arr,title in zip(axes,(snapshots['means'][:,j,0,1],snapshots['covars'][:,j,0,1],snapshots['transmat'][:,j,j]),('Mean c1','Variance c1','P tự lặp')):
        axis.plot(arr,label=f'S{j+1}');axis.set(xlabel='Vòng (0 là khởi tạo)',ylabel=title)
axes[-1].legend();save(fig,'07_convergence/parameter_tracks')
em=json.loads((R/'results/final_em.json').read_text())
fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
h=em[vc]['history'];ax.plot(np.arange(1,len(h)+1),h,'o-',ms=3)
ax.set(xlabel='Vòng EM',ylabel='Tổng log-likelihood Train',title=f'{vc} · {words[vc]} · {len(h)} vòng')
save(fig,'07_convergence/likelihood')
mock_rows=rows('experiments/selection/mock_cli/test_predictions.csv')
score_by_file={r['file']:r for r in rows('experiments/selection/mock_cli/test_scores.csv')}
selected=[next(r for r in mock_rows if r['correct']==v) for v in ('True','False')]
graph('08_forward/flow','Nhận dạng Mock fold 1 · 52 mô hình fit trên 16 speaker khác',[
 ('Chuỗi WAV','T × 39 đặc trưng · chấm cùng trình tự'),
 ('Phát xạ','Log Gaussian diagonal → T × 9 cho mỗi HMM'),
 ('Trellis','α tại state s nhận hai đường: ở lại hoặc tiến một state · logsumexp'),
 ('Điểm HMM','Logsumexp qua 9 state tại frame cuối, cho 52 điểm'),
 ('Argmax','Mã VC có log-likelihood lớn nhất → từ tiếng Việt')])
for rec in selected:
    file=rec['file']; raw,s,x,_=get(file)
    assert file.split('/')[0] not in mock_lock['speakers']
    score=recognition.scores([x],mock)[0]
    np.testing.assert_allclose(score,[float(score_by_file[file][c]) for c in codes])
    winner=codes[int(np.argmax(score))]
    assert winner==rec['predicted_code']
    m=mock[winner];e=m._compute_log_likelihood(x)
    with np.errstate(divide='ignore'): t=np.log(m.transmat_)
    alpha=np.full_like(e,-np.inf);alpha[0,0]=e[0,0]
    for i in range(1,len(e)):alpha[i]=e[i]+logsumexp(alpha[i-1,:,None]+t,axis=0)
    np.testing.assert_allclose(logsumexp(alpha[-1]),[m.score(x),max(score)])
    ranking=np.argsort(-score)
    key=file.split('/')[-1].split('.')[0]
    write(f'forward_{key}.json',dict(file=file,frames=len(x),truth=rec['true_code'],prediction=winner,
         top3=[dict(code=codes[i],word=words[codes[i]],score=float(score[i])) for i in ranking[:3]],
         margin=float(score[ranking[0]]-score[ranking[1]]),
         alpha_first_four=[[float(v) if np.isfinite(v) else None for v in r] for r in alpha[:4]],
         score=dict(zip(codes,score.tolist()))))
    fig,ax=plt.subplots(figsize=(13,4.2),layout='constrained')
    colors=['#bf603c' if c==winner else '#4e9e79' if c==rec['true_code'] else '#8fb2c1' for c in codes]
    ax.bar(range(52),score-max(score),color=colors);ax.set(xticks=range(52),xticklabels=[c[2:] for c in codes],
       xlabel='Mã lớp VCxxx',ylabel='Log-likelihood − max',title=f'{file} · thật {rec["true_word"]} · đoán {rec["predicted_word"]}')
    ax.tick_params(axis='x',labelsize=7,rotation=90)
    ax.scatter([int(ranking[0])],[0],color="#bf603c",s=42,zorder=5,clip_on=False)
    ax.text(.02,.08,'Top 3: '+' · '.join(words[codes[i]] for i in ranking[:3])+f'  |  Margin {float(rec["margin"]):.2f}',transform=ax.transAxes,bbox={'fc':'white','alpha':.86,'ec':'none'})
    save(fig,'08_forward/scores_'+key)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    ax.imshow(np.ma.masked_invalid(np.where(np.isfinite(alpha[:4]),alpha[:4],np.nan)).T,origin='lower',aspect='auto',cmap='Blues')
    for i,j in zip(*np.where(np.isfinite(alpha[:4]))):ax.text(i,j,f'{alpha[i,j]:.1f}',ha='center',va='center',color='#954521',bbox={'fc':'white','alpha':.8,'ec':'none'})
    ax.set(xticks=range(4),xticklabels=range(1,5),yticks=range(9),yticklabels=range(1,10),xlabel='Frame',ylabel='State',title=f'{file} · {words[winner]} · log α, ô trống chưa tới được')
    save(fig,'08_forward/trellis_'+key)
    _,state=m.decode(x,algorithm='viterbi')
    a,b=s.bounds; centers=(s.starts+200)/16
    fig,ax=plt.subplots(3,1,figsize=(10,6),sharex=True,layout='constrained')
    ax[0].plot(np.arange(a,b)/16,s.x[a:b],lw=.7);ax[0].set(ylabel='Biên độ',title=f'{file} · Viterbi trên HMM {words[winner]} · Mock fold 1')
    ax[1].imshow(x.T,aspect='auto',origin='lower',extent=(centers[0]-5,centers[-1]+5,-.5,38.5),cmap='RdBu_r')
    ax[1].set(ylabel='Hệ số MFCC');ax[2].step(centers,state+1,where='mid');ax[2].set(xlabel='Thời gian gốc (ms)',ylabel='State')
    for axis in ax:
        for q in np.flatnonzero(np.diff(state)):axis.axvline(centers[q]+5,color='#b55c39',ls='--',lw=.75)
    save(fig,'09_viterbi/'+key)
pairs=rows('experiments/selection/current/results/confusion_pairs.csv')
bad=[pairs[0]['true'],pairs[0]['predicted']]
accuracy=rows('experiments/selection/validation_accuracy_by_word.csv')
good=[r['code'] for r in accuracy if r['correct']==r['total']][:2]
for tag, group in (('confused',bad),('correct',good)):
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for code,color in zip(group,('#287e8e','#b55c39')):
        values=np.concatenate([get(r.file)[2][:,1:3] for r in dataset.discover(D/'train',words) if r.code==code])
        ax.scatter(*values.T,s=8,alpha=.25,color=color,label=words[code])
        for m,v in zip(models[code].means_[:,0],models[code].covars_[:,0]):ellipse(ax,m,v,color)
    ax.legend();ax.set(xlabel='MFCC c1',ylabel='MFCC c2',title='Train toàn bộ · S9_G1 · ellipse 1σ')
    save(fig,'10_feature_distribution/'+tag)
write('distribution.json',dict(confused=bad,perfect_oof=good))
speakers=rows('experiments/extended_states/by_speaker/S9_G1_I45.csv')
fig,ax=plt.subplots(figsize=(10,4),layout='constrained');ax.bar([r['speaker'] for r in speakers],[100*float(r['accuracy']) for r in speakers],color=['#b55c39' if r['speaker']=='I' else '#287e8e' for r in speakers])
ax.set(xlabel='Speaker',ylabel='OOF Accuracy (%)',ylim=(0,106),title='S9_G1 · speaker I = 10/52')
save(fig,'13_speaker_I/accuracy')
acoustic=rows('experiments/speaker_I_analysis/acoustic_diagnostics.csv')
for key,title,unit in (('spectral_centroid_hz','Trọng tâm phổ','Hz'),('region_to_edge_rms_db','Tỷ số RMS trong/ngoài vùng giữ','dB')):
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.boxplot([[float(r[key]) for r in acoustic if (r['speaker']=='I')==flag] for flag in (True,False)],tick_labels=['I · 52 WAV','19 speaker · 988 WAV'])
    ax.set(ylabel=unit,title=title+' · Train')
    save(fig,'13_speaker_I/'+key)
top=json.loads((R/'experiments/speaker_I_analysis/top_k_metrics.json').read_text())
fig,ax=plt.subplots(figsize=(7,4),layout='constrained');bars=ax.bar(['Top 1','Top 3','Top 5'],[top[f'top{k}'] for k in (1,3,5)],color='#287e8e')
ax.bar_label(bars);ax.set(ylabel='Số WAV / 52',ylim=(0,52),title='S7_G2 · Fold 2 · Speaker I')
save(fig,'13_speaker_I/top_k')
dist=rows('experiments/speaker_I_analysis/prediction_distribution.csv')[:6]
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
ax.bar([r['word'] for r in dist],[int(r['predictions']) for r in dist],color='#7da9b3',label='Tất cả')
ax.bar([r['word'] for r in dist],[int(r['false']) for r in dist],color='#b55c39',label='Dự đoán sai');ax.legend()
ax.set(ylabel='Số WAV',title='S7_G2 · Fold 2 · Đích dự đoán thường gặp của I')
save(fig,'13_speaker_I/prediction_targets')
graph('14_official_test/report','Test chính thức · quy trình báo cáo khi nhận dữ liệu',[
 ('Nạp bundle','S9_G1 / 45 · 52 HMM · pipeline checksum'),
 ('Chạy Test','python run.py --phase test --data THU_MUC_TEST'),
 ('Kiểm tra mẫu số','Phát hiện / đọc thành công / chấm thành công / có nhãn hợp lệ'),
 ('Kết quả','Chờ dữ liệu giảng viên · Mock 179/208 chỉ là diễn tập fold 1')])
write('verified.json',dict(wavs=1040,word_count=len(words),oof_correct=867,parameters=36920,
    model_sha256=hashlib.sha256((R/'models/final/words.npz').read_bytes()).hexdigest(),mock_examples=[r['file'] for r in selected]))
