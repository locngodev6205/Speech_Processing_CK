"""Render plots from the numerical DCT study and C1 cross-validation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from study import ROOT, N, COUNTS

OUT = ROOT/"outputs"
IDX = np.arange(1,N+1)
BLUE, ORANGE, TEAL, INK = "#226398","#b35836","#20806d","#162d45"
LOW, HIGH = "#cbe3f2","#f3d5c8"
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"axes.grid":True,"grid.alpha":.22,
                     "axes.axisbelow":True,"font.size":11,"figure.facecolor":"white"})


def sub(name):
    p=OUT/name
    p.mkdir(parents=True,exist_ok=True)
    return p


def save(fig,directory,name):
    fig.savefig(directory/f"{name}.png",dpi=165,facecolor="white")
    plt.close(fig)


def ticks(ax, every=1):
    ax.set(xlim=(.45,26.55),xticks=IDX[::every])


def bar_signed(ax, y, annotate=False, decimals=2):
    a = ax.bar(IDX,y,width=.72,color=np.where(y>=0,BLUE,ORANGE))
    ax.axhline(0,color=INK,lw=.7)
    ticks(ax)
    if annotate:
        ax.bar_label(a,labels=[f"{x:.{decimals}f}" for x in y],padding=3,fontsize=7,
                     rotation=90, color=INK)


def glass(y):
    lo,hi=min(0,np.min(y)),max(0,np.max(y))
    margin=max(.1,hi-lo)*.32
    return lo-margin,hi+margin


def frame_plot(s):
    directory=sub("01_log_mel")
    fig,ax=plt.subplots(figsize=(12.4,4.1),layout="constrained")
    bar_signed(ax,s.x,True)
    ax.set(ylim=glass(s.x),xlabel="Chỉ số bộ lọc Mel (1–26)",ylabel="Log-Mel (dB, ref = 1)")
    ax.set_title(f"{s.frame['wav']} · khung 11/21 ở 515 ms · đủ 26 giá trị đi vào DCT")
    save(fig,directory,"01_log_mel_input")


def gallery(s, arrays, kind, directory, annotation=False):
    for first,last in ((0,6),(6,12),(12,18),(18,26)):
        n=last-first
        fig,axes=plt.subplots((n+1)//2,2,figsize=(15.6,(n+1)//2*(3.05 if annotation else 2.65)),
                              layout="constrained",squeeze=False)
        for k,ax in zip(range(first,last),axes.flat):
            y=arrays[k]
            bar_signed(ax,y,annotation,3)
            ax.tick_params(axis="x",labelsize=7)
            if annotation:
                ax.set_ylim(-1.55,1.55)
                desc = (" · hằng" if k==0 else " · biến thiên chậm" if k==1 else
                        " · hình dạng tổng thể" if 2<=k<=4 else " · biến thiên nhanh" if k>=13 else "")
                ax.set_title(f"k = {k}{desc}",loc="left")
            else:
                ax.set_ylim(glass(y))
                ax.set_title(f"c{k} × B{k} · c{k} = {s.coefficients[k]:.3f}",loc="left")
                ax.set_ylabel("Đóng góp (dB)")
        for ax in axes.flat[n:]:
            ax.axis("off")
        fig.suptitle(kind + " · chỉ số 1–26 là dải Mel")
        save(fig,directory,f"{first+1:02d}_k{first:02d}_to_{last-1:02d}")


def product_plots(s):
    directory=sub("03_coefficients")
    for k in (0,1,2,3,12):
        fig,axes=plt.subplots(4,1,figsize=(12.6,11.1),layout="constrained",
                               gridspec_kw={"height_ratios":[1,1,1,1.22]})
        values=(s.x,s.cosine[k],s.x*s.cosine[k])
        for ax,v,t in zip(axes[:3],values,("1. Log-Mel đầu vào","2. Trọng số cosine thô","3. Tích từng dải")):
            bar_signed(ax,v,True,3 if t[0]=="2" else 2)
            ax.set(ylim=glass(v),title=t,xlabel="Bộ lọc Mel")
        z=values[-1]
        pos,neg=z[z>0].sum(),z[z<0].sum()
        items=[pos,neg,z.sum(),s.coefficients[k]]
        ax=axes[-1]
        p=ax.bar(range(4),items,color=[BLUE,ORANGE,"#6d7688",TEAL],width=.55)
        ax.bar_label(p,fmt="%.3f",padding=3,fontsize=10)
        ax.axhline(0,color=INK,lw=.8)
        ax.set(xticks=range(4),xticklabels=("Tổng phần dương","Tổng phần âm","Tổng tích",f"c{k} sau chuẩn hóa"),
               ylim=glass(items),title=f"4. Nhân tổng tích với α{k} = {s.alpha[k]:.6f}")
        fig.suptitle(f"Tính c{k} của khung thực · SciPy cho {s.coefficients[k]:.8f}"
                     + (" · cả 26 trọng số cosine = 1" if not k else ""))
        save(fig,directory,f"0{k:02d}_compute_c{k:02d}")


def matrix_plot(s):
    directory=sub("04_matrix")
    fig,axes=plt.subplots(1,3,figsize=(13.8,5.7),layout="constrained",
                         gridspec_kw={"width_ratios":[4.5,1.15,1.0]})
    lim=abs(s.basis).max()
    im=axes[0].imshow(s.basis,aspect="equal",cmap="RdBu",vmin=-lim,vmax=lim,interpolation="nearest")
    axes[0].grid(False)
    axes[0].set(title="B · ma trận DCT-II trực chuẩn 26 × 26",xlabel="Dải Mel n (chỉ số 0–25)",ylabel="Hàng cơ sở k",
                xticks=range(0,N,5),yticks=range(0,N,5))
    fig.colorbar(im,ax=axes[0],shrink=.75,label="Trọng số")
    for ax,values,title in zip(axes[1:],(s.x,s.coefficients),("×   x (26 × 1)","=   c (26 × 1)")):
        ax.barh(range(N),values,color=np.where(values>=0,BLUE,ORANGE))
        ax.invert_yaxis()
        ax.set(title=title,yticks=range(0,N,5))
    fig.suptitle("Mỗi hàng của B nhân với đủ 26 dải để tạo một hệ số")
    save(fig,directory,"01_matrix_times_vector")


def accumulation(s):
    directory=sub("05_idct_components")
    gallery(s,s.components,"Đóng góp tái tạo từ một hệ số thực",directory)
    fig,axes=plt.subplots(2,1,figsize=(10.4,6.9),layout="constrained",sharex=True)
    for k,c in zip((1,2,3,5,8,13,20,26),plt.get_cmap("viridis")(np.linspace(.05,.87,8))):
        axes[0].plot(IDX,s.recon[k-1],color=c,label=f"c0…c{k-1}")
    axes[0].set(title="Cộng dồn thành phần cₖ × Bₖ",ylabel="Log-Mel tái tạo (dB)")
    axes[0].legend(ncol=4,fontsize=9)
    axes[1].plot(IDX,s.x,color=INK,lw=3,label="Log-Mel gốc")
    axes[1].plot(IDX,s.components.sum(axis=0),color=ORANGE,ls="--",lw=2,
                 label="Tổng 26 đóng góp")
    err=abs(s.components.sum(axis=0)-s.x).max()
    axes[1].set(title=f"c₀B₀ + c₁B₁ + … + c₂₅B₂₅ = x · sai lệch cực đại {err:.1e} dB",
                ylabel="Log-Mel (dB)",xlabel="Bộ lọc Mel")
    axes[1].legend()
    ticks(axes[1],2)
    save(fig,directory,"99_cumulative_sum")


def reconstruction(s):
    directory=sub("06_reconstruction")
    low=min(s.x.min(),s.recon.min())-3
    high=max(s.x.max(),s.recon.max())+3
    fig,axes=plt.subplots(4,2,figsize=(12,11.1),layout="constrained",sharex=True,sharey=True)
    for k,ax in zip(COUNTS,axes.flat):
        ax.plot(IDX,s.x,color=INK,label="Gốc")
        ax.plot(IDX,s.recon[k-1],color=ORANGE,ls="--",label="IDCT")
        m=s.metrics[k-1]
        ax.set(title=f"K = {k} · RMSE {m['rmse']:.2f} · MAE {m['mae']:.2f} dB",ylim=(low,high))
        ticks(ax,4)
    axes[0,0].legend(fontsize=9)
    fig.supxlabel("Chỉ số bộ lọc Mel")
    fig.supylabel("Log-Mel (dB)")
    save(fig,directory,"01_idct_eight_counts")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.35),layout="constrained")
    for k,c in zip(("rmse","mae"),(BLUE,ORANGE)):
        axes[0].plot(IDX,[m[k] for m in s.metrics],color=c,label=k.upper())
    axes[0].set(xlabel="Số hệ số đầu được giữ",ylabel="Sai số (dB)")
    for key,title,c in (("energy_fraction","Gồm c0",BLUE),("energy_fraction_excluding_c0","Loại c0 khỏi tử và mẫu",TEAL)):
        axes[1].plot(IDX,[100*m[key] for m in s.metrics],label=title,color=c)
    axes[1].set(xlabel="Số hệ số đầu được giữ",ylabel="Tỷ lệ tổng bình phương hệ số (%)",ylim=(-4,105))
    for ax in axes:
        ax.axvline(13,ls=":",color=INK,lw=.9)
        ax.legend()
    save(fig,directory,"02_distortion_and_squared_energy")

    fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
    ax.plot(IDX,s.x,color=INK,label="Gốc")
    line,=ax.plot(IDX,s.recon[0],color=ORANGE,ls="--",lw=2,label="IDCT tích lũy")
    ax.set(xlabel="Chỉ số bộ lọc Mel",ylabel="Log-Mel (dB)",ylim=(low,high))
    ticks(ax,2)
    ax.legend(loc="lower left")
    title=ax.set_title("")
    def update(i):
        line.set_ydata(s.recon[i])
        title.set_text(f"Giữ {i+1:02d}/26 hệ số · RMSE {s.metrics[i]['rmse']:.3f} dB")
        return line,title
    movie=FuncAnimation(fig,update,frames=N,interval=420,repeat=True)
    movie.save(directory/"03_reconstruction_animation.gif",writer=PillowWriter(fps=2.4),dpi=108)
    plt.close(fig)


def truncation(s):
    directory=sub("07_cut_vs_dct")
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.4),layout="constrained",sharey=True,sharex=True)
    for ax in axes:
        ax.plot(IDX,s.x,color=INK,alpha=.62,label="Log-Mel gốc")
        ax.set(xlabel="Chỉ số bộ lọc Mel")
        ticks(ax,2)
    axes[0].axvspan(13.5,26.5,color=HIGH,label="13 dải bị bỏ")
    axes[0].scatter(IDX[:13],s.x[:13],s=25,color=BLUE,zorder=5,label="13 dải giữ trực tiếp")
    axes[0].set(title="A · giữ Mel 1–13",ylabel="Log-Mel (dB)")
    axes[1].plot(IDX,s.recon[12],color=ORANGE,ls="--",lw=2,label="IDCT từ c0…c12")
    axes[1].set_title("B · 26 dải tham gia DCT, giữ 13 hệ số đầu")
    for ax in axes:
        ax.legend()
    save(fig,directory,"01_direct_crop_or_dct")


def pca_figures(s,p):
    directory=sub("08_pca_and_dct")
    for first,last in ((0,6),(6,13)):
        fig,axes=plt.subplots((last-first+1)//2,2,figsize=(12.9,(last-first+1)//2*2.65),
                               layout="constrained",squeeze=False,sharex=True)
        for i,ax in zip(range(first,last),axes.flat):
            pc = p["pcs"][i]
            best=int(p["sim"][i].argmax())
            sign=np.sign(pc@s.basis[best])
            same=np.sign(pc@s.basis[i])*s.basis[i]
            ax.plot(IDX,pc,color=INK,lw=1.9,label="Vector PCA")
            ax.plot(IDX,sign*s.basis[best],color=ORANGE,ls="--",label=f"DCT k={best}, gần nhất")
            if best!=i:
                ax.plot(IDX,same,color=BLUE,ls=":",label=f"DCT k={i}, cùng chỉ số")
            ax.axhline(0,color=INK,alpha=.25)
            ax.legend(fontsize=8)
            ticks(ax,5)
            ax.set(title=f"PC{i+1} · |cos| lớn nhất {p['sim'][i,best]:.3f}")
        for ax in axes.flat[last-first:]:
            ax.axis("off")
        fig.supxlabel("Bộ lọc Mel · dấu cơ sở DCT được căn thẳng với PCA để dễ so sánh")
        save(fig,directory,f"{first+1:02d}_pca_modes")
    fig,ax=plt.subplots(figsize=(11.6,5.45),layout="constrained")
    sim=p["sim"][:13]
    z=ax.imshow(sim,cmap="viridis",vmin=0,vmax=1,aspect="auto")
    for i in range(len(sim)):
        j=sim[i].argmax()
        ax.scatter(j,i,s=110,fc="none",ec="#fa6e46",linewidth=1.3)
    ax.grid(False)
    ax.set(title="|cos(PCA, DCT)| · khoanh DCT gần nhất của từng PC",xlabel="DCT k",
           ylabel="PC",xticks=np.arange(0,N,2),yticks=np.arange(13),yticklabels=np.arange(1,14))
    fig.colorbar(z,ax=ax,label="Độ tương đồng cosine tuyệt đối")
    save(fig,directory,"08_similarity")
    fig,ax=plt.subplots(figsize=(9.3,4.2),layout="constrained")
    for key,c,label in (("pca_variance",BLUE,"PCA · thứ tự trị riêng"),("dct_variance",ORANGE,"DCT · thứ tự k")):
        ax.plot(IDX,100*p[key],label=label,color=c,marker=".",ms=4)
    ax.axvline(13,color=INK,ls=":",lw=.9)
    ax.set(title=f"Phương sai cộng dồn sau trừ trung bình · {p['train_frames']:,} frame Train",
           xlabel="Số thành phần giữ",ylabel="Tỷ lệ phương sai (%)")
    ax.legend()
    save(fig,directory,"09_cumulative_variance")


def correlations(p):
    directory=sub("09_correlation")
    fig,axes=plt.subplots(1,3,figsize=(12.9,4.7),layout="constrained")
    for ax,(k,a) in zip(axes,p["corr"].items()):
        im=ax.imshow(a,vmin=-1,vmax=1,cmap="RdBu_r")
        ax.grid(False)
        ax.set(title=f"{k} · mean |r| ngoài chéo {p['corr_metric'][k]:.3f}",
               xlabel="Chỉ số chiều",ylabel="Chỉ số chiều")
    fig.colorbar(im,ax=list(axes),shrink=.87,label="Pearson r")
    save(fig,directory,"01_correlation_same_scale")


def hmm_figures(stats,confusions):
    directory=sub("10_hmm_control")
    fig,axes=plt.subplots(1,3,figsize=(12.3,4.2),layout="constrained")
    cap=max(np.max(a) for a in confusions.values())
    for ax,(key,m) in zip(axes,confusions.items()):
        y=ax.imshow(m,cmap="Blues",vmin=0,vmax=cap)
        for (i,j),value in np.ndenumerate(m):
            ax.text(j,i,value,ha="center",va="center",color="white" if value>cap*.55 else INK)
        ax.grid(False)
        ax.set(title=key,xlabel="Dự đoán",ylabel="Nhãn thật",xticks=range(5),yticks=range(5),
               xticklabels=list("aeiou"),yticklabels=list("aeiou"))
    fig.colorbar(y,ax=list(axes),label="WAV ngoài fold",shrink=.8)
    save(fig,directory,"01_confusion_cv")
    fig,axes=plt.subplots(2,2,figsize=(11.3,7.1),layout="constrained")
    for ax,key,title,scale in zip(axes.flat,("cv_accuracy","gaussian_parameters","fit_ms","score_ms"),
          ("CV accuracy (%)","Tham số Gaussian · 5 lớp","Tổng fit 7 fold (s)","Tổng chấm 140 WAV (ms)"),
          (100,1,.001,1)):
        b=ax.bar([r["feature"] for r in stats],[r[key]*scale for r in stats],color=[BLUE,ORANGE,TEAL])
        ax.bar_label(b,fmt="%.0f" if key=="gaussian_parameters" else "%.2f",padding=3)
        ax.margins(y=.2)
        ax.set_title(title)
    save(fig,directory,"02_accuracy_parameters_time")


def math_plots(s,p):
    frame_plot(s)
    gallery(s,s.cosine,"26 hàm cosine thô · xanh dương (+), nâu (−)",sub("02_cosine_bases"),True)
    product_plots(s)
    matrix_plot(s)
    accumulation(s)
    reconstruction(s)
    truncation(s)
    pca_figures(s,p)
    correlations(p)
