"""Render the supplementary tables, plots and readme from measured results."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from extend_hmm import ROOT,EXP,STATE,EM,SPEAKER,SELECTION,read_csv,read_json
from src.visualization import plt,save


def mark(s):
    return f'S{s["states"]}_G{s["mixtures"]}'


def pc(value):
    return "—" if value in ("",None) else f"{100*float(value):.2f}%"


def extended_plots(grid,old,new):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18})
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout="constrained")
    palette=("#257686","#cc744d","#6358a0")
    heat=np.full((8,3),np.nan)
    for r in grid:
        s,m=map(int,(r["states"],r["mixtures"]))
        if r["folds"]=="5":
            heat[s-3,m-1]=100*float(r["accuracy"])
    im=axes[0,0].imshow(heat,cmap="YlGnBu",aspect="auto")
    for i,j in np.ndindex(heat.shape):
        axes[0,0].text(j,i,f"{heat[i,j]:.2f}" if np.isfinite(heat[i,j]) else "—",
                       color="white" if heat[i,j]>80 else "black",ha="center",va="center")
    axes[0,0].set(xticks=range(3),xticklabels=(1,2,3),yticks=range(8),yticklabels=range(3,11),
                  xlabel="Gaussian/state",ylabel="State",title="Accuracy OOF (%)")
    fig.colorbar(im,ax=axes[0,0],fraction=.04)
    for m,color in enumerate(palette,1):
        z=sorted((r for r in grid if r["mixtures"]==str(m) and r["folds"]=="5"),
                 key=lambda r:int(r["states"]))
        for ax,key in zip((axes[0,1],axes[0,2],axes[1,0]),("states","parameters","fit_s")):
            ax.plot([float(r[key]) for r in z],[100*float(r["accuracy"]) for r in z],
                    ".-",label=f"{m} Gaussian/state",color=color)
        axes[1,2].plot([int(r["states"]) for r in z],[100*float(r["speaker_I"]) for r in z],
                       ".-",color=color,label=f"{m} Gaussian/state")
    for ax,label in zip((axes[0,1],axes[0,2],axes[1,0]),("Số state","Tham số của 52 HMM","Tổng thời gian fit 5 fold (s)")):
        ax.set(xlabel=label,ylabel="Accuracy OOF (%)")
    axes[0,1].legend(fontsize=8)
    speakers=(STATE/"by_speaker")
    for row,color in zip((old,grid[0]),(palette[0],palette[1])):
        a=read_csv(speakers/f'{mark(row)}_I45.csv')
        axes[1,1].plot([r["speaker"] for r in a],[100*float(r["accuracy"]) for r in a],
                       marker=".",label=mark(row),color=color)
    axes[1,1].set(xlabel="Speaker",ylabel="OOF (%)",title="Baseline và tốt nhất ở 45 vòng")
    axes[1,1].legend()
    axes[1,2].set(xlabel="Số state",ylabel="Accuracy (%)",title="Speaker I · 52 WAV")
    save(fig,STATE/"figures/extended_grid")


def em_plots(compare):
    changes=read_csv(EM/"parameter_changes_after_45.csv")
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    opts=[f'{mark(r)} · {r["max_iter"]}' for r in compare]
    axes[0,0].bar(opts,[100*float(r["accuracy"]) for r in compare])
    axes[0,0].set(ylabel="Accuracy OOF (%)",title="Kết quả mô hình")
    for row,label in zip(compare,opts):
        a=read_csv(EM/"by_speaker"/f'{mark(row)}_I{row["max_iter"]}.csv')
        axes[0,1].plot([r["speaker"] for r in a],[100*float(r["accuracy"]) for r in a],".-",label=label)
        e=read_json(EM/"full_train"/f'{mark(row)}_I{row["max_iter"]}'/"em.json")
        axes[0,2].plot(range(1,len(e)+1),sorted(x["iterations"] for x in e.values()),label=label)
    axes[0,1].set(xlabel="Speaker",ylabel="Accuracy (%)",title="Theo speaker")
    axes[0,1].legend(fontsize=7)
    axes[0,2].set(xlabel="Xếp theo số vòng",ylabel="Số vòng",title="52 HMM refit")
    bottom=np.zeros(len(compare))
    for k,color in zip(("converged","max_iter","decrease","numeric_warning"),("#25846e","#d38a41","#bc535d","#655e9b")):
        z=[read_json(EM/"full_train"/f'{mark(r)}_I{r["max_iter"]}'/"summary.json")["statuses"].get(k,0) for r in compare]
        axes[1,0].bar(opts,z,bottom=bottom,label=k,color=color)
        bottom+=z
    axes[1,0].legend(fontsize=7)
    axes[1,0].set(ylabel="Số HMM",title="Trạng thái dừng trên toàn Train")
    for r,lab in zip(compare,opts):
        axes[1,1].scatter(float(r["fit_s"]),100*float(r["accuracy"]),label=lab)
    axes[1,1].set(xlabel="Tổng thời gian fit 5 fold (s)",ylabel="OOF (%)",title="Accuracy và chi phí")
    axes[1,1].legend(fontsize=7)
    changes.sort(key=lambda r:-float(r["gain_per_frame"]))
    for row in changes:
        r=read_json(EM/"full_train"/f'S{row["states"]}_G{row["mixtures"]}_I100'/"em.json")[row["code"]]
        y=np.asarray(r["history"])/r["observations"]
        axes[1,2].plot(np.arange(1,len(y)+1),y-y[44],alpha=.55)
    axes[1,2].axvline(45,color="#555",ls="--")
    axes[1,2].set(xlabel="Vòng EM",ylabel="Chênh log-likelihood / frame so với vòng 45",
                  title="Các từ chạm giới hạn cũ",xlim=(35,101))
    for ax in (axes[0,0],axes[1,0]):
        ax.tick_params(axis="x",rotation=22,labelsize=8)
    save(fig,EM/"figures/iterations")
    fig,axes=plt.subplots(2,2,figsize=(13,7),layout="constrained")
    for ax,key in zip(axes.flat,("means","covars","weights","transmat")):
        labels=[f'{r["code"]} · S{r["states"]}G{r["mixtures"]}' for r in changes]
        ax.bar(labels,[float(r[key+"_rms"]) for r in changes],color="#257686")
        ax.tick_params(axis="x",rotation=67,labelsize=6)
        ax.set(title=key,ylabel="RMS độ đổi tham số")
    save(fig,EM/"figures/parameters")


def selection_plot(old,new,report):
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    keys=("accuracy","speaker_I","speaker_median","speaker_min")
    x=np.arange(len(keys))
    for j,r in enumerate((old,new)):
        ax[0].bar(x+(.36*j-.18),[100*float(r[k]) for k in keys],width=.35,
                  label=("Trước" if j==0 else "Sau"))
    ax[0].set(xticks=x,xticklabels=("OOF","Speaker I","Median speaker","Min speaker"),
              ylabel="Accuracy (%)",ylim=(0,105))
    ax[0].legend()
    x=np.arange(2)
    for i,r in enumerate((old,new)):
        ax[1].bar(x[i],int(r["parameters"]),color=("#257686","#cc744d")[i])
    ax[1].set(xticks=x,xticklabels=("Trước","Sau"),ylabel="Tham số của 52 HMM",
              title=f'Mock cũ 84,13% · sau {100*report["mock"]["accuracy"]:.2f}%')
    save(fig,SELECTION/"figures/before_after")


def reports():
    grid=read_csv(STATE/"ranking.csv")
    compare=read_csv(EM/"ranking.csv")
    official=read_json(SELECTION/"official.json")
    new=official["winner"]
    old=next(r for r in grid if mark(r)=="S7_G2")
    top=read_json(SPEAKER/"top_k_metrics.json")
    dist=read_csv(SPEAKER/"prediction_distribution.csv")
    speech=read_csv(SPEAKER/"speaker_comparison.csv")
    speakers=", ".join(read_json(SPEAKER/"representatives.json"))
    init=read_csv(STATE/"initialization_audit.csv")
    init_min=min(int(r["min_mixture_frames"]) for r in init)
    extended_plots(grid,old,new)
    em_plots(compare)
    selection_plot(old,new,official)
    table=["| State | Gaussian | CV | Số tham số | Fit 5 fold (s) | Chấm (s) | Dừng ngưỡng | Max iter | Giảm | Cảnh báo | I |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(grid,key=lambda r:(int(r["states"]),int(r["mixtures"]))):
        table.append(f'| {r["states"]} | {r["mixtures"]} | {pc(r["accuracy"])} | {r["parameters"]} | '
                     f'{float(r["fit_s"]):.2f} | {float(r["infer_s"]):.2f} | {r["converged"]} | '
                     f'{r["max_iter_reached"]} | {r["decrease"]} | {r["numeric_warning"]} | {pc(r["speaker_I"])} |')
    emtab=["| Cấu hình | Giới hạn | CV | SD (đpt) | Hội tụ | Chạm giới hạn | Giảm | Fit 5 fold (s) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(compare,key=lambda r:(mark(r),int(r["max_iter"]))):
        emtab.append(f'| {mark(r)} | {r["max_iter"]} | {pc(r["accuracy"])} | {100*float(r["fold_sd"]):.2f} | '
                     f'{r["converged"]} | {r["max_iter_reached"]} | {r["decrease"]} | {float(r["fit_s"]):.2f} |')
    states=official["full_train"]["statuses"]
    before_after=["| Chỉ số | Trước | Sau |","|---|---:|---:|"]
    for name,key in (("State","states"),("Gaussian/state","mixtures"),("Max iter","max_iter"),("WAV đúng","correct"),
                     ("Tham số","parameters"),("Speaker ≥80%","speakers_ge80"),("Speaker đạt 100%","speakers_100")):
        before_after.append(f'| {name} | {old[key]} | {new[key]} |')
    for name,key in (("CV","accuracy"),("SD fold","fold_sd"),("Speaker I","speaker_I"),("Speaker thấp nhất","speaker_min"),
                     ("Median speaker","speaker_median"),("SD giữa speaker","speaker_sd")):
        before_after.append(f'| {name} | {pc(old[key])} | {pc(new[key])} |')
    before_after.extend((f'| EM dừng theo ngưỡng | 40/52 | {states.get("converged",0)}/52 |',
        f'| EM chạm giới hạn | 11/52 | {states.get("max_iter",0)}/52 |',
        f'| EM giảm likelihood | 1/52 | {states.get("decrease",0)}/52 |',
        f'| Mock Test | 84.13% | {pc(official["mock"]["accuracy"])} |',
        f'| Refit toàn Train (s) | 122.07 | {official["full_train"]["fit_s"]:.2f} |'))
    em_change=read_csv(EM/"changed_predictions.csv")
    switched=[]
    for r in compare:
        if r["max_iter"]!="100":
            continue
        group=[d for d in em_change if d["states"]==r["states"] and d["mixtures"]==r["mixtures"]]
        good=sum(d["correct_45"]=="False" and d["correct_100"]=="True" for d in group)
        bad=sum(d["correct_45"]=="True" and d["correct_100"]=="False" for d in group)
        switched.append(f'{mark(r)} đổi {len(group)} WAV ({good} sai→đúng, {bad} đúng→sai)')
    impact=" · ".join(switched)
    (STATE/"README.md").write_text("# Lưới mở rộng 3–10 state\n\n"
        +"Dùng lại 75 lượt cũ và 45 lượt mới, mỗi lượt gồm 52 HMM. Tổng thời gian là tổng theo fold trong các đợt song song. "
        +f"Nhóm nhỏ nhất khi khởi tạo trong lưới mới có {init_min} frame/mixture.\n\n"
        +"\n".join(table)+f'\n\nTốt nhất giới hạn 45 là {mark(grid[0])} với {pc(grid[0]["accuracy"])}. '
        +"Heatmap đánh dấu từng ô accuracy, ba đường lần lượt là 1–3 thành phần; hình chi phí dùng thời gian fit và số tham số của 52 HMM. "
        +"Cột và đường theo speaker cho biết chênh lệch giữa 20 người và speaker I. Các frame liên tiếp tương quan, nên số frame khởi tạo không tương đương số quan sát độc lập.\n")
    (EM/"README.md").write_text("# Giới hạn EM 45 và 100\n\n"+"\n".join(emtab)
        +f"\n\n**Thay đổi dự đoán.** {impact}. [CSV đối chiếu](changed_predictions.csv)."
        +"\n\nGiới hạn là trần. hmmlearn dừng khi cải thiện nhỏ hơn tolerance hoặc đã tới trần, nên bước giảm cũng có thể kết thúc sớm. "
        +"Các likelihood trong monitor là mục tiêu quan sát trước bước cập nhật của vòng, còn snapshot là tham số sau bước cập nhật. "
        +"Mỗi đường trong hình EM dùng độ tăng trên mỗi frame, so với vòng 45 của chính từ đó. "
        +"Bốn hình tham số dùng RMS của hiệu hai mảng tại hai giới hạn. Độ đổi variance phụ thuộc thang hệ số. "
        +"Sự có mặt của prior có thể tạo giảm likelihood quan sát, nhưng chưa cô lập nguyên nhân của mỗi bước giảm.\n")
    (SELECTION/"README.md").write_text("# Mô hình chính thức trước và sau\n\n"+"\n".join(before_after)
        +"\n\nChọn theo đủ 5 fold, accuracy, số tham số, độ ổn định fit, SD fold, rồi chi phí huấn luyện. "
        +"Hình trái đặt OOF, speaker I, median và min lên cùng thang %. Hình phải là số tham số tự do. Thời gian refit cũ chạy tuần tự, refit mới chia tối đa 10 worker theo từ; không dùng tỷ số này để kết luận kiến trúc nhanh hơn. "
        +"Các fold đã được dùng nhiều lần để chọn mô hình, vì vậy điểm tốt nhất là kết quả model selection trên Train. "
        +"Mock là diễn tập fold 1, Test chính thức chờ giảng viên.\n")
    i,others=(next(r for r in speech if r["speaker"]==k) for k in ("I","others"))
    params=read_csv(SPEAKER/"fold2_parameters.csv")
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    codes=("VC052","VC008")
    tags=("Thổ địa","Trước","50 từ khác")
    groups=[[r for r in params if r["code"]==c] for c in codes]+[[r for r in params if r["code"] not in codes]]
    for ax,key,title in zip(axes,("variance_median","weight","stay"),
                            ("Median variance diagonal","Mixture weight","P tự lặp")):
        ax.boxplot([[float(r[key]) for r in g] for g in groups],tick_labels=tags,showfliers=False)
        ax.set_title(title)
    save(fig,SPEAKER/"figures/overpredicted_parameters")
    summary_variance={c:round(float(np.median([float(r["variance_median"]) for r in params if r["code"]==c])),3)
                           for c in sorted({r["code"] for r in params})}
    points=read_csv(SPEAKER/"block_sensitivity.csv")
    effects=[]
    for block in ("static","delta","delta2"):
        z=[r for r in points if r["block_omitted"]==block and r["truth"]!=r["full_winner"]]
        median=np.median([float(r["projected_truth_minus_winner"])-float(r["full_truth_minus_winner"]) for r in z])
        crossed=sum(float(r["projected_truth_minus_winner"])>0 for r in z)
        effects.append(f"{block}: đổi biên median {median:+.2f}/frame, đảo thứ tự cặp {crossed}/{len(z)}")
    sensitivity=" · ".join(effects)
    over="; ".join(f'{r["word"]} {r["predictions"]} lần ({r["false"]} sai)' for r in dist[:3])
    (SPEAKER/"README.md").write_text("# Chẩn đoán Speaker I\n\n52 WAV, 52 mã nhãn, 16 kHz mono PCM16. "
        +"Tất cả score được tái lập từ HMM fit ngoài fold 2. [Phân tích](ANALYSIS.md) · [Toàn bộ score](predictions_and_scores.csv).\n")
    (SPEAKER/"ANALYSIS.md").write_text(f"""# Phân tích speaker I

Không thấy file thiếu, lỗi đọc, lệch mã hoặc sai metadata. Kiểm tra nội dung phát âm bằng nghe thủ công chưa thực hiện, nên chưa xác nhận nhãn theo âm thanh.

- **Âm học.** Hộp là phân phối theo WAV của {speakers} và nhóm 19 speaker còn lại. Median vùng giữ I {float(i["retained_ms"]):.0f} ms, nhóm còn lại {float(others["retained_ms"]):.0f} ms. Tỷ số RMS vùng trong/ngoài {float(i["region_to_edge_rms_db"]):.1f} và {float(others["region_to_edge_rms_db"]):.1f} dB. Median spectral centroid vùng giữ của I là {float(i["spectral_centroid_hz"]):.0f} Hz, nhóm còn lại {float(others["spectral_centroid_hz"]):.0f} Hz. RMS thô có thể phụ thuộc mức ghi âm; tỷ số vùng trong/ngoài dùng biên VAD, không phải SNR có nhãn.
- **Phân đoạn.** Hình waveform, STE, spectrogram và MFCC có vạch biên xanh và cùng thang khi đối chiếu hai bản thu một từ. STE chuẩn hóa theo đỉnh từng WAV. Dấu hiệu năng lượng ngoài vùng giữ chỉ là cờ chẩn đoán, không thay thế đánh dấu âm vị.
- **MFCC.** Hình c1–c2 là chiếu trực tiếp hai hệ số. Ba nhóm MFCC tĩnh, Delta, Delta-Delta vẽ mean ± SD theo hệ số. CSV đo độ lệch mean của từng block theo variance Train fold 2 đối với nhãn thật và nhãn dự đoán. Đây là phép so sánh đặc trưng, không phải phân rã likelihood HMM.
- **Forward.** Top-1 {top["top1"]}/52, top-3 {top["top3"]}/52, top-5 {top["top5"]}/52, median hạng thật {top["median_rank"]}. Hình trái đếm WAV theo hạng thật. Hình phải đếm nhãn dự đoán, gồm {over}. Margin là chênh điểm log-likelihood.
- **Mô hình.** Median của median variance diagonal theo component là {summary_variance["VC052"]} cho Thổ địa và {summary_variance["VC008"]} cho Trước. Median qua 52 lớp là {np.median(list(summary_variance.values())):.3f}. CSV tham số có trọng số, tự lặp và chuyển tiếp. CSV Viterbi lưu state theo frame cùng score thô và theo frame trong bảng dự đoán. Độ rộng quan sát này không tự chứng minh rằng variance, transition hoặc một block MFCC gây ra nhầm lẫn.

**Độ nhạy theo block.** Mỗi điểm so biên thật trừ top-1 gốc của cùng một WAV sai, trước và sau khi bỏ một block 13 chiều khỏi Gaussian. Vạch ngang 0 là nơi hai nhãn đổi thứ tự. Đường chéo là biên giống nhau. Không refit, không đổi pipeline chính thức và không dùng các điểm này để chọn cấu hình. {sensitivity}. Do Forward tổng qua mixture và state, đây là phép thử độ nhạy, không phải phép cộng độc lập ba đóng góp.

Bằng chứng xác nhận chênh lệch phân bố và lỗi tập trung, chưa xác định lỗi gán nhãn, giọng địa phương, thiết bị hoặc nguyên nhân chính xác. Tất cả 52 WAV của speaker I tiếp tục tham gia đánh giá ở fold 2.
""")
    for rel in ("README.md","REPORT.md","QUICK_TEST.md","analysis/CURRENT_STATUS.md","analysis/EXPERIMENT_RESULTS.md",
                "analysis/EXPERIMENT_ANALYSIS.md","analysis/IMPLEMENTATION_DETAILS.md","analysis/ARTIFACT_INDEX.md",
                "analysis/KNOWN_ISSUES.md","analysis/LECTURER_REQUIREMENTS_CHECKLIST.md","analysis/TEST_READINESS.md"):
        path=ROOT/rel
        text=path.read_text()
        tag="<!-- extended-bt4 -->"
        tail="\n".join(text.splitlines()[1:])
        if tag in tail:
            tail=tail.split(tag,2)[-1].lstrip("\n")
        base="../experiments" if path.parent.name=="analysis" else "experiments"
        msg=(f'Phiên bản bổ sung chọn **{mark(new)}, tối đa {new["max_iter"]} vòng EM**, '
             f'OOF **{new["correct"]}/1.040 ({pc(new["accuracy"])})**, Mock **{pc(official["mock"]["accuracy"])}**. '
             +("CLI mặc định nạp bundle mới. " if official["changed"] else "CLI mặc định giữ bundle baseline. ")
             +'Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. '
             f'[So sánh trước/sau]({base}/selection/README.md) · [Lưới 24 cấu hình]({base}/extended_states/README.md) · '
             f'[Giới hạn EM]({base}/em_iteration_study/README.md) · [Speaker I]({base}/speaker_I_analysis/ANALYSIS.md).')
        if rel=="README.md" and official["changed"]:
            msg+=" Lệnh train của CLI refit cấu hình đã khóa. Toàn bộ nghiên cứu được tái lập bằng scripts/extend_hmm.py và scripts/speaker_i.py."
        if rel.endswith("QUICK_TEST.md") or rel.endswith("TEST_READINESS.md"):
            msg+=" Báo cáo Test ghi riêng số WAV phát hiện, đọc được, chấm được và có nhãn hợp lệ. Cảnh báo hiển thị ở terminal và TEST_REPORT.md."
        path.write_text(text.splitlines()[0]+f"\n\n{tag}\n\n> {msg}\n\n{tag}\n\n"+tail.lstrip("\n")+"\n")


if __name__=="__main__":
    reports()
