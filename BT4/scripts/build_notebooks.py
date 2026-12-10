"""Build the eight result-reading notebooks without launching training."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
STAGES=(
    ("00_dataset_audit","Kiểm kê dataset","dataset_summary.json","00_dataset"),
    ("01_preprocessing","Giữ toàn bộ vùng từ","frame_statistics.csv","01_preprocessing"),
    ("02_mfcc_extraction","Trích xuất MFCC 39 chiều","frame_statistics.csv","02_mfcc"),
    ("03_gmm_hmm_training","GMM-HMM và khởi tạo","locked.json","03_hmm"),
    ("04_em_convergence","Hội tụ EM","final_em.json","04_em"),
    ("05_hyperparameter_tuning","Lưới nStates × nMixes","cv_grid.csv","06_grid"),
    ("06_validation_results","Validation ngoài fold","validation_metrics.json","07_validation"),
    ("07_final_model_and_inference","Refit và inference","mock/mock_metrics.json","08_test"),
)
for slug,title,filename,figures in STAGES:
    setup='''from pathlib import Path
from itertools import islice
from IPython.display import Image, display
import csv
import json

root = next(p for p in [Path.cwd(), Path.cwd().parent] if (p/'config.json').exists())
'''
    body=f'''path = root/'results'/{filename!r}
if path.suffix == '.json':
    result = json.loads(path.read_text())
    print(dict(islice(result.items(), 8)))
else:
    with path.open(encoding='utf-8-sig') as handle:
        for row in islice(csv.DictReader(handle), 15):
            print(row)
for picture in sorted((root/'outputs'/{figures!r}).glob('*.png')):
    display(Image(filename=str(picture), width=960))
'''
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":
        {"display_name":"Python 3","language":"python","name":"python3"}},
        cells=[dict(id="introduction",cell_type="markdown",metadata={},
                    source=f"# {title}\n\nĐọc kết quả thực tế đã lưu. Xem [phân tích](../analysis/EXPERIMENT_ANALYSIS.md)."),
               dict(id="saved-outputs",cell_type="code",metadata={},execution_count=None,
                    outputs=[],source=setup+"\n"+body)])
    (ROOT/"notebooks"/f"{slug}.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+"\n")
