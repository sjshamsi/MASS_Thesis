# %%
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# %%
def plot_all_cms(root_dir, filename="confusion_matrix_test_set.png", crop_bottom=None, crop_left=None):
    subdirs = [d for d in os.listdir(root_dir) 
               if os.path.isfile(os.path.join(root_dir, d, filename))]
    
    subdirs.sort()

    n = len(subdirs)
    cols = 3
    rows = int(np.ceil(n / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))

    # Flatten axes in case of multiple rows/cols
    axes = axes.flatten()

    for ax, subdir in zip(axes, subdirs):
        img_path = os.path.join(root_dir, subdir, filename)
        if os.path.exists(img_path):
            img = mpimg.imread(img_path)
            
            if crop_bottom > 0:
                img = img[:-crop_bottom, :, :]
            if crop_left > 0:
                img = img[:, crop_left:, :]

            ax.imshow(img)
            ax.set_title(subdir, fontsize=22, y=0.95)
            ax.axis("off")  # remove ticks/labels
        else:
            ax.axis("off")

    # Hide any unused axes
    for ax in axes[len(subdirs):]:
        ax.axis("off")

    plt.tight_layout(pad=0)
    fig.savefig(os.path.join(root_dir, 'all_CMs.png'), dpi=300)
    plt.close(fig)

# %%
root_dir = "/home/shoaib/ZTFDataChallenge/GDrive_Sync/EquivBins_50x50/Various_ByName_Imbalanced_weightedCCE_ValidLoss_3QSOClasses/"
plot_all_cms(root_dir, crop_bottom=160, crop_left=160)

# %%
# your existing extractor (kept as-is, just added encoding)
def extract_classification_reports(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    pattern = re.compile(
        r"(?ms)^Test-Set Classification Report:\s*\n.*?^weighted avg.*(?:\n|$)"
    )
    return [m.group(0) for m in pattern.finditer(text)]

# parse a single report string into a DataFrame
def parse_report_to_df(report_text: str) -> pd.DataFrame:
    lines = report_text.splitlines()

    # regex for normal rows: <label> <precision> <recall> <f1-score> <support>
    row_re = re.compile(
        r"^\s*(?P<label>\S(?:.*\S)?)\s+"
        r"(?P<precision>\d+\.\d+)\s+"
        r"(?P<recall>\d+\.\d+)\s+"
        r"(?P<f1>\d+\.\d+)\s+"
        r"(?P<support>\d+)\s*$"
    )

    # regex for the accuracy summary line (different layout)
    acc_re = re.compile(
        r"^\s*accuracy\s+"
        r"(?P<spaces>.+?)?"          # gobble spacing
        r"(?P<f1>\d+\.\d+)\s+"       # sklearn prints accuracy under 'f1-score' column position
        r"(?P<support>\d+)\s*$",
        re.IGNORECASE
    )

    rows = []
    for ln in lines:
        # skip header/separator/blank lines
        if not ln.strip():
            continue
        if "Classification Report" in ln or "precision" in ln and "recall" in ln:
            continue

        m = row_re.match(ln)
        if m:
            rows.append({
                "label": m.group("label"),
                "precision": float(m.group("precision")),
                "recall": float(m.group("recall")),
                "f1-score": float(m.group("f1")),
                "support": int(m.group("support")),
                "is_summary": m.group("label").lower() in {"macro avg", "weighted avg"}
            })
            continue

        m = acc_re.match(ln)
        if m:
            rows.append({
                "label": "accuracy",
                "precision": None,
                "recall": None,
                "f1-score": float(m.group("f1")),  # accuracy sits under f1-score column in printout
                "support": int(m.group("support")),
                "is_summary": True
            })

    df = pd.DataFrame(rows, columns=["label", "precision", "recall", "f1-score", "support", "is_summary"])
    return df

# convenience: parse all reports in a file, return one concatenated df with a report_id column
def parse_all_reports(filepath) -> pd.DataFrame:
    reports = extract_classification_reports(filepath)
    dfs = []
    for i, rep in enumerate(reports, start=1):
        df = parse_report_to_df(rep)
        df.insert(0, "report_id", i)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(
        columns=["report_id", "label", "precision", "recall", "f1-score", "support", "is_summary"]
    )

# %%
log_files = [os.path.join(root_dir, d, 'log.txt') for d in os.listdir(root_dir) if os.path.isfile(os.path.join(root_dir, d, 'log.txt'))]
log_files

# %%
'/home/shoaib/ZTFDataChallenge/GDrive_Sync/EquivBins_50x50/Various_ByName_Imbalanced_weightedCCE_ValidLoss_3QSOClasses/efficientvit_b0/log.txt'.rsplit('/', 2)[1]

# %%
dfs = [parse_all_reports(path) for path in log_files]

for path, df in zip(log_files, dfs):
	model_name = path.rsplit('/', 2)[1]
	df.insert(loc=0, column="model_name", value=model_name)

dfs[3]

# %%
pd.concat(dfs)

# %%
pd.concat(dfs).to_csv(os.path.join(root_dir, 'all_classification_reports.csv'))


