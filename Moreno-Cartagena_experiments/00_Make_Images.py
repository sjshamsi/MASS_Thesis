# %% [markdown]
# **Colab Instructions**

# %%
import os

try:
    import google.colab
    COLAB = True
    print("Note: using Google CoLab")
except:
    print("Note: not using Google CoLab")
    COLAB = False

### Setting paths
if COLAB:
    from google.colab import drive, runtime
    drive.mount('/content/drive')

    base_directory = '/content/drive/MyDrive/Thesis/'
    lightcurves_by_name_file = os.path.join(base_directory, 'lightcurves_by_name_1day_binned.pkl')
    lightcurves_by_oid_file = os.path.join(base_directory, 'lightcurves_by_oid_1day_binned.pkl')
    images_by_name_file = os.path.join(base_directory, '50x50_Equivalent_histograms_by_name.pkl')
    images_by_oid_file = os.path.join(base_directory, '50x50_Equivalent_histograms_by_oid.pkl')
    dmdt_functions_file_dir = os.path.join(base_directory, 'dmdt_functions.py')
    PIL_2x2_LC_DMDT_by_name_file = os.path.join(base_directory, 'Moreno-Cartagena_experiments/2x2_LC_DMDT_PIL_by_name.pkl')
else:
    base_directory = '/home/shoaib/ZTFDataChallenge/'
    lightcurves_by_name_file = os.path.join(base_directory, 'lightcurves_by_name_1day_binned.pkl')
    lightcurves_by_oid_file = os.path.join(base_directory, 'lightcurves_by_oid_1day_binned.pkl')
    images_by_name_file = os.path.join(base_directory, 'dmdt_Analysis/Equivalent_Bins_50x50/50x50_Equivalent_histograms_by_name.pkl')
    images_by_oid_file = os.path.join(base_directory, 'dmdt_Analysis/Equivalent_Bins_50x50/50x50_Equivalent_histograms_by_oid.pkl')
    dmdt_functions_file_dir = os.path.join(base_directory, 'GDrive_Sync/')
    PIL_2x2_LC_DMDT_by_name_file = os.path.join(base_directory, 'GDrive_Sync/Moreno-Cartagena_experiments/2x2_LC_DMDT_PIL_by_name.pkl')

# %% [markdown]
# **Importing other things**

# %%
### Importing common items
import io
import sys
sys.path.insert(0, dmdt_functions_file_dir)
from dmdt_functions import *

import pandas as pd
from PIL import Image

from tqdm.std import tqdm
tqdm.pandas(desc="Lightcurves Processed")

from pandarallel import pandarallel
pandarallel.initialize(progress_bar='tqdm', nb_workers=10)

import matplotlib.pyplot as plt
plt.style.use('classic')
# plt.style.use('seaborn-v0_8')
# plt.style.use('seaborn-v0_8-colorblind')
plt.rcParams['axes.grid'] = False

# %%
lightcurves_by_name = pd.read_pickle(lightcurves_by_name_file)
lightcurves_by_name = lightcurves_by_name.merge(right=pd.read_pickle(images_by_name_file)[['name', 'r_histogram_1day', 'g_histogram_1day']],
                                                on='name', how='inner')

lightcurves_by_name = lightcurves_by_name.dropna(axis=0)
# lightcurves_by_name = lightcurves_by_name.sample(frac=0.1)

lightcurves_by_name

# %%
def return_2x2_lc_dmdt_PIL(row):
    r_LC, g_LC, r_hist, g_hist = row['r_lightcurve'], row['g_lightcurve'], row['r_histogram_1day'], row['g_histogram_1day']

    fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(8, 8))

    draw_lightcurve(ax=axs[0, 0], band='r', lightcurve=r_LC)
    draw_lightcurve(ax=axs[1, 0], band='g', lightcurve=g_LC)
    draw_single_channel_histogram(ax=axs[0, 1], histogram=r_hist, band='r')
    draw_single_channel_histogram(ax=axs[1, 1], histogram=g_hist, band='g')

    for ax in axs[:, 0]:
        ax.get_legend().remove()

    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_xlabel("")
        ax.set_ylabel("")

    plt.tight_layout(pad=0)
    plt.margins(0)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    buf.seek(0)
    PIL_img = Image.open(buf).resize((256, 256), Image.Resampling.LANCZOS).convert("RGB")
    return PIL_img

# %%
lightcurves_by_name['2x2_LC_DMDT_PIL'] = lightcurves_by_name.parallel_apply(return_2x2_lc_dmdt_PIL, axis=1)

# %%
lightcurves_by_name[['name', 'type', '2x2_LC_DMDT_PIL']].to_pickle(PIL_2x2_LC_DMDT_by_name_file)

# %%



