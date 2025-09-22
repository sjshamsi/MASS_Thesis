import os
import math
from PIL import Image
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')
plt.style.use('seaborn-v0_8-colorblind')
plt.rcParams['axes.grid'] = False


img_paths = []
for root, dirs, files in os.walk('/home/shoaib/ZTFDataChallenge/GoogleDrive//'):
    for name in files:
        if name == 'confusion_matrix.png':
            full_path = os.path.join(root, name)
            img_paths.append(full_path)
model_names = [path.split('/')[-2] for path in img_paths]

ncols=4
nrows=math.ceil(len(model_names) / 4)
fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols * 5, nrows * 5))

for ax, path, model_name in zip(axs.flatten(), img_paths, model_names):
    image = Image.open(path)
    ax.imshow(image)
    ax.set_title(model_name, size=18, y=0.91)
    # for spine in ax.spines.values():
        # spine.set_visible(False)  # Optional: also hide borders
    ax.set(xticks=[], yticks=[], xlabel='', ylabel='')

plt.tight_layout()
# plt.show()
plt.savefig('/home/shoaib/ZTFDataChallenge/GoogleDrive/LCsByName_ImbalancedTraining_F1Metric_UnweightedCrossEntropLoss_3QSOClasses/all_CMs.png')