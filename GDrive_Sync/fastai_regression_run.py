### Importing common items
import os
from datetime import datetime
import shutil
import timm
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

import statsmodels.api as sm
from statsmodels.robust.robust_linear_model import RLM

import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')
plt.style.use('seaborn-v0_8-colorblind')
plt.rcParams['axes.grid'] = False

from fastai.metrics import mae, mse, rmse, msle
from fastai.callback.tracker import SaveModelCallback, EarlyStoppingCallback, CSVLogger
from fastai.vision.all import *



class MyLogger:
    def __init__(self, logfile_path):
        self.logfile_path = logfile_path

    def log_write(self, string):
        with open(self.logfile_path, 'a') as f:
            f.write(string)

    def log_separator(self, symbol="*", width=60):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = symbol * width
        self.log_write(f"\n{line}\n")
        self.log_write(f"LOG - {now}\n")
        self.log_write(f"{line}\n\n")



class FastaiRun:
    def __init__(self, save_directory, image_df,
                 image_df_Xcol='X',
                 image_df_ycol='y',
                 pass_if_nonempty_dir=True,
                 overwrite_save_directory=False,
                 train_valid_test=(0.75, 0.15, 0.15),
                 image_resize_pixels=224,
                 batch_size=64,
                 dataloaders=None,
                 MSELossFlat_weights=None,
                 loss_function=MSELossFlat,
                 cnn_model=None,
                 pretrained=True,
                 learner=None,
                 learning_rate=None,
                 epochs=20,
                 freeze_epochs=1,
                 CallBack_monitor='valid_loss',
                 CallBack_comp=np.less
            ):
        self.save_directory = save_directory
        self.image_df = image_df
        self.image_df_Xcol = image_df_Xcol
        self.image_df_ycol = image_df_ycol
        self.pass_if_nonempty_dir = pass_if_nonempty_dir
        self.overwrite_save_directory = overwrite_save_directory
        self.train_pc = train_valid_test[0]
        self.valid_pc = train_valid_test[1]
        self.test_pc = train_valid_test[2]
        self.image_resize_pixels = image_resize_pixels
        self.batch_size = batch_size
        self.dataloaders = dataloaders
        self.MSELossFlat_weights = MSELossFlat_weights
        self.loss_function = loss_function
        self.cnn_model = cnn_model
        self.pretrained=pretrained,
        self.learner = learner
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.freeze_epochs = freeze_epochs
        self.CallBack_monitor = CallBack_monitor
        self.CallBack_comp = CallBack_comp

        self._setup()
        

    def _setup(self):
        self._prepare_empty_directory()
        self.logger = MyLogger(self.save_directory + "log.txt")
        self.logger.log_separator()
        self.logger.log_write('Input Parameters:\n')
        self._log_params()
        self._manage_image_df()
        self._make_dataloaders()
        self._set_loss_function()
        self._make_learner()

    
    def _log_params(self):
        self.logger.log_write('save_directory:\t\t\t' + str(self.save_directory) + '\n')
        self.logger.log_write('image_df_Xcol:\t\t\t' + str(self.image_df_Xcol) + '\n')
        self.logger.log_write('image_df_ycol:\t\t\t' + str(self.image_df_ycol) + '\n')
        self.logger.log_write('pass_if_nonempty_dir:\t\t\t' + str(self.pass_if_nonempty_dir) + '\n')
        self.logger.log_write('overwrite_save_directory:\t\t\t' + str(self.overwrite_save_directory) + '\n')
        self.logger.log_write('train_valid_test_ratios:\t\t\t' + str((self.train_pc, self.valid_pc, self.test_pc)) + '\n')
        self.logger.log_write('image_resize_pixels:\t\t\t' + str(self.image_resize_pixels) + '\n')
        self.logger.log_write('batch_size:\t\t\t' + str(self.batch_size) + '\n')
        self.logger.log_write('dataloaders:\t\t\t' + str(self.dataloaders) + '\n')
        self.logger.log_write('MSELossFlat_weights:\t\t\t' + str(self.MSELossFlat_weights) + '\n')
        self.logger.log_write('loss_function:\t\t\t' + str(self.loss_function) + '\n')
        self.logger.log_write('cnn_model:\t\t\t' + str(self.cnn_model) + '\n')
        self.logger.log_write('learner:\t\t\t' + str(self.learner) + '\n')
        self.logger.log_write('learning_rate:\t\t\t' + str(self.learning_rate) + '\n')
        self.logger.log_write('epochs:\t\t\t' + str(self.epochs) + '\n')
        self.logger.log_write('freeze_epochs:\t\t\t' + str(self.freeze_epochs) + '\n')
        self.logger.log_write('CallBack_monitor:\t\t\t' + str(self.CallBack_monitor) + '\n')
        self.logger.log_write('CallBack_comp:\t\t\t' + str(self.CallBack_comp))
        self.logger.log_write('\n\n')


    def _prepare_empty_directory(self):
        if os.path.exists(self.save_directory):
            if not os.path.isdir(self.save_directory):
                raise NotADirectoryError(f"Path exists but is not a directory: {self.save_directory}")
            if self.pass_if_nonempty_dir:
                raise ValueError(f'Save directory is not empty and the object will pass it: {self.save_directory}')
            if self.overwrite_save_directory:
                shutil.rmtree(self.save_directory)
                return self._prepare_empty_directory()
            # if os.listdir(self.save_directory): raise FileExistsError(f"Directory '{self.save_directory}' is not empty.")
        else:
            os.makedirs(self.save_directory)

    
    def _manage_image_df(self):
        self.image_df = self.image_df.dropna(axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
        self.train_df, self.test_df = train_test_split(self.image_df, test_size=self.test_pc, random_state=42)
        plot_regressor_distribution(regressor_series=self.image_df[self.image_df_ycol], save_path=self.save_directory + 'regressor_distribution.png')
        

    def _make_dataloaders(self):
        if self.dataloaders is None:
            datablock = DataBlock(
                blocks=(ImageBlock, RegressionBlock),
                get_x=lambda df: df[self.image_df_Xcol],
                get_y=lambda df: df[self.image_df_ycol],
                splitter=RandomSplitter(valid_pct=self.valid_pc, seed=42),
                item_tfms=Resize(self.image_resize_pixels)
            )
            self.dataloaders = datablock.dataloaders(self.train_df, bs=self.batch_size)
        
        self.dataloaders.show_batch(max_n=9, figsize=(6, 6))
        plt.savefig(self.save_directory + 'sample_batch.png', dpi=600)
        plt.close()


    def _set_loss_function(self):
        pass


    def _find_learning_rate_min(self):
        if self.learning_rate is None:
            learning_rate = self.learner.lr_find(show_plot=True)
            plt.savefig(self.save_directory + 'learning_rate_valley.png', dpi=600)
            plt.close()
            self.learning_rate = learning_rate.valley


    def _make_learner(self):
        if self.learner is None:
            self.learner = vision_learner(self.dataloaders, self.cnn_model, pretrained=self.pretrained,
                                          loss_func=self.loss_function, metrics=[mae, mse, rmse, msle],
                                          y_range=(self.image_df[self.image_df_ycol].min(), self.image_df[self.image_df_ycol].max()))
        try:
            self.logger.log_write('Learner Summary:\n' + str(self.learner.summary()) + '\n\n')
        except RuntimeError as e:
            self.logger.log_write('Learner Summary Failed:\n' + str(e) + '\n\n')


    def start_learning(self):
        if os.path.exists(self.save_directory + 'best_model.pth'):
            self.learner.load(self.save_directory + 'best_model')
        else:
            self._find_learning_rate_min()
            self.learner.fine_tune(self.epochs, base_lr=self.learning_rate, freeze_epochs=self.freeze_epochs,
                                   cbs=[SaveModelCallback(monitor=self.CallBack_monitor, comp=self.CallBack_comp, fname=self.save_directory + 'best_model', with_opt=True),
                                        EarlyStoppingCallback(monitor=self.CallBack_monitor, comp=self.CallBack_comp, min_delta=0.005, patience=3),
                                        CSVLogger(fname=self.save_directory + 'history.csv')
                                    ]
                                )
            self.learner.recorder.plot_loss()
            plt.savefig(self.save_directory + 'learning_loss_plot.png', dpi=600)
            plt.close()

            self.learner.recorder.plot_metrics()
            plt.savefig(self.save_directory + 'learning_metrics_plot.png', dpi=600)
            plt.close()

        self.logger.log_write('Final Parameters:\n')
        self._log_params()


    def _log_classification_report(self, preds, targets, class_names, log_message):
        predicted_classes = torch.argmax(preds, dim=1)
        scikit_classification_report = classification_report(targets, predicted_classes, target_names=class_names)
        self.logger.log_write(log_message + ':\n' + str(scikit_classification_report) + '\n\n')


    def _save_confusion_matrix(self, interp, cm_filename):
        confusion_matrix = interp.confusion_matrix()
        confusion_matrix_percent = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis] * 100
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(confusion_matrix_percent, cmap='Blues', interpolation='nearest')

        # Add text annotations
        for i in range(len(confusion_matrix_percent)):
            for j in range(len(confusion_matrix_percent[i])):
                text = f"{confusion_matrix_percent[i, j]:.1f}%\n({int(confusion_matrix[i, j])})"
                color = "white" if confusion_matrix_percent[i, j] > 50 else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, size=18)

        # ax.set_title("Linear Bin Histograms minus Mean Background")
        ax.set_xlabel("Predicted Label", size=18)
        ax.set_ylabel("True Label", size=18)
        ax.set_xticks(range(len(interp.vocab)))
        ax.set_yticks(range(len(interp.vocab)))
        ax.set_xticklabels(interp.vocab, size=16)
        ax.set_yticklabels(interp.vocab, size=16)
        # plt.colorbar(im, fraction=0.04)

        plt.savefig(self.save_directory + cm_filename + '.png', dpi=600)
        plt.close()

    
    def save_classification_results(self):
        # logging validation fold classification report
        preds, targets = self.learner.get_preds()
        class_names = self.dataloaders.vocab
        self._log_classification_report(preds, targets, class_names, 'Cross-Validation Fold Classification Report')

        # logging test classification report
        self.test_dataloaders = self.learner.dls.test_dl(self.test_df, with_labels=True)
        preds, targets = self.learner.get_preds(dl=self.test_dataloaders)
        class_names = self.test_dataloaders.vocab
        self._log_classification_report(preds, targets, class_names, 'Test-Set Classification Report')

        self.interp = ClassificationInterpretation.from_learner(self.learner)
        self.interp.plot_top_losses(k=6, figsize=(6, 6))  # Show 5 samples with largest loss
        plt.savefig(self.save_directory + 'top_losses_cv_fold.png', dpi=600)
        plt.close()
        self.interp.plot_top_losses(k=6, figsize=(6, 6), largest=False)  # Show 5 samples with lowest loss
        plt.savefig(self.save_directory + 'bottom_losses_cv_fold.png', dpi=600)
        plt.close()

        self.test_interp = ClassificationInterpretation.from_learner(self.learner, dl=self.test_dataloaders)
        self.test_interp.plot_top_losses(k=6, figsize=(6, 6))  # Show 5 samples with largest loss
        plt.savefig(self.save_directory + 'top_losses_test_set.png', dpi=600)
        plt.close()
        self.test_interp.plot_top_losses(k=6, figsize=(6, 6), largest=False)  # Show 5 samples with lowest loss
        plt.savefig(self.save_directory + 'bottom_losses_test_set.png', dpi=600)
        plt.close()

        # Now plotting confusion matrices
        self._save_confusion_matrix(self.interp, 'confusion_matrix_cv_fold')
        self._save_confusion_matrix(self.test_interp, 'confusion_matrix_test_set')
        
        self.logger.log_write('\n\n\n\n')


@patch
@delegates(subplots)
def plot_metrics(self: Recorder, nrows=None, ncols=None, figsize=None, **kwargs):
    metrics = np.stack(self.values)
    names = self.metric_names[1:-1]
    n = len(names) - 1
    if nrows is None and ncols is None:
        nrows = int(math.sqrt(n))
        ncols = int(np.ceil(n / nrows))
    elif nrows is None: nrows = int(np.ceil(n / ncols))
    elif ncols is None: ncols = int(np.ceil(n / nrows))
    figsize = figsize or (ncols * 6, nrows * 4)
    fig, axs = subplots(nrows, ncols, figsize=figsize, **kwargs)
    axs = [ax if i < n else ax.set_axis_off() for i, ax in enumerate(axs.flatten())][:n]
    for i, (name, ax) in enumerate(zip(names, [axs[0]] + axs)):
        ax.plot(metrics[:, i], color='#1f77b4' if i == 0 else '#ff7f0e', label='valid' if i > 0 else 'train')
        ax.set_title(name if i > 1 else 'losses')
        ax.legend(loc='best')


def plot_regressor_distribution(regressor_series, save_path):
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8,6))
    counts, bin_edges, _ = plt.hist(regressor_series.to_numpy(), bins='fd', edgecolor='black', alpha=0.7, density=True)
    ax.set_xlabel(f'{regressor_series.name}', size=14)
    ax.set_ylabel('Normalised Counts', size=14)

    plt.savefig(save_path, dpi=600)
    plt.close()