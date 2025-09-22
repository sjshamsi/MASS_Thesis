### Importing common items
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')
plt.style.use('seaborn-v0_8-colorblind')
plt.rcParams['axes.grid'] = False

from fastai.metrics import F1Score, Precision, Recall
from fastai.callback.tracker import SaveModelCallback, EarlyStoppingCallback, CSVLogger
from fastai.vision.all import *
import textwrap



def _ask_yes_no(prompt="Continue? (y/n): "):
    ans = input(prompt).strip().lower()
    if ans == "y": return True
    elif ans == "n": return False
    else:
        print("Please answer 'y' or 'n'.")
        return _ask_yes_no(prompt=prompt)


class MyLogger:
    def __init__(self, logfile_path):
        self.logfile_path = logfile_path
        if Path(self.logfile_path).exists():
            Path(self.logfile_path).unlink()

    def log_write(self, string):
        with open(self.logfile_path, 'a') as f:
            f.write(string)

    def log_write_print(self, string):
        with open(self.logfile_path, 'a') as f:
            f.write(string)
            print(string)

    def header(self, symbol="*", width=20):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = symbol * width
        self.log_write(f"{line}\n")
        self.log_write(f"LOG - {now}\n")
        self.log_write(f"{line}\n\n")


class FastaiRun:
    def __init__(self,
                 save_dir,
                 train_df,
                 test_df,
                 dblock,
                 model,
                 pretrained=True,
                 batch_size=64,
                 loss_function='WeightedCrossEntropyLossFlat',
                 loss_function_weights=None,
                 learning_rate=None,
                 epochs=20,
                 freeze_epochs=1,
                 CallBack_monitor='f1_score',
                 CallBack_comp=None,
                 pass_if_nonempty_dir=False,
                 auto_overwrite=False,
                ):
        self.save_dir = save_dir
        self.train_df = train_df
        self.test_df = test_df
        self.dblock = dblock
        self.model = model
        self.pretrained = pretrained,
        self.batch_size = batch_size
        self.loss_function = loss_function
        self.loss_function_weights = loss_function_weights
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.freeze_epochs = freeze_epochs
        self.CallBack_monitor = CallBack_monitor
        self.CallBack_comp = CallBack_comp
        self.pass_if_nonempty_dir = pass_if_nonempty_dir
        self.auto_overwrite = auto_overwrite

        self._setup()
        

    def _setup(self):
        if self._check_save_directory():
            self.logger = MyLogger(self.save_dir + "log.txt")
            self.log = self.logger.log_write_print
            self.logger.header()

            self._make_dataloaders()
            self._plot_catagory_distribution()

            self._set_loss_function()
            self._make_learner()
    

    def _log_parameters(self, heading=None):
        if heading is not None:
            self.log(heading + '\n')
        self.log(f'''
            save_dir: {self.save_dir}
            model: {self.model}
            pretrained: {self.pretrained}
            batch_size: {self.batch_size}
            loss_function: {self.loss_function}
            loss_function_weights = {self.loss_function_weights}
            learning_rate: {self.learning_rate}
            epochs: {self.epochs}
            freeze_epochs: {self.freeze_epochs}
            CallBack_monitor: {self.CallBack_monitor}
            CallBack_comp: {self.CallBack_comp}
            pass_if_nonempty_dir: {self.pass_if_nonempty_dir}
            auto_overwrite: {self.auto_overwrite}   
        ''')
    

    def _check_save_directory(self):
        p = Path(self.save_dir)
        
        if not p.exists():
            print(f'Creating directory {self.save_dir} ...')
            p.mkdir(parents=True)
            return True
        elif not p.is_dir():
            raise NotADirectoryError(f"Path exists but is not a directory: {self.save_dir}")
        elif not any(p.iterdir()):
            return True
        elif self.pass_if_nonempty_dir:
            print(f"Save directory '{self.save_dir}' already exists and is not empty.")
            return False
        elif self.auto_overwrite or _ask_yes_no(prompt=f'{self.save_dir} contains files which may get overwritten. Continue? [y/n]'):
            return True
        else:
            print(f'Unknown behaviour dir {self.save_dir}')
            return False


    def _make_dataloaders(self):
        self.dls = self.dblock.dataloaders(self.train_df, bs=self.batch_size)
        self.dls.show_batch(max_n=9, figsize=(6, 6))
        plt.savefig(self.save_dir + 'sample_batch.png', dpi=300)
        plt.close()


    def _plot_catagory_distribution(self):
        vocab = self.dls.vocab
        tensor_labels = np.array([self.dls.train_ds[i][1] for i in range(len(self.dls.train_ds))])
        unique_tensor_labels, label_counts = np.unique(tensor_labels, return_counts=True)

        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8, 6))
        ax.bar(unique_tensor_labels + 1, label_counts, width=0.8, align="center", color="skyblue", edgecolor="black")
        # ax.hist(tensor_labels, bins=np.arange(len(unique_tensor_labels) + 1) - 0.5, rwidth=0.8, color='skyblue', edgecolor='black', log=True)

        for label, count in zip(unique_tensor_labels, label_counts):
            ax.text(label + 1, count, f'{count:,}', ha='center', va='bottom', fontsize=11)
        
        ax.set_yscale('log')
        ax.set_xlabel('')
        ax.set_ylabel('Counts', size=22)
        ax.set_xticks(ticks=unique_tensor_labels + 1, labels=vocab)
        ax.tick_params(axis="both", labelsize=20)

        plt.savefig(self.save_dir + 'catagory_distribution.png', dpi=300)
        plt.close()


    def _set_loss_function_weights(self):
        if self.loss_function_weights is None:
            tensor_labels = np.array([self.dls.train_ds[i][1] for i in range(len(self.dls.train_ds))])
            unique_tensor_labels, label_counts = np.unique(tensor_labels, return_counts=True)

            total = label_counts.sum()
            weights = [total / count for count in label_counts]
            self.loss_function_weights = torch.tensor(weights, dtype=torch.float)


    def _set_loss_function(self):
        if self.loss_function == 'WeightedCrossEntropyLossFlat':
            self._set_loss_function_weights()
            self.loss_function = CrossEntropyLossFlat(weight=self.loss_function_weights)
        elif self.loss_function == 'CrossEntropyLossFlat':
            self.loss_function = CrossEntropyLossFlat()
        elif self.loss_function is None:
            raise ValueError('You must set a loss function!')


    def _find_learning_rate_min(self):
        if self.learning_rate is None:
            learning_rate = self.learn.lr_find(show_plot=True)
            plt.savefig(self.save_dir + 'learning_rate_valley.png', dpi=300)
            plt.close()
            self.learning_rate = learning_rate.valley


    def _make_learner(self):
        self.learn = vision_learner(self.dls, self.model, pretrained=self.pretrained, loss_func=self.loss_function,
                                    metrics=[accuracy, Precision(average='macro'), Recall(average='macro'), F1Score(average='macro')])


    def start_learning(self):
        if os.path.exists(self.save_dir + 'best_model.pth'):
            self.learn.load(self.save_dir + 'best_model', with_opt=False)
        else:
            self._find_learning_rate_min()
            self.learn.fine_tune(self.epochs, base_lr=self.learning_rate, freeze_epochs=self.freeze_epochs,
                                   cbs=[SaveModelCallback(monitor=self.CallBack_monitor, comp=self.CallBack_comp, fname=self.save_dir + 'best_model', with_opt=False),
                                        EarlyStoppingCallback(monitor=self.CallBack_monitor, comp=self.CallBack_comp, min_delta=0.005, patience=3),
                                        CSVLogger(fname=self.save_dir + 'history.csv')
                                    ]
                                )
            self.learn.recorder.plot_loss()
            plt.savefig(self.save_dir + 'learning_loss_plot.png', dpi=300)
            plt.close()

            self.learn.recorder.plot_metrics()
            plt.savefig(self.save_dir + 'learning_metrics_plot.png', dpi=300)
            plt.close()

        self._log_parameters(heading='Final parameters:')


    def _log_classification_report(self, preds, targets, class_names, log_message):
        predicted_classes = torch.argmax(preds, dim=1)
        scikit_classification_report = classification_report(targets, predicted_classes, target_names=class_names)
        self.logger.log_write(log_message + ':\n' + str(scikit_classification_report) + '\n\n')


    def _save_confusion_matrix(self, interp, cm_filename, max_label_chars=6, dpi=300):
        confusion_matrix = interp.confusion_matrix()
        confusion_matrix_percent = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis] * 100

        n_classes = len(interp.vocab)
        label_fs = n_classes * (24 / 11)
        tick_fs = 12
        
        if n_classes > 2:
            text_fs = 15
        else:
            text_fs = 12

        fig, ax = plt.subplots(figsize=(1 * n_classes, 1 * n_classes))
        cmap = plt.cm.Blues
        im = ax.imshow(confusion_matrix_percent, cmap=cmap, interpolation='nearest')

        # Add text annotations
        for i in range(len(confusion_matrix_percent)):
            for j in range(len(confusion_matrix_percent[i])):
                val = confusion_matrix_percent[i, j]
                text = f"{val:.1f}%\n({int(confusion_matrix[i, j])})"
                color = "white" if val > 30 else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, size=text_fs)

        # ax.set_title("Linear Bin Histograms minus Mean Background")
        ax.set_xlabel("Predicted Label", size=label_fs, labelpad=25)
        ax.set_ylabel("True Label", size=label_fs, labelpad=25)
        ax.set_xticks(range(len(interp.vocab)))
        ax.set_yticks(range(len(interp.vocab)))
        ax.set_xticklabels(interp.vocab, size=tick_fs, rotation=90)
        ax.set_yticklabels(interp.vocab, size=tick_fs)
        # plt.colorbar(im, fraction=0.04)
        plt.tight_layout()
        plt.savefig(self.save_dir + cm_filename + '.png', dpi=dpi)
        plt.close()
        # plt.show()

    
    def save_classification_results(self):
        # logging validation fold classification report
        preds, targets = self.learn.get_preds()
        class_names = self.dls.vocab
        self._log_classification_report(preds, targets, class_names, 'Cross-Validation Fold Classification Report')

        # logging test classification report
        self.test_dls = self.learn.dls.test_dl(self.test_df, with_labels=True)
        preds, targets = self.learn.get_preds(dl=self.test_dls)
        class_names = self.test_dls.vocab
        self._log_classification_report(preds, targets, class_names, 'Test-Set Classification Report')

        self.interp = ClassificationInterpretation.from_learner(self.learn)
        self.interp.plot_top_losses(k=6, figsize=(6, 6))  # Show 5 samples with largest loss
        plt.savefig(self.save_dir + 'top_losses_cv_fold.png', dpi=300)
        plt.close()
        self.interp.plot_top_losses(k=6, figsize=(6, 6), largest=False)  # Show 5 samples with lowest loss
        plt.savefig(self.save_dir + 'bottom_losses_cv_fold.png', dpi=300)
        plt.close()

        self.test_interp = ClassificationInterpretation.from_learner(self.learn, dl=self.test_dls)
        self.test_interp.plot_top_losses(k=6, figsize=(6, 6))  # Show 5 samples with largest loss
        plt.savefig(self.save_dir + 'top_losses_test_set.png', dpi=300)
        plt.close()
        self.test_interp.plot_top_losses(k=6, figsize=(6, 6), largest=False)  # Show 5 samples with lowest loss
        plt.savefig(self.save_dir + 'bottom_losses_test_set.png', dpi=300)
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
