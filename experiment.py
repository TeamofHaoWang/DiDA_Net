import os
from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import mean_squared_error
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from CMAPSS_Related.CMAPSS_Dataset import CMAPSSData_index, CMAPSSData_index_point
from CMAPSS_Related.load_data_CMAPSS import get_cmapss_data_index
from Experiment.Early_Stopping import EarlyStopping
from Experiment.learining_rate_adjust import adjust_learning_rate_class
from Model.DiDA_Net_V2 import DiDA_Net_V2
from N_CMAPSS_Related.N_CMAPSS_load_data import (
    N_CMAPSSData_index, N_CMAPSSData_index_point, get_n_cmapss_data_,
)


def seed_random(args):
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def calculate_per_class_metrics(predictions, labels, num_classes=3):
    pred_flat = predictions.detach().cpu().numpy().reshape(-1)
    label_flat = labels.detach().cpu().numpy().reshape(-1)
    metrics = {}
    for class_id in range(num_classes):
        true_positive = np.sum((pred_flat == class_id) & (label_flat == class_id))
        false_positive = np.sum((pred_flat == class_id) & (label_flat != class_id))
        false_negative = np.sum((pred_flat != class_id) & (label_flat == class_id))
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0 else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0 else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )
        metrics[f"Class_{class_id}"] = {
            "TP": float(true_positive),
            "FP": float(false_positive),
            "FN": float(false_negative),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1": float(f1),
        }
    return metrics

def get_xjtu_config(data_id, base_path='./XJTU/XJTU-SY_Bearing_Datasets'):
    folder_map = {
        "35": "35Hz12kN",
        "37": "37.5Hz11kN",
        "40": "40Hz10kN"
    }

    assert data_id in folder_map, f"Unsupported data_id: {data_id}"

    folder = folder_map[data_id]
    root_dir = os.path.join(base_path, folder)

    if folder=='35Hz12kN':
        train_bearing_data_set = ['Bearing1_2','Bearing1_3','Bearing1_4','Bearing1_5']
        test_bearing_data_set = ['Bearing1_1']

    elif folder=='37.5Hz11kN':
        train_bearing_data_set = ['Bearing2_1','Bearing2_2','Bearing2_3','Bearing2_4']
        test_bearing_data_set = ['Bearing2_5']

    elif folder=='40Hz10kN':
        train_bearing_data_set = ['Bearing3_1','Bearing3_2','Bearing3_4','Bearing3_5']
        test_bearing_data_set = ['Bearing3_3']

    return {
        "root_dir": root_dir,
        "train_bearing_data_set": train_bearing_data_set,
        "test_bearing_data_set": test_bearing_data_set
    }


class DiDAExperiment:
    def __init__(self, args):
        self.args = args
        self.classification_enabled = args.Classify
        seed_random(args)
        self.device = torch.device('cuda' if args.use_gpu else 'cpu')
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        self.save_path = str(output_dir)

        train, validation, test = self._get_datasets()
        self.train_loader = DataLoader(train, args.batch_size, shuffle=True, drop_last=True)
        self.vali_loader = DataLoader(validation, args.batch_size, drop_last=True)
        self.test_loader = DataLoader(test, args.batch_size)
        self.model = DiDA_Net_V2(args, self.save_path).double().to(self.device)
        self.loss_criterion = nn.L1Loss()
        self.classify_train_criterion = nn.CrossEntropyLoss()

    def _get_datasets(self):
        args = self.args
        stage_settings = {
            'return_change_points': True,
            'stage_metric': args.stage_metric,
            'stage_window': args.stage_window,
            'kl_stride': args.kl_stride,
        }
        if args.dataset_name == 'CMAPSS':
            (x_train, y_train, i_train, x_val, y_val, i_val, x_test, y_test,
             i_test, _, changes_train, changes_val) = get_cmapss_data_index(
                args.data_path, args.Data_id_CMAPSS, sequence_length=args.input_length,
                MAXLIFE=args.MAXLIFE_CMAPSS, normalization=args.normalization_CMAPSS,
                validation=args.validation, **stage_settings,
            )
            self.max_life = args.MAXLIFE_CMAPSS
            train = CMAPSSData_index_point(x_train, i_train, y_train, changes_train)
            validation = CMAPSSData_index_point(x_val, i_val, y_val, changes_val)
            test = CMAPSSData_index(x_test, i_test, y_test)
        elif args.dataset_name == 'N_CMAPSS':
            (x_train, i_train, y_train, x_val, i_val, y_val, x_test, i_test,
             y_test, self.max_life, changes_train, changes_val) = get_n_cmapss_data_(
                args, args.data_path, args.Data_id_N_CMAPSS,
                validation=args.validation, **stage_settings,
            )
            train = N_CMAPSSData_index_point(x_train, i_train, y_train, changes_train)
            validation = N_CMAPSSData_index_point(x_val, i_val, y_val, changes_val)
            test = N_CMAPSSData_index(x_test, i_test, y_test)
        else:
            train, validation, test, split = self._get_xjtu_datasets()
            self.max_life = test.max_life
            args.test_bearing = split['test_bearing']
            args.train_bearings = split['train_bearings']
            args.input_feature = args.xjtu_n_fea
            return train, validation, test

        args.input_feature = x_test.shape[-1]
        return train, validation, test

    def fit(self):
        if not len(self.train_loader) or not len(self.vali_loader):
            raise ValueError('Training and validation each require at least one full batch')
        args = self.args
        classifier = list(self.model.patch_classify.parameters())
        classifier_ids = {id(parameter) for parameter in classifier}
        backbone = [p for p in self.model.parameters() if id(p) not in classifier_ids]
        self.model_optim = torch.optim.Adam([
            {'params': backbone, 'lr': args.learning_rate},
            {'params': classifier, 'lr': args.D1_lr},
        ])
        early_stopping = EarlyStopping(patience=args.early_stop_patience, verbose=True)
        adjust_lr = adjust_learning_rate_class(args, True)
        epoch_times = {}
        for epoch in range(args.train_epochs):
            train_loss, epoch_times[f'epoch_{epoch}'] = self.training(epoch)
            validation_loss, classification = self.validation(self.vali_loader, self.loss_criterion)
            if not np.isfinite(validation_loss):
                raise RuntimeError(f'Invalid validation MAE: {validation_loss}')
            self.save_classify_results(epoch + 1, classification)
            print(f'Epoch {epoch + 1} | Train loss {train_loss:.7f} | Validation MAE {validation_loss:.7f}')
            early_stopping(validation_loss, self.model, self.save_path)
            if early_stopping.early_stop:
                break
            adjust_lr(self.model_optim, validation_loss)
        self._save_configuration(epoch_times)
        return early_stopping.val_loss_min

    def evaluate(self):
        state_dict = torch.load(self.args.checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self._save_configuration({})
        rmse, _, score, _ = self.test(self.test_loader)
        return float(rmse), float(score)

    def _save_configuration(self, epoch_times):
        with (Path(self.save_path) / 'hparam.yaml').open('w', encoding='utf-8') as stream:
            yaml.safe_dump({**vars(self.args), **epoch_times}, stream, sort_keys=False)

    def _get_xjtu_datasets(self):
        from XJTU_Related.bearing_windows import build_datasets, load_bearing

        args = self.args
        split = get_xjtu_config(args.Data_id_XJTU,
                                os.path.join(args.data_path, 'XJTU-SY_Bearing_Datasets'))
        root = Path(split['root_dir'])
        train_bearings = split['train_bearing_data_set']
        test_bearing, = split['test_bearing_data_set']
        records = {}
        for bearing in [*train_bearings, test_bearing]:
            files = sorted((root / bearing).glob('*.csv'))
            if not files:
                raise FileNotFoundError(f'No bearing CSV files in {root / bearing}')
            signature = [(file.name, file.stat().st_size, file.stat().st_mtime_ns)
                         for file in files]
            records[bearing] = load_bearing(root, args.xjtu_cache_root, bearing,
                                            args.xjtu_n_fea, args.sampling, signature)
        fold = {'train_bearings': train_bearings, 'test_bearing': test_bearing}
        config = {'cycle_scale': args.cycle_scale, 'training': vars(args)}
        return build_datasets(records, fold, config, self.classification_enabled)

    def save_classify_results(self, epoch, classify_dict):
        record = {
            'epoch': int(epoch),
            'stage_metric': getattr(self.args, 'stage_metric', 'KL'),
            'stage_window': getattr(self.args, 'stage_window', 60),
            'metrics': classify_dict,
        }
        with open(os.path.join(self.save_path, 'classify_results.yaml'), 'a+') as f:
            yaml.safe_dump(record, f, explicit_start=True, sort_keys=False)

    def create_stage_labels(self, idx_x, change_points):
        """Label patches before, across, or after each sensor change point."""
        index_values = idx_x.to(self.device, dtype=torch.float64)[..., 0]
        if self.args.dataset_name == 'CMAPSS':
            index_values = torch.round(index_values / 1e-05)
        elif self.args.dataset_name == 'N_CMAPSS':
            index_values = torch.round(index_values / 1e-03)

        index_patches = index_values.unfold(
            dimension=1,
            size=self.args.patch_size,
            step=self.args.patch_size,
        )
        patch_start = index_patches[..., 0].unsqueeze(-1)
        patch_end = index_patches[..., -1].unsqueeze(-1)
        change_points = change_points.to(
            self.device, dtype=torch.float64).unsqueeze(1)

        before = patch_end < change_points
        after = patch_start > change_points
        labels = torch.ones(
            before.shape, dtype=torch.long, device=self.device)
        labels[before] = 0
        labels[after] = 2
        return labels

    def training(self, epoch=0):
        start_time = time()
        train_loss = []
        class_weight = getattr(self.args, 'class_loss_weight', 0.1)
        decay_epochs = getattr(self.args, 'class_loss_decay_epochs', None)
        if decay_epochs is not None:
            class_weight *= max(1.0 - epoch / decay_epochs, 0.0)

        self.model.train()
        for batch in tqdm(self.train_loader):
            self.model_optim.zero_grad()
            if self.classification_enabled:
                batch_x, idx_x, batch_y, change_points = batch
            else:
                batch_x, idx_x, batch_y = batch

            batch_x = batch_x.double().to(self.device)
            batch_y = batch_y.double().to(self.device)

            target_y = (
                batch_y if self.args.dataset_name == 'XJTU'
                else batch_y / self.max_life
            )
            outputs_classify, outputs = self.model(
                batch_x, mode='train', idx=idx_x)
            rul_loss = self.loss_criterion(outputs, target_y)
            if self.classification_enabled and class_weight > 0:
                labels = self.create_stage_labels(idx_x, change_points)
                if outputs_classify.shape[:3] != labels.shape:
                    raise RuntimeError(
                        "Classifier output and stage labels are misaligned: "
                        f"{outputs_classify.shape[:3]} vs {labels.shape}")
                classify_loss = self.classify_train_criterion(
                    outputs_classify.permute(0, 3, 1, 2), labels)
                loss = rul_loss + class_weight * classify_loss
            else:
                loss = rul_loss

            train_loss.append(loss.item())
            loss.backward()
            self.model_optim.step()

        epoch_time = time() - start_time
        return np.average(train_loss), epoch_time

    def validation(self, vali_loader, criterion):
        self.model.eval()
        total_loss = []
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in vali_loader:
                if self.classification_enabled:
                    batch_x, idx_x, batch_y, change_points = batch
                else:
                    batch_x, idx_x, batch_y = batch

                batch_x = batch_x.double().to(self.device)
                batch_y = batch_y.double().to(self.device)

                target_y = (
                    batch_y if self.args.dataset_name == 'XJTU'
                    else batch_y / self.max_life
                )
                outputs_classify, outputs = self.model(
                    batch_x, mode='val', idx=idx_x)
                loss = criterion(outputs, target_y)
                if self.classification_enabled:
                    labels = self.create_stage_labels(idx_x, change_points)
                    if outputs_classify.shape[:3] != labels.shape:
                        raise RuntimeError(
                            "Classifier output and stage labels are misaligned: "
                            f"{outputs_classify.shape[:3]} vs {labels.shape}")
                    all_preds.append(
                        torch.argmax(outputs_classify, dim=-1).cpu())
                    all_labels.append(labels.cpu())

                total_loss.append(loss.item())

        average_vali_loss = np.average(total_loss)
        self.model.train()
        if self.classification_enabled:
            classify_result = calculate_per_class_metrics(
                torch.cat(all_preds, dim=0),
                torch.cat(all_labels, dim=0),
                num_classes=3,
            )
            return average_vali_loss, classify_result
        return average_vali_loss

    def test(self, test_loader):
        self.model.eval()
        enc_pred = []
        gt = []
        start_time = time()
        for i, (batch_x, idx_x, batch_y) in enumerate(test_loader):
            batch_x = batch_x.double().double().to(self.device)
            batch_y = batch_y.double().double().to(self.device)

            if self.args.is_minmax:
                _, outputs = self.model(batch_x, mode='test', idx=idx_x)
                outputs = outputs * self.max_life

            else:
                _, outputs = self.model(batch_x, mode='test', idx=idx_x)

            batch_y = batch_y.detach().cpu().numpy()
            enc = outputs.detach().cpu().numpy()

            if self.args.dataset_name == 'XJTU' and self.args.is_minmax:
                enc = enc / self.max_life
                batch_y = batch_y / self.max_life

            gt.append(batch_y)
            enc_pred.append(enc)
        end_time = time()
        test_average_time = end_time - start_time
        gt = np.concatenate(gt).reshape(-1, 1)
        enc_pred = np.concatenate(enc_pred).reshape(-1, 1)

        x = np.arange(0, gt.shape[0])

        plt.scatter(x, enc_pred, label='Enc Pred', color='blue')
        plt.scatter(x, gt, label='GT', color='red')

        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.title('Enc Pred and GT')
        plt.legend()

        fig_path = self.save_path + '/visual_result.png'
        plt.savefig(fig_path)

        plt.close()

        if self.args.save_test:
            result_path = self.save_path + '/result.npz'
            np.savez(result_path, test_preds=enc_pred, test_trues=gt, )

        average_enc_loss = np.sqrt(mean_squared_error(enc_pred, gt))
        average_enc_overall_loss = np.sqrt(mean_squared_error(enc_pred, gt))
        overall_score = self.score_compute(enc_pred, gt)

        return average_enc_loss, average_enc_overall_loss, overall_score,test_average_time

    def score_compute(self, pred, gt):
        B = pred.shape
        score = 0

        if self.args.dataset_name == 'XJTU':
            # Score* uses relative RUL error, so omit zero targets.
            nonzero_idx = np.where(gt != 0.0)[0]
            gt = gt[nonzero_idx]
            gt = gt.reshape(-1, 1)

            pred = pred[nonzero_idx]
            pred = pred.reshape(-1, 1)

            # Compute only the selected branch to avoid exponential overflow.
            early = pred - gt < 0
            score_list = np.empty_like(gt, dtype=np.float64)
            score_list[early] = np.exp(
                (gt[early] - pred[early]) * 100 * np.log(0.5) / (gt[early] * 20))
            score_list[~early] = np.exp(
                -(gt[~early] - pred[~early]) * 100 * np.log(0.5) / (gt[~early] * 5))
        else:
            score_list = np.where(pred - gt < 0, np.exp(-(pred - gt) / 13) - 1, np.exp((pred - gt) / 10) - 1)
        if self.args.dataset_name == 'CMAPSS':
            score = np.sum(score_list)
        else:
            score = np.mean(score_list)
        return score
