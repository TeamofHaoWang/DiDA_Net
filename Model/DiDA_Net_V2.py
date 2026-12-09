import math
from collections import OrderedDict

import torch
import torch as tr
import torch.nn as nn
import torch.nn.functional as F

from layers.Diff_Graph_Net_base_1 import TCN_base
from Model.patch_classifier import PatchClassifier


class DiDA_Net_V2(nn.Module):

    def __init__(self, args, save_path):
        super().__init__()
        self.patch_len = args.patch_size
        self.patch_stride = args.patch_size
        self.d_ff = args.d_ff
        self.d_model = args.d_model
        self.n_sensors = args.input_feature
        self.idx_n_sensors = self.n_sensors + 1

        self.x_nonlin_map = nn.Sequential(
            nn.Linear(self.patch_len, self.d_ff),
            nn.Linear(self.d_ff, self.d_model),
            nn.BatchNorm1d(self.d_model),
        )

        self.TCN_Gate = TCN_base(
            self.idx_n_sensors,
            self.d_model,
            2 * self.d_model,
            2 * self.d_model,
            2 * self.d_model,
            blocks=getattr(args, 'dmm_blocks', 3),
        )
        self.patch_classify = PatchClassifier(
            input_features=2 * self.d_model,
            num_nodes=self.idx_n_sensors,
            num_classes=3,
        )

        self.rw_fc = nn.Sequential(OrderedDict([
            ('fc1', nn.Linear(
                self.idx_n_sensors * self.idx_n_sensors,
                2 * self.d_model,
            )),
            ('relu1', nn.ReLU(inplace=True)),
            ('fc2', nn.Linear(2 * self.d_model, self.d_model)),
            ('relu2', nn.ReLU(inplace=True)),
            ('fc3', nn.Linear(self.d_model, 1)),
        ]))

        self.adp_graph = nn.Parameter(
            torch.randn(self.idx_n_sensors, self.idx_n_sensors),
            requires_grad=True,
        )
        self.xlstm = StageGuidedDynamicGraph(
            in_feature=2 * self.d_model,
            d_model=self.d_model,
            num_nodes=self.idx_n_sensors,
        )
        self.save_path = save_path

    def forward(self, X, cam=False, **kwargs):
        idxs = kwargs['idx']
        cycle_index = idxs.to(X.device, dtype=X.dtype)
        X = torch.cat((X, cycle_index), dim=-1)
        X = X.unfold(
            dimension=1,
            size=self.patch_len,
            step=self.patch_stride,
        )
        batch_size, patch_num, node_num, patch_len = X.shape

        patch_features = tr.reshape(
            X, [batch_size * patch_num * node_num, patch_len])
        patch_features = self.x_nonlin_map(patch_features)
        patch_features = tr.reshape(
            patch_features,
            [batch_size, patch_num, node_num, -1],
        )

        tcn_input = tr.transpose(patch_features, 1, 3)
        sensor_features = self.TCN_Gate(tcn_input, [self.adp_graph])
        # Drop left padding to align the TCN output with the patch labels.
        if sensor_features.size(1) != patch_num:
            if sensor_features.size(1) < patch_num:
                raise RuntimeError(
                    "TCN output is shorter than the input patch sequence: "
                    f"{sensor_features.size(1)} vs {patch_num}")
            sensor_features = sensor_features[:, -patch_num:, :, :]
        batch_size, _, node_num, _ = sensor_features.shape

        stage_logits = self.patch_classify(sensor_features)
        if cam:
            return sensor_features, stage_logits

        # Use probabilities for the graph gate and logits for cross-entropy.
        stage_probabilities = torch.softmax(stage_logits, dim=-1)
        initial_graph = torch.eye(
            self.idx_n_sensors,
            device=sensor_features.device,
            dtype=sensor_features.dtype,
        ).unsqueeze(0).repeat(batch_size, 1, 1)
        dynamic_graph = self.xlstm(
            sensor_features,
            stage_probabilities=stage_probabilities,
            cell_past=initial_graph,
        )
        rul = self.rw_fc(
            dynamic_graph.reshape(batch_size, node_num * node_num))
        rul = torch.clamp(rul, max=1.0)
        return stage_logits, rul


class StageGuidedDynamicGraph(nn.Module):

    def __init__(self, in_feature, d_model, num_nodes):
        super().__init__()
        self.num_nodes = num_nodes

        self.weight_pool_k = nn.Parameter(
            torch.empty(num_nodes, in_feature, d_model))
        self.weight_pool_v = nn.Parameter(
            torch.empty(num_nodes, in_feature, d_model))
        self.bias_pool_k = nn.Parameter(torch.empty(num_nodes, d_model))
        self.bias_pool_v = nn.Parameter(torch.empty(num_nodes, d_model))

        nn.init.xavier_normal_(self.weight_pool_k)
        nn.init.xavier_normal_(self.weight_pool_v)
        nn.init.xavier_normal_(self.bias_pool_k)
        nn.init.xavier_normal_(self.bias_pool_v)

        self.input_gate = nn.Linear(in_feature, 1)
        self.activation = nn.Softplus()
        self.key_norm = nn.LayerNorm(d_model, elementwise_affine=True)
        self.value_norm = nn.LayerNorm(d_model, elementwise_affine=True)
        self.key_dropout = nn.Dropout(0.1)
        self.value_dropout = nn.Dropout(0.1)
        self.graph_norm = nn.LayerNorm(num_nodes, elementwise_affine=True)

    @staticmethod
    def _stage_change_scores(stage_probabilities):
        if stage_probabilities.size(1) < 2:
            return torch.zeros(
                stage_probabilities.size(0),
                stage_probabilities.size(1),
                stage_probabilities.size(2),
                device=stage_probabilities.device,
                dtype=stage_probabilities.dtype,
            )
        changes = stage_probabilities[:, 1:] - stage_probabilities[:, :-1]
        change_norm = torch.norm(changes, p=2, dim=-1)
        score_min = change_norm.amin()
        score_max = change_norm.amax()
        score_range = score_max - score_min
        epsilon = torch.finfo(change_norm.dtype).eps
        normalized = (change_norm - score_min) / score_range.clamp_min(epsilon)
        mapped = normalized * 2 - 1
        mapped = torch.where(
            score_range > epsilon,
            mapped,
            torch.zeros_like(mapped),
        )
        first_patch = torch.zeros(
            stage_probabilities.size(0),
            1,
            stage_probabilities.size(2),
            device=stage_probabilities.device,
            dtype=stage_probabilities.dtype,
        )
        return torch.cat((first_patch, mapped), dim=1)

    def forward(self, x, stage_probabilities, cell_past=None):
        batch_size, patch_num, node_num, _ = x.shape
        if cell_past is None:
            cell = torch.zeros(
                batch_size,
                node_num,
                node_num,
                device=x.device,
                dtype=x.dtype,
            )
        else:
            cell = cell_past

        stage_change_scores = self._stage_change_scores(
            stage_probabilities)
        for patch_index in range(patch_num):
            cell = self.step(
                x[:, patch_index],
                stage_change_scores[:, patch_index],
                cell,
            )
        return cell

    def step(self, patch_features, stage_change, cell_past):
        gate_input = self.input_gate(patch_features)
        physical_sensor_gate = (
            gate_input[:, :-1] + stage_change.unsqueeze(-1) * 0.1)
        gate_input = torch.cat(
            (physical_sensor_gate, gate_input[:, -1:]),
            dim=1,
        )
        input_gate = torch.sigmoid(gate_input)
        forget_gate = 1 - input_gate

        key = torch.einsum(
            'bnd,ndo->bno',
            patch_features,
            self.weight_pool_k,
        ) + self.bias_pool_k
        key = self.activation(self.key_dropout(self.key_norm(key)))
        key = key / math.sqrt(key.shape[-1])

        value = torch.einsum(
            'bnd,ndo->bno',
            patch_features,
            self.weight_pool_v,
        ) + self.bias_pool_v
        value = self.activation(
            self.value_dropout(self.value_norm(value)))

        current_graph = F.relu(
            self.graph_norm(torch.matmul(key, value.transpose(-1, -2))))
        return (
            torch.multiply(forget_gate, cell_past)
            + torch.multiply(input_gate, current_graph)
        )
