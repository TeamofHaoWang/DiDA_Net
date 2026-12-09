from torch import nn


class PatchClassifier(nn.Module):
    """Predict three degradation stages per patch and physical sensor."""

    def __init__(self, input_features, num_nodes, num_classes=3):
        super().__init__()
        self.num_sensors = num_nodes - 1
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Conv1d(input_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            # Map N+1 input nodes to N sensor outputs.
            nn.Conv1d(32, num_classes, kernel_size=2, stride=1),
        )

    def forward(self, x):
        batch_size, patch_num, node_num, feature_dim = x.shape
        x = x.reshape(batch_size * patch_num, node_num, feature_dim).transpose(1, 2)
        logits = self.classifier(x).transpose(1, 2)
        return logits.reshape(batch_size, patch_num, self.num_sensors, self.num_classes)
