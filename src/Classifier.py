import torch
from torch import nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
#from torchsig.datasets.modulations import ModulationsDataset
import torchsig.transforms as ST
from pytorch_lightning import Trainer
import pytorch_lightning as pl
from torchmetrics import Accuracy

class ClipSpectrogramDataset(Dataset):
    """
    Dataset for training a digit classifier on real spectrograms
    stored in clip_dataset.pt
    """
    def __init__(self, pt_path="clip_dataset.pt"):
        self.data = torch.load(pt_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # [1, 2, 128, 44] -> [2, 128, 44]
        spectrogram = item["spectrogram"].squeeze(0).float()

        # Extract digit label from prompt
        # Example: "... saying the digit 7."
        prompt = item["prompt"]
        label = int(prompt.split("digit")[-1].strip(". "))

        return spectrogram, label

class BaseClassifier(pl.LightningModule):
    def __init__(self, num_classes=10, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        # Initialize metrics
        self.train_accuracy = Accuracy(task='multiclass', num_classes=num_classes)
        self.val_accuracy = Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accuracy = Accuracy(task='multiclass', num_classes=num_classes)
    
    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.hparams.learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True)
        self.train_accuracy(logits.softmax(dim=-1), y)
        self.log('train_acc', self.train_accuracy, prog_bar=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True)
        self.val_accuracy(logits.softmax(dim=-1), y)
        self.log('val_acc', self.val_accuracy, prog_bar=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        # Log metrics
        self.log('test_loss', loss, prog_bar=True)
        self.test_accuracy(logits.softmax(dim=-1), y)
        self.log('test_acc', self.test_accuracy, prog_bar=True)


class AudioClassifier(BaseClassifier):
    def __init__(self, num_classes=10, learning_rate=1e-3):
        super().__init__(num_classes, learning_rate)
        
        # CNN Architecture
        self.features = nn.Sequential(
            # First Conv Block
            nn.Conv2d(2, 32, kernel_size=3, padding=1), # (2, 256, 44) -> (32, 256, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
            
            # Second Conv Block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
            
            # Third Conv Block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
            
            # Fourth Conv Block
            nn.Conv2d(128, 256, kernel_size=3, padding=1), 
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
        )
        
        # Classifier layers
        self.classifier = nn.Sequential(
            nn.Linear(256*8*2, 512), # (1, 256*8*10) -> (512)
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes) # (512) -> (10)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = x.float()
        # Pass through CNN
        x = self.features(x) # (2, 128, 44) -> (256, 8, 2)
        
        x = x.view(x.size(0), -1)   
        x = self.classifier(x)
        return x


class TorchsigClassifier(BaseClassifier):
    def __init__(self, train_dl, val_dl, num_classes=6, learning_rate=0.001, dropout_rate=0.5):
        super().__init__(num_classes, learning_rate)
        self.val_dl = val_dl
        self.train_dl = train_dl
        self.dropout_rate = dropout_rate

        # Model layers
        self.conv1 = nn.Conv1d(in_channels=2, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.bn2 = nn.BatchNorm1d(32)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout1d = nn.Dropout1d(0.3)  # Dropout for convolutional features
        self.dropout = nn.Dropout(dropout_rate)      # Dropout for fully connected layers
        self.fc1 = nn.Linear(64 * 128, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.float()
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        
        x = self.fc2(x)
        return x

    # Override training step for this specific classifier
    def training_step(self, batch, batch_idx):
        x, y = batch
        y = y.squeeze().long()
        logits = self(x.float())
        loss = F.cross_entropy(logits, y)
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        return loss