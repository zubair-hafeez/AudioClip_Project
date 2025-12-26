import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

# Import datasets
from Dataset.AudioMNIST_CLIPDataset import AudioMNIST_CLIPDataset
from src.custom_transforms import TrimSilence, FixLength
import torchvision.transforms as T

# Import models
from Models.VQVAE import VQVAE
from src.Classifier import AudioClassifier, ClipSpectrogramDataset


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config



def train_audio_classifier(config):
    """Train the AudioClassifier on AudioMNIST dataset"""
    print("\n=== Training AudioClassifier ===")
    
    try:
        # Set up dataset
        transforms = [TrimSilence(5), FixLength(16000)]

        dataset = ClipSpectrogramDataset(pt_path="Dataset/clip_dataset.pt")


        train_size = int(config['dataset']['train_split'] * len(dataset))
        val_size = int(config['dataset']['val_split'] * len(dataset))
        test_size = len(dataset) - train_size - val_size
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        dl_train = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
        dl_val = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
        dl_test = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)

        # Create classifier model - AudioMNIST has 10 classes (digits 0-9)
        num_classes = 10
        classifier = AudioClassifier(
            num_classes=num_classes,
            learning_rate=config['model']['learning_rate']
        )
        
        # Set up model checkpointing for AudioClassifier
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"checkpoints/audio_classifier",
            filename="audio_classifier-{epoch:02d}-{val_loss:.4f}",
            save_top_k=3,
            monitor="val_loss",
            mode="min"
        )

        # Set up learning rate monitoring
        lr_monitor = LearningRateMonitor(logging_interval='step')

        # Set up logger
        logger = TensorBoardLogger("logs", name="audio_classifier")

        # Set up trainer
        trainer = pl.Trainer(
            max_epochs=config['training']['epochs'],
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=min(config['training']['num_gpus'], torch.cuda.device_count()) if torch.cuda.is_available() else None,
            logger=logger,
            callbacks=[checkpoint_callback, lr_monitor], 
        )
        
        # Train model
        trainer.fit(classifier, dl_train, dl_val)
        
        # Test model
        test_result = trainer.test(classifier, dl_test)
        print(f"Test results: {test_result}")
        
        # Save best model instead of last model
        best_model_path = checkpoint_callback.best_model_path
        if best_model_path:
            # Load the best model state dict with weights_only=False to address PyTorch 2.6 change
            checkpoint = torch.load(best_model_path, weights_only=False)
            best_model_state = checkpoint['state_dict']
            
            # Save as the final model
            model_path = f"models/audio_classifier.pt"
            torch.save(best_model_state, model_path)
            print(f"Best model saved as {model_path} (from checkpoint: {best_model_path})")
        else:
            # Fallback to saving current model if no best model path
            model_path = f"models/audio_classifier.pt"
            torch.save(classifier.state_dict(), model_path)
            print(f"No best model found, current model saved as {model_path}")
        return classifier, dl_test
            
    except Exception as e:
        print(f"Error training AudioClassifier: {e}")
        return None, None


def create_default_configs():
    """Create default configuration files"""
    # Default configuration for classifiers
    default_config = {
        'torchsig_classifier': {
            'model': {
                'learning_rate': 0.001,
            },
            'dataset': {
                'mod_classes': ["4ask","8pam","16psk","32qam_cross","2fsk","ofdm-256"],
                'iq_samples': 1024,
                'samples_per_class': 2000
            },
            'training': {
                'batch_size': 64,
                'epochs': 20,
                'num_gpus': 1
            }
        },
        'audio_classifier': {
            'model': {
                'learning_rate': 0.001,
            },
            'dataset': {
                'audio_mnist_path': '../Data/',
                'reshape_dimensions': [2, 128, 125],
                'train_split': 0.7,
                'val_split': 0.15
            },
            'training': {
                'batch_size': 64,
                'epochs': 30,
                'num_gpus': 1
            }
        }
    }
    
    # Save default configuration
    os.makedirs('configs', exist_ok=True)
    with open('configs/classifiers.yaml', 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False)
    
    print("Default classifier configuration file created in 'configs/classifiers.yaml'")
    return default_config


def main():
    parser = argparse.ArgumentParser(description="Train classifiers using configuration files")
    parser.add_argument('--config', type=str, default='configs/classifiers.yaml', help='Path to configuration file')
    parser.add_argument('--classifier', type=str, choices=['torchsig', 'audio', 'both'], default='audio',
                        help='Type of classifier to train')
    args = parser.parse_args()
    
    # Create necessary directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    # Load configuration or create default if not exists
    if not os.path.exists(args.config):
        print(f"Configuration file {args.config} not found. Creating default configurations.")
        config = create_default_configs()
    else:
        config = load_config(args.config)
    
    # Train the specified classifiers
    if args.classifier in ['torchsig', 'both']:
        train_torchsig_classifier(config['torchsig_classifier'])
    
    if args.classifier in ['audio', 'both']:
        train_audio_classifier(config['audio_classifier'])
    
    print("Training completed!")


if __name__ == '__main__':
    main()
