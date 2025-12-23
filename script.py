

import os
import random
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
import sounddevice as sd
from scipy.io.wavfile import write
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

SAMPLE_RATE = 16000          # Audio sample rate
DURATION = 5                 # Recording duration in seconds
N_MELS = 64                  # Number of mel bands
MAX_LENGTH = 128             # Maximum time steps
EPOCHS = 100                  # Training epochs
BATCH_SIZE = 16              # Batch size for training
LEARNING_RATE = 0.001        # Learning rate
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def augment_audio(audio, sr):
   
    try:
        # Time stretching (90% - 110% speed)
        if random.random() < 0.5:
            rate = random.uniform(0.9, 1.1)
            audio = librosa.effects.time_stretch(y=audio, rate=rate)

        # Pitch shifting (-2 to +2 semitones)
        if random.random() < 0.5:
            n_steps = random.randint(-2, 2)
            audio = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=n_steps)

        # Add Gaussian noise
        if random.random() < 0.5:
            noise = np.random.randn(len(audio)) * 0.004
            audio = audio + noise
            
    except Exception as e:
        print(f" Augmentation warning: {e}")
    
    return audio

# FEATURE EXTRACTION

def extract_mel_spectrogram(audio):
    
    # Ensure audio is correct length
    target_samples = SAMPLE_RATE * DURATION
    
    if len(audio) > target_samples:
        audio = audio[:target_samples]
    elif len(audio) < target_samples:
        pad_width = target_samples - len(audio)
        audio = np.pad(audio, (0, pad_width), mode='constant')
    
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=400,
        hop_length=160
    )
    
    # Convert to log scale
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Ensure consistent time dimension
    if log_mel.shape[1] < MAX_LENGTH:
        pad_width = MAX_LENGTH - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode='constant')
    else:
        log_mel = log_mel[:, :MAX_LENGTH]
    
    return log_mel

# DATASET CLASS
class AudioSentimentDataset(Dataset):
   
    def __init__(self, file_paths, labels, augment=False):
        self.file_paths = file_paths
        self.labels = labels
        self.augment = augment
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        try:
            # Load audio file
            audio, _ = librosa.load(
                self.file_paths[idx], 
                sr=SAMPLE_RATE, 
                duration=DURATION
            )
            
            # Apply augmentation if training
            if self.augment:
                audio = augment_audio(audio, SAMPLE_RATE)
            
            # Extract features
            features = extract_mel_spectrogram(audio)
            
            # Convert to PyTorch tensors
            features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            
            return features, label
            
        except Exception as e:
            print(f" Error loading {self.file_paths[idx]}: {e}")
            # Return zero tensor as fallback
            features = torch.zeros((1, N_MELS, MAX_LENGTH), dtype=torch.float32)
            label = torch.tensor(0, dtype=torch.long)
            return features, label


# DATA LOADING

def load_dataset():
    """
    Load audio files from dataset directory
    Expected structure:
        dataset/
            normal/
                *.wav
            distress/
                *.wav
    """
    file_paths = []
    labels = []
    
    # Check if dataset exists
    if not os.path.exists("dataset"):
        raise FileNotFoundError(
            "\n 'dataset' folder not found!\n"
            "Please create:\n"
            "  dataset/real/    (put real/normal speech .wav files)\n"
            "  dataset/fake/    (put fake/distress speech .wav files)"
        )
    
    # Load files from each class
    class_folders = {
        0: "real",      # Real/Normal speech
        1: "fake"       # Fake/Distress speech
    }
    
    for label, folder_name in class_folders.items():
        folder_path = os.path.join("dataset", folder_name)
        
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f" Folder not found: {folder_path}")
        
        # Get all .wav files
        wav_files = [f for f in os.listdir(folder_path) if f.endswith('.wav')]
        
        if len(wav_files) == 0:
            print(f" Warning: No .wav files in {folder_path}")
            continue
        
        # Add to dataset
        for wav_file in wav_files:
            file_paths.append(os.path.join(folder_path, wav_file))
            labels.append(label)
    
    if len(file_paths) == 0:
        raise ValueError(" No audio files found in dataset!")
    
    print(f"\n Dataset loaded:")
    print(f"   Real: {labels.count(0)} files")
    print(f"   Fake: {labels.count(1)} files")
    print(f"   Total: {len(file_paths)} files\n")
    
    # Split into train and test
    return train_test_split(
        file_paths, 
        labels, 
        test_size=0.2, 
        random_state=42, 
        stratify=labels
    )


# CNN MODEL

class SentimentCNN(nn.Module):
    """
    Convolutional Neural Network for audio sentiment classification
    Input: (batch, 1, n_mels, time_steps)
    Output: (batch, 2) - [normal, distress] logits
    """
    def __init__(self):
        super(SentimentCNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Conv Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            
            # Conv Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# TRAINING FUNCTION

def train_model():
    
    print("\n" + "="*60)
    print("TRAINING AUDIO SENTIMENT MODEL")
    print("="*60)
    
    # Create results directory
    os.makedirs("results", exist_ok=True)
    
    # Load data
    X_train, X_test, y_train, y_test = load_dataset()
    
    # Create datasets
    train_dataset = AudioSentimentDataset(X_train, y_train, augment=True)
    test_dataset = AudioSentimentDataset(X_test, y_test, augment=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    
    # Initialize model
    model = SentimentCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f" Device: {DEVICE}")
    print(f" Train samples: {len(X_train)}")
    print(f" Test samples: {len(X_test)}")
    print(f" Epochs: {EPOCHS}\n")
    
    best_accuracy = 0.0
    
    # Lists to store metrics for plotting
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    all_predictions = []
    all_labels = []
    
    # Training loop
    for epoch in range(EPOCHS):
        # Train phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        # Progress bar for training
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]', 
                         ncols=100, colour='green')
        
        for features, labels in train_pbar:
            features, labels = features.to(DEVICE), labels.to(DEVICE)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Update progress bar
            current_acc = 100 * train_correct / train_total
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{current_acc:.2f}%'
            })
        
        train_accuracy = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Store training metrics
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_accuracy)
        
        # Evaluation phase
        model.eval()
        test_correct = 0
        test_total = 0
        epoch_predictions = []
        epoch_labels = []
        
        # Progress bar for testing
        test_pbar = tqdm(test_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Test]', 
                        ncols=100, colour='blue', leave=False)
        
        with torch.no_grad():
            for features, labels in test_pbar:
                features, labels = features.to(DEVICE), labels.to(DEVICE)
                outputs = model(features)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
                
                # Store predictions for confusion matrix
                epoch_predictions.extend(predicted.cpu().numpy())
                epoch_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                current_acc = 100 * test_correct / test_total
                test_pbar.set_postfix({'acc': f'{current_acc:.2f}%'})
        
        test_accuracy = 100 * test_correct / test_total
        test_accuracies.append(test_accuracy)
        
        # Print epoch summary
        print(f'Epoch [{epoch+1:2d}/{EPOCHS}] | '
              f'Loss: {avg_train_loss:.4f} | '
              f'Train Acc: {train_accuracy:.2f}% | '
              f'Test Acc: {test_accuracy:.2f}%', end='')
        
        # Save best model and store predictions
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model.state_dict(), "results/sentiment_model.pth")
            all_predictions = epoch_predictions
            all_labels = epoch_labels
            print('  [SAVED]')
        else:
            print()
    
    print("\n" + "="*60)
    print(f" Training Complete!")
    print(f" Best Test Accuracy: {best_accuracy:.2f}%")
    print(f" Model saved: results/sentiment_model.pth")
    print("="*60 + "\n")
    
    # Generate all graphs
    print(" Generating graphs...")
    generate_graphs(train_losses, train_accuracies, test_accuracies, 
                   all_predictions, all_labels)
    print(" All graphs saved in 'results/' folder\n")


# GRAPH GENERATION

def generate_graphs(train_losses, train_accuracies, test_accuracies, 
                   predictions, labels):
    
    epochs = range(1, len(train_losses) + 1)
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # 1. Training Loss Graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-o', linewidth=2, markersize=6, label='Training Loss')
    plt.title('Training Loss Over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/1_training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" Saved: results/1_training_loss.png")
    
    # 2. Training vs Test Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracies, 'g-o', linewidth=2, markersize=6, label='Train Accuracy')
    plt.plot(epochs, test_accuracies, 'r-s', linewidth=2, markersize=6, label='Test Accuracy')
    plt.title('Training vs Test Accuracy', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/2_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: results/2_accuracy_comparison.png")
    
    # 3. Confusion Matrix
    cm = confusion_matrix(labels, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('results/3_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: results/3_confusion_matrix.png")
    
    # 4. Normalized Confusion Matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens',
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'],
                cbar_kws={'label': 'Percentage'})
    plt.title('Normalized Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('results/4_confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" Saved: results/4_confusion_matrix_normalized.png")
    
    # 5. Combined Metrics Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss
    axes[0, 0].plot(epochs, train_losses, 'b-o', linewidth=2, markersize=5)
    axes[0, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy Comparison
    axes[0, 1].plot(epochs, train_accuracies, 'g-o', linewidth=2, markersize=5, label='Train')
    axes[0, 1].plot(epochs, test_accuracies, 'r-s', linewidth=2, markersize=5, label='Test')
    axes[0, 1].set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    axes[1, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('True Label')
    axes[1, 0].set_xlabel('Predicted Label')
    
    # Performance Metrics Table
    axes[1, 1].axis('off')
    
    # Calculate metrics
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn) * 100
    precision_fake = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall_fake = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1_fake = 2 * (precision_fake * recall_fake) / (precision_fake + recall_fake) if (precision_fake + recall_fake) > 0 else 0
    
    precision_real = tn / (tn + fn) * 100 if (tn + fn) > 0 else 0
    recall_real = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0
    f1_real = 2 * (precision_real * recall_real) / (precision_real + recall_real) if (precision_real + recall_real) > 0 else 0
    
    metrics_text = f"""
    PERFORMANCE METRICS
    {'='*40}
    
    Overall Accuracy: {accuracy:.2f}%
    
    REAL Class:
      Precision: {precision_real:.2f}%
      Recall:    {recall_real:.2f}%
      F1-Score:  {f1_real:.2f}%
    
    FAKE Class:
      Precision: {precision_fake:.2f}%
      Recall:    {recall_fake:.2f}%
      F1-Score:  {f1_fake:.2f}%
    
    Confusion Matrix:
      True Positives:  {tp}
      True Negatives:  {tn}
      False Positives: {fp}
      False Negatives: {fn}
    """
    
    axes[1, 1].text(0.1, 0.5, metrics_text, fontsize=11, 
                    verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    axes[1, 1].set_title('Model Performance', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/5_complete_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: results/5_complete_dashboard.png")
    
    # 6. Save Classification Report
    report = classification_report(labels, predictions, 
                                   target_names=['Real', 'Fake'],
                                   digits=4)
    with open('results/6_classification_report.txt', 'w') as f:
        f.write("="*60 + "\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(report)
        f.write("\n" + "="*60 + "\n")
        f.write(f"Best Test Accuracy: {max(test_accuracies):.2f}%\n")
        f.write(f"Final Test Accuracy: {test_accuracies[-1]:.2f}%\n")
        f.write("="*60 + "\n")
    print(" Saved: results/6_classification_report.txt")
    
    # 7. Overfitting Analysis
    plt.figure(figsize=(10, 6))
    overfitting_gap = [train - test for train, test in zip(train_accuracies, test_accuracies)]
    plt.plot(epochs, overfitting_gap, 'purple', linewidth=2, marker='o', markersize=6)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.title('Overfitting Analysis (Train - Test Accuracy)', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy Gap (%)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/7_overfitting_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(" Saved: results/7_overfitting_analysis.png")

# LIVE RECORDING

def record_audio():
    """
    Record audio from microphone
    """
    print(f"\n Recording for {DURATION} seconds...")
    print("  Speak now!")
    
    try:
        # Record audio
        audio_data = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        
        # Save to file
        audio_data = audio_data.reshape(-1)
        write("live_recording.wav", SAMPLE_RATE, audio_data)
        
        print(" Recording saved as: live_recording.wav\n")
        return True
        
    except Exception as e:
        print(f" Recording failed: {e}\n")
        return False


# LIVE PREDICTION

def predict_sentiment():
    """
    Predict sentiment from recorded audio
    """
    # Check if model exists
    if not os.path.exists("results/sentiment_model.pth"):
        print("\n Model file not found!")
        print(" Please train the model first (Option 1)\n")
        return
    
    # Check if recording exists
    if not os.path.exists("live_recording.wav"):
        print("\n No recording found!")
        print("   Please record audio first\n")
        return
    
    print(" Loading model...")
    
    # Load model
    model = SentimentCNN().to(DEVICE)
    model.load_state_dict(torch.load("results/sentiment_model.pth", map_location=DEVICE))
    model.eval()
    
    print(" Processing audio...")
    
    # Load and process audio
    audio, _ = librosa.load("live_recording.wav", sr=SAMPLE_RATE, duration=DURATION)
    features = extract_mel_spectrogram(audio)
    
    # Prepare input tensor
    input_tensor = torch.tensor(features, dtype=torch.float32)
    input_tensor = input_tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)
    
    # Make prediction
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item() * 100
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    
    if predicted_class == 1:
        print(f" FAKE/DISTRESS DETECTED")
    else:
        print(f" REAL/NORMAL SPEECH")
    
    print(f" Confidence: {confidence:.2f}%")
    print(f" Probabilities:")
    print(f"   Real:   {probabilities[0][0].item()*100:.2f}%")
    print(f"   Fake:   {probabilities[0][1].item()*100:.2f}%")
    print("="*60 + "\n")


# MAIN MENU

def main():
    """
    Main program loop
    """
    while True:
        print("\n" + "="*60)
        print("AUDIO SENTIMENT DETECTION SYSTEM")
        print("="*60)
        print("\n1. Train Model")
        print("2. Record & Predict Live")
        print("3. Predict from Existing Recording")
        print("4. Exit")
        print("\n" + "="*60)
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == "1":
            try:
                train_model()
            except Exception as e:
                print(f"\n Training error: {e}\n")
        
        elif choice == "2":
            if record_audio():
                predict_sentiment()
        
        elif choice == "3":
            predict_sentiment()
        
        elif choice == "4":
            print("\n Goodbye!\n")
            break
        
        else:
            print("\n Invalid option. Please select 1-4.\n")

# ENTRY POINT

if __name__ == "__main__":
    main()

    
    