#!/usr/bin/env python3
"""
Natural Language Processing with PyTorch: RNNs, Transformers, and Modern NLP
Comprehensive NLP applications using PyTorch and modern transformer architectures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. TEXT PROCESSING AND EMBEDDINGS

class TextProcessor:
    """Text processing utilities for NLP"""

    def __init__(self, vocab_size=10000, max_length=100):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.word_to_idx = {}
        self.idx_to_word = {}

    def build_vocab(self, texts):
        """Build vocabulary from text corpus"""

        print("📚 Building vocabulary...")

        # Count word frequencies
        word_counts = {}
        for text in texts:
            words = text.lower().split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1

        # Sort by frequency and create vocabulary
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        self.word_to_idx = {word: idx + 2 for idx, (word, _) in enumerate(sorted_words[:self.vocab_size-2])}
        self.word_to_idx['<PAD>'] = 0
        self.word_to_idx['<UNK>'] = 1

        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}

        print(f"✅ Vocabulary built with {len(self.word_to_idx)} words")
        return self.word_to_idx, self.idx_to_word

    def text_to_sequence(self, text):
        """Convert text to sequence of indices"""

        words = text.lower().split()
        sequence = []

        for word in words[:self.max_length]:
            idx = self.word_to_idx.get(word, self.word_to_idx['<UNK>'])
            sequence.append(idx)

        # Pad sequence to max_length
        while len(sequence) < self.max_length:
            sequence.append(self.word_to_idx['<PAD>'])

        return sequence


class TextDataset(Dataset):
    """Custom dataset for text classification"""

    def __init__(self, texts, labels, processor):
        self.texts = texts
        self.labels = labels
        self.processor = processor

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # Convert text to sequence
        sequence = self.processor.text_to_sequence(text)
        sequence = torch.LongTensor(sequence)

        return sequence, torch.LongTensor([label])


# 2. RECURRENT NEURAL NETWORKS

class SimpleRNN(nn.Module):
    """Simple RNN for text classification"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, num_layers=1):
        super(SimpleRNN, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        """Forward pass"""

        # Embedding layer
        embedded = self.embedding(x)

        # RNN layer
        rnn_out, hidden = self.rnn(embedded)

        # Use final hidden state for classification
        hidden = self.dropout(hidden[-1])  # Last layer hidden state

        # Fully connected layer
        output = self.fc(hidden)

        return output


class LSTMClassifier(nn.Module):
    """LSTM classifier for text classification"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, num_layers=1):
        super(LSTMClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        """Forward pass"""

        # Embedding layer
        embedded = self.embedding(x)

        # LSTM layer
        lstm_out, (hidden, cell) = self.lstm(embedded)

        # Use final hidden state for classification
        hidden = self.dropout(hidden[-1])

        # Fully connected layer
        output = self.fc(hidden)

        return output


# 3. TRANSFORMER ARCHITECTURE

class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""

    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """Scaled dot-product attention"""

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # Attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Apply attention to values
        output = torch.matmul(attention_weights, V)

        return output, attention_weights

    def forward(self, Q, K, V, mask=None):
        """Forward pass"""

        batch_size = Q.size(0)

        # Linear transformations and reshape
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Apply attention
        output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads and apply final linear transformation
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(output)

        return output, attention_weights


class TransformerBlock(nn.Module):
    """Transformer encoder block"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerBlock, self).__init__()

        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """Forward pass"""

        # Multi-head attention with residual connection
        attention_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attention_output))

        # Feed-forward network with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


class TransformerClassifier(nn.Module):
    """Transformer-based text classifier"""

    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=4, d_ff=1024, max_length=100):
        super(TransformerClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, max_length, d_model))

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])

        self.classifier = nn.Linear(d_model, 2)  # Binary classification
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        """Forward pass"""

        # Embedding + positional encoding
        embedded = self.embedding(x) + self.positional_encoding[:, :x.size(1), :]

        # Transformer blocks
        for transformer_block in self.transformer_blocks:
            embedded = transformer_block(embedded)

        # Global average pooling
        pooled = torch.mean(embedded, dim=1)

        # Classification
        output = self.classifier(self.dropout(pooled))

        return output


# 4. TRAINING AND EVALUATION

class NLPTrainer:
    """NLP model training and evaluation"""

    def __init__(self, model, device='cpu', lr=0.001):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

    def train_epoch(self, train_loader):
        """Train for one epoch"""

        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_text, batch_labels in train_loader:
            batch_text, batch_labels = batch_text.to(self.device), batch_labels.to(self.device)

            # Forward pass
            outputs = self.model(batch_text)
            loss = self.criterion(outputs, batch_labels.squeeze())

            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels.squeeze()).sum().item()

        accuracy = 100 * correct / total
        return total_loss / len(train_loader), accuracy

    def evaluate(self, test_loader):
        """Evaluate model performance"""

        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_text, batch_labels in test_loader:
                batch_text, batch_labels = batch_text.to(self.device), batch_labels.to(self.device)

                outputs = self.model(batch_text)
                loss = self.criterion(outputs, batch_labels.squeeze())

                test_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_labels.size(0)
                correct += (predicted == batch_labels.squeeze()).sum().item()

        accuracy = 100 * correct / total
        return test_loss / len(test_loader), accuracy


# 5. NLP DEMONSTRATION

class NLPDemonstrator:
    """Comprehensive NLP demonstration"""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 Using device: {self.device}")

    def demonstrate_text_classification(self):
        """Demonstrate text classification with different models"""

        print("\n📝 TEXT CLASSIFICATION DEMONSTRATION")
        print("=" * 40)

        # Sample data (in practice, you'd load from files)
        texts = [
            "This movie is absolutely fantastic! I loved every minute of it.",
            "The acting was terrible and the plot made no sense.",
            "Great food and excellent service at this restaurant.",
            "The hotel was dirty and the staff was rude.",
            "I love this new smartphone, it has amazing features.",
            "This laptop is slow and keeps crashing.",
        ]

        # Binary labels (positive = 1, negative = 0)
        labels = [1, 0, 1, 0, 1, 0]

        # Initialize text processor
        processor = TextProcessor(vocab_size=1000, max_length=20)
        word_to_idx, idx_to_word = processor.build_vocab(texts)

        # Create dataset
        dataset = TextDataset(texts, labels, processor)
        train_size = int(0.8 * len(dataset))
        test_size = len(dataset) - train_size

        train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

        # Train RNN model
        print("\n🔧 Training RNN model...")
        rnn_model = SimpleRNN(vocab_size=len(word_to_idx), embedding_dim=64,
                             hidden_dim=128, output_dim=2)
        rnn_trainer = NLPTrainer(rnn_model, self.device)

        for epoch in range(50):
            train_loss, train_acc = rnn_trainer.train_epoch(train_loader)

            if (epoch + 1) % 10 == 0:
                test_loss, test_acc = rnn_trainer.evaluate(test_loader)
                print(f"Epoch {epoch+1:2d} - Train Loss: {train_loss:.3f}, Train Acc: {train_acc:.1f}% - "
                      f"Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.1f}%")

        # Train LSTM model
        print("\n🔧 Training LSTM model...")
        lstm_model = LSTMClassifier(vocab_size=len(word_to_idx), embedding_dim=64,
                                   hidden_dim=128, output_dim=2)
        lstm_trainer = NLPTrainer(lstm_model, self.device)

        for epoch in range(50):
            train_loss, train_acc = lstm_trainer.train_epoch(train_loader)

            if (epoch + 1) % 10 == 0:
                test_loss, test_acc = lstm_trainer.evaluate(test_loader)
                print(f"Epoch {epoch+1:2d} - Train Loss: {train_loss:.3f}, Train Acc: {train_acc:.1f}% - "
                      f"Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.1f}%")

        # Train Transformer model
        print("\n🔧 Training Transformer model...")
        transformer_model = TransformerClassifier(vocab_size=len(word_to_idx), d_model=128,
                                                num_heads=8, num_layers=2, d_ff=512)
        transformer_trainer = NLPTrainer(transformer_model, self.device)

        for epoch in range(50):
            train_loss, train_acc = transformer_trainer.train_epoch(train_loader)

            if (epoch + 1) % 10 == 0:
                test_loss, test_acc = transformer_trainer.evaluate(test_loader)
                print(f"Epoch {epoch+1:2d} - Train Loss: {train_loss:.3f}, Train Acc: {train_acc:.1f}% - "
                      f"Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.1f}%")

        return rnn_model, lstm_model, transformer_model

    def run_comprehensive_demo(self):
        """Run comprehensive NLP demonstration"""

        print("\n📝 COMPREHENSIVE NLP DEMONSTRATION")
        print("=" * 40)

        # Text Classification
        print("\n1. TEXT CLASSIFICATION:")
        rnn_model, lstm_model, transformer_model = self.demonstrate_text_classification()

        print("\n✅ NLP demonstration complete!")

        print("\n🎓 Key Learning Outcomes:")
        print("• Text preprocessing and vocabulary building")
        print("• Recurrent neural networks for sequence modeling")
        print("• LSTM networks for long-term dependencies")
        print("• Transformer architecture with attention mechanisms")
        print("• Text classification with modern deep learning")

        print("\n🚀 NLP Capabilities Demonstrated:")
        print("• Text embedding and sequence processing")
        print("• RNN and LSTM architectures")
        print("• Transformer models with attention")
        print("• Text classification applications")
        print("• Modern NLP techniques")

        print("\n🎯 Production-Ready Features:")
        print("• Scalable text processing pipelines")
        print("• Multiple model architectures")
        print("• Training and evaluation workflows")
        print("• Model comparison and selection")
        print("• Production deployment considerations")

        return {
            'rnn_model': rnn_model,
            'lstm_model': lstm_model,
            'transformer_model': transformer_model
        }


# 6. MAIN DEMONSTRATION

def main():
    """Run complete NLP demonstration"""

    print("📝 PYTORCH NATURAL LANGUAGE PROCESSING")
    print("=" * 45)

    # Check PyTorch installation
    print(f"PyTorch version: {torch.__version__}")

    # Initialize demonstrator
    demonstrator = NLPDemonstrator()

    # Run comprehensive demonstration
    results = demonstrator.run_comprehensive_demo()

    print("\n✅ NLP tutorial complete!")

    print("\n📚 What We Learned:")
    print("📝 NLP is transforming how machines understand human language")
    print("📝 RNNs and LSTMs handle sequential data effectively")
    print("📝 Transformers revolutionized NLP with attention mechanisms")
    print("📝 Text classification is a fundamental NLP task")
    print("📝 PyTorch provides excellent NLP tools and models")

    print("\n🚀 Next Steps in NLP:")
    print("🎯 Named entity recognition and extraction")
    print("📊 Sentiment analysis and emotion detection")
    print("🔤 Machine translation and language generation")
    print("📋 Question answering and chatbots")
    print("🌍 Multilingual and cross-lingual models")


if __name__ == "__main__":
    main()
