#!/usr/bin/env python3
"""
PyTorch Deep Learning Fundamentals: Neural Networks, Tensors, and Autograd
Comprehensive introduction to PyTorch for deep learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. TENSOR OPERATIONS AND AUTOGRAD

class PyTorchFundamentals:
    """Comprehensive PyTorch fundamentals demonstration"""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 Using device: {self.device}")

    def demonstrate_tensors(self):
        """Demonstrate PyTorch tensor operations"""

        print("\n🔢 TENSOR OPERATIONS DEMONSTRATION")
        print("=" * 40)

        # Create tensors
        print("\n📊 Creating Tensors:")

        # Empty tensor
        empty_tensor = torch.empty(3, 4)
        print(f"Empty tensor: {empty_tensor.shape}")

        # Random tensor
        random_tensor = torch.rand(3, 4)
        print(f"Random tensor: {random_tensor.shape}")

        # Zero tensor
        zero_tensor = torch.zeros(3, 4)
        print(f"Zero tensor: {zero_tensor.shape}")

        # Ones tensor
        ones_tensor = torch.ones(3, 4)
        print(f"Ones tensor: {ones_tensor.shape}")

        # From numpy
        numpy_array = np.array([[1, 2, 3], [4, 5, 6]])
        tensor_from_numpy = torch.from_numpy(numpy_array)
        print(f"From numpy: {tensor_from_numpy.shape}")

        # Tensor operations
        print("\n🔄 Tensor Operations:")

        x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
        y = torch.tensor([[7, 8, 9], [10, 11, 12]], dtype=torch.float32)

        print(f"Addition: {torch.add(x, y)}")
        print(f"Subtraction: {torch.sub(x, y)}")
        print(f"Multiplication: {torch.mul(x, y)}")
        print(f"Division: {torch.div(x, y)}")

        # Matrix operations
        print(f"Matrix multiplication: {torch.mm(x.t(), y)}")
        print(f"Element-wise multiplication: {torch.mul(x, y)}")

        # Reshaping
        reshaped = x.view(3, 2)
        print(f"Reshaped tensor: {reshaped.shape}")

        return x, y

    def demonstrate_autograd(self):
        """Demonstrate automatic differentiation"""

        print("\n🎯 AUTOGRAD DEMONSTRATION")
        print("=" * 30)

        # Create tensors with gradient tracking
        x = torch.tensor(2.0, requires_grad=True)
        y = torch.tensor(3.0, requires_grad=True)

        print(f"Input tensors: x={x}, y={y}")

        # Define computation graph
        z = x**2 + y**3 + 2*x*y
        print(f"Computation: z = x² + y³ + 2xy = {z.item():.2f}")

        # Compute gradients
        z.backward()

        print(f"∂z/∂x = {x.grad.item():.2f}")
        print(f"∂z/∂y = {y.grad.item():.2f}")

        # Expected gradients: dz/dx = 2x + 2y = 2*2 + 2*3 = 10
        #                     dz/dy = 3y² + 2x = 3*9 + 2*2 = 31

        # More complex example
        print("\n🔬 Complex Computation Graph:")

        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)

        c = torch.sum(a * b + a**2)
        c.backward()

        print(f"Vector computation: c = Σ(a·b + a²) = {c.item():.2f}")
        print(f"∂c/∂a = {a.grad}")
        print(f"∂c/∂b = {b.grad}")

        return a, b, c


# 2. NEURAL NETWORK ARCHITECTURES

class NeuralNetwork(nn.Module):
    """Custom neural network implementation"""

    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        super(NeuralNetwork, self).__init__()

        self.layers = nn.ModuleList()

        # Input layer
        prev_size = input_size

        # Hidden layers
        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size

        # Output layer
        self.layers.append(nn.Linear(prev_size, output_size))

        self.activation = activation

    def forward(self, x):
        """Forward pass"""

        for i, layer in enumerate(self.layers[:-1]):  # All except output layer
            x = layer(x)
            if self.activation == 'relu':
                x = F.relu(x)
            elif self.activation == 'sigmoid':
                x = torch.sigmoid(x)
            elif self.activation == 'tanh':
                x = F.tanh(x)

        # Output layer (no activation for regression, sigmoid for binary classification)
        x = self.layers[-1](x)

        return x


class NeuralNetworkTrainer:
    """Neural network training and evaluation"""

    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss() if model.layers[-1].out_features == 1 else nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)

    def train_epoch(self, train_loader):
        """Train for one epoch"""

        self.model.train()
        total_loss = 0

        for batch_data, batch_labels in train_loader:
            batch_data, batch_labels = batch_data.to(self.device), batch_labels.to(self.device)

            # Forward pass
            outputs = self.model(batch_data)
            loss = self.criterion(outputs.squeeze() if outputs.dim() > 1 else outputs, batch_labels)

            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def evaluate(self, test_loader):
        """Evaluate model performance"""

        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_data, batch_labels in test_loader:
                batch_data, batch_labels = batch_data.to(self.device), batch_labels.to(self.device)

                outputs = self.model(batch_data)
                loss = self.criterion(outputs.squeeze() if outputs.dim() > 1 else outputs, batch_labels)
                total_loss += loss.item()

                if outputs.dim() > 1:  # Multi-class classification
                    _, predicted = torch.max(outputs.data, 1)
                    total += batch_labels.size(0)
                    correct += (predicted == batch_labels).sum().item()
                else:  # Regression
                    total += batch_labels.size(0)

        if outputs.dim() > 1:
            accuracy = 100 * correct / total
            return total_loss / len(test_loader), accuracy
        else:
            return total_loss / len(test_loader), None


# 3. COMPREHENSIVE DEMONSTRATION

class DeepLearningDemonstrator:
    """Comprehensive deep learning demonstration"""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fundamentals = PyTorchFundamentals()

    def demonstrate_regression(self):
        """Demonstrate neural network regression"""

        print("\n📈 NEURAL NETWORK REGRESSION")
        print("=" * 35)

        # Generate regression data
        np.random.seed(42)
        X = np.random.randn(1000, 5)
        true_weights = np.array([1.5, -2.0, 0.5, 3.0, -1.0])
        y = np.dot(X, true_weights) + np.random.normal(0, 0.1, 1000)

        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).view(-1, 1)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

        # Create datasets and dataloaders
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        # Create and train model
        model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32, 16], output_size=1)
        trainer = NeuralNetworkTrainer(model, self.device)

        print("🔧 Training neural network...")
        train_losses = []

        for epoch in range(100):
            train_loss = trainer.train_epoch(train_loader)
            train_losses.append(train_loss)

            if (epoch + 1) % 20 == 0:
                test_loss, _ = trainer.evaluate(test_loader)
                print(f"Epoch {epoch+1:3d}/100 - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

        # Final evaluation
        test_loss, _ = trainer.evaluate(test_loader)
        print(f"\n✅ Final Test MSE: {test_loss:.4f}")

        # Visualize training progress
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses)
        plt.title('Training Loss Convergence')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.grid(True, alpha=0.3)
        plt.show()

        return model, trainer

    def demonstrate_classification(self):
        """Demonstrate neural network classification"""

        print("\n🔍 NEURAL NETWORK CLASSIFICATION")
        print("=" * 40)

        # Generate classification data
        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                                 n_redundant=5, n_classes=3, random_state=42)

        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

        # Create datasets and dataloaders
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        # Create and train model
        model = NeuralNetwork(input_size=20, hidden_sizes=[64, 32, 16], output_size=3)
        trainer = NeuralNetworkTrainer(model, self.device)

        print("🔧 Training neural network...")
        train_losses = []

        for epoch in range(100):
            train_loss = trainer.train_epoch(train_loader)
            train_losses.append(train_loss)

            if (epoch + 1) % 20 == 0:
                test_loss, accuracy = trainer.evaluate(test_loader)
                print(f"Epoch {epoch+1:3d}/100 - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%")

        # Final evaluation
        test_loss, accuracy = trainer.evaluate(test_loader)
        print(f"\n✅ Final Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%")

        # Visualize training progress
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses)
        plt.title('Training Loss Convergence')
        plt.xlabel('Epoch')
        plt.ylabel('Cross-Entropy Loss')
        plt.grid(True, alpha=0.3)
        plt.show()

        return model, trainer

    def run_comprehensive_demo(self):
        """Run comprehensive PyTorch demonstration"""

        print("\n🚀 COMPREHENSIVE PYTORCH DEMONSTRATION")
        print("=" * 50)

        # Tensor operations
        print("\n1. TENSOR OPERATIONS:")
        x, y = self.fundamentals.demonstrate_tensors()

        # Autograd
        print("\n2. AUTOMATIC DIFFERENTIATION:")
        a, b, c = self.fundamentals.demonstrate_autograd()

        # Neural network regression
        print("\n3. NEURAL NETWORK REGRESSION:")
        reg_model, reg_trainer = self.demonstrate_regression()

        # Neural network classification
        print("\n4. NEURAL NETWORK CLASSIFICATION:")
        clf_model, clf_trainer = self.demonstrate_classification()

        print("\n✅ PyTorch fundamentals demonstration complete!")

        print("\n🎓 Key Learning Outcomes:")
        print("• PyTorch tensor operations and automatic differentiation")
        print("• Neural network architecture design and implementation")
        print("• Training loops and model evaluation")
        print("• Regression and classification with PyTorch")
        print("• GPU acceleration and device management")

        print("\n🚀 PyTorch Capabilities Demonstrated:")
        print("• Efficient tensor computations with GPU support")
        print("• Automatic gradient computation with autograd")
        print("• Flexible neural network architecture design")
        print("• Production-ready training and evaluation pipelines")
        print("• Scalable data loading with DataLoader")

        print("\n🎯 Ready for Advanced Deep Learning:")
        print("• Computer vision with convolutional neural networks")
        print("• Natural language processing with transformers")
        print("• Advanced architectures and techniques")
        print("• Production deployment and optimization")

        return {
            'tensor_demo': (x, y),
            'autograd_demo': (a, b, c),
            'regression_model': reg_model,
            'classification_model': clf_model
        }


# 4. MAIN DEMONSTRATION

def main():
    """Run complete PyTorch fundamentals demonstration"""

    print("🔥 PYTORCH DEEP LEARNING FUNDAMENTALS")
    print("=" * 45)

    # Check PyTorch installation
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Initialize demonstrator
    demonstrator = DeepLearningDemonstrator()

    # Run comprehensive demonstration
    results = demonstrator.run_comprehensive_demo()

    print("\n✅ PyTorch fundamentals tutorial complete!")

    print("\n📚 What We Learned:")
    print("🔥 PyTorch is a powerful deep learning framework")
    print("🔥 Automatic differentiation enables gradient computation")
    print("🔥 Neural networks can solve complex problems")
    print("🔥 GPU acceleration speeds up training significantly")
    print("🔥 PyTorch provides production-ready tools")

    print("\n🚀 Next Steps in Deep Learning:")
    print("🏗️ Computer vision with CNNs")
    print("📝 Natural language processing")
    print("⚡ Advanced architectures and techniques")
    print("🎯 Production deployment strategies")


if __name__ == "__main__":
    main()
