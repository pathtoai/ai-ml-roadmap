"""
Deep Learning & NLP: Neural Networks, CNNs, RNNs, and Transformers
Comprehensive deep learning implementations with modern architectures
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import make_classification, make_moons, load_digits
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. NEURAL NETWORKS FROM SCRATCH

class NeuralNetwork:
    """Custom Neural Network implementation from scratch"""

    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int,
                 learning_rate: float = 0.01, activation: str = 'relu'):
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.activation = activation

        # Initialize weights and biases
        self.weights = []
        self.biases = []

        # Initialize layers
        layer_sizes = [input_size] + hidden_sizes + [output_size]

        for i in range(len(layer_sizes) - 1):
            # He initialization for ReLU, Xavier for others
            if activation == 'relu' and i < len(layer_sizes) - 2:  # Hidden layers
                weight = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2 / layer_sizes[i])
            else:  # Output layer or other activations
                weight = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(1 / layer_sizes[i])

            bias = np.zeros((1, layer_sizes[i+1]))

            self.weights.append(weight)
            self.biases.append(bias)

        # Training history
        self.loss_history = []

    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation function"""
        return np.maximum(0, x)

    def _relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """ReLU derivative"""
        return (x > 0).astype(float)

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _sigmoid_derivative(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid derivative"""
        sig = self._sigmoid(x)
        return sig * (1 - sig)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax activation function"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def _tanh(self, x: np.ndarray) -> np.ndarray:
        """Tanh activation function"""
        return np.tanh(x)

    def _tanh_derivative(self, x: np.ndarray) -> np.ndarray:
        """Tanh derivative"""
        return 1 - np.tanh(x) ** 2

    def _get_activation_function(self, name: str):
        """Get activation function and its derivative"""
        if name == 'relu':
            return self._relu, self._relu_derivative
        elif name == 'sigmoid':
            return self._sigmoid, self._sigmoid_derivative
        elif name == 'tanh':
            return self._tanh, self._tanh_derivative
        else:
            raise ValueError(f"Unsupported activation: {name}")

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Forward pass through the network"""

        activations = [X]
        pre_activations = []

        # Hidden layers
        for i in range(len(self.weights) - 1):
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            pre_activations.append(z)

            if self.activation == 'relu':
                a = self._relu(z)
            elif self.activation == 'sigmoid':
                a = self._sigmoid(z)
            elif self.activation == 'tanh':
                a = self._tanh(z)

            activations.append(a)

        # Output layer (softmax for classification)
        z_output = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        pre_activations.append(z_output)
        output = self._softmax(z_output)
        activations.append(output)

        return output, activations, pre_activations

    def backward(self, X: np.ndarray, y: np.ndarray, output: np.ndarray,
                 activations: List[np.ndarray], pre_activations: List[np.ndarray]):
        """Backward pass (gradient computation)"""

        m = X.shape[0]  # Number of samples

        # Output layer gradients
        dZ_output = output - y
        dW_output = np.dot(activations[-2].T, dZ_output) / m
        db_output = np.sum(dZ_output, axis=0, keepdims=True) / m

        gradients = [(dW_output, db_output)]

        # Hidden layers gradients
        for i in range(len(self.weights) - 2, -1, -1):
            dA = np.dot(dZ_output, self.weights[i+1].T)

            if self.activation == 'relu':
                dZ = dA * self._relu_derivative(pre_activations[i])
            elif self.activation == 'sigmoid':
                dZ = dA * self._sigmoid_derivative(pre_activations[i])
            elif self.activation == 'tanh':
                dZ = dA * self._tanh_derivative(pre_activations[i])

            dW = np.dot(activations[i].T, dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m

            gradients.insert(0, (dW, db))
            dZ_output = dZ

        return gradients

    def update_parameters(self, gradients: List[Tuple[np.ndarray, np.ndarray]]):
        """Update network parameters using gradients"""

        for i, (dW, db) in enumerate(gradients):
            self.weights[i] -= self.learning_rate * dW
            self.biases[i] -= self.learning_rate * db

    def compute_loss(self, output: np.ndarray, y: np.ndarray) -> float:
        """Compute categorical cross-entropy loss"""
        m = y.shape[0]
        loss = -np.sum(y * np.log(output + 1e-8)) / m
        return loss

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000,
            validation_data: Tuple[np.ndarray, np.ndarray] = None) -> 'NeuralNetwork':
        """Train the neural network"""

        print(f"\\n🧠 Training Neural Network ({epochs} epochs)")
        print("-" * 45)

        # Convert labels to one-hot encoding
        if y.ndim == 1:
            num_classes = len(np.unique(y))
            y_onehot = np.zeros((len(y), num_classes))
            y_onehot[np.arange(len(y)), y] = 1
        else:
            y_onehot = y

        for epoch in range(epochs):
            # Forward pass
            output, activations, pre_activations = self.forward(X)

            # Compute loss
            loss = self.compute_loss(output, y_onehot)
            self.loss_history.append(loss)

            # Backward pass
            gradients = self.backward(X, y_onehot, output, activations, pre_activations)

            # Update parameters
            self.update_parameters(gradients)

            # Print progress
            if (epoch + 1) % 100 == 0:
                if validation_data:
                    val_output, _, _ = self.forward(validation_data[0])
                    if validation_data[1].ndim == 1:
                        val_loss = self.compute_loss(val_output, self._to_onehot(validation_data[1], output.shape[1]))
                    else:
                        val_loss = self.compute_loss(val_output, validation_data[1])
                    print(f"Epoch {epoch + 1}/{epochs}: Loss = {loss".6f"}, Val Loss = {val_loss".6f"}")
                else:
                    print(f"Epoch {epoch + 1}/{epochs}: Loss = {loss".6f"}")

        print("✅ Neural network training complete!")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        output, _, _ = self.forward(X)
        return np.argmax(output, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        output, _, _ = self.forward(X)
        return output

    def _to_onehot(self, y: np.ndarray, num_classes: int) -> np.ndarray:
        """Convert labels to one-hot encoding"""
        y_onehot = np.zeros((len(y), num_classes))
        y_onehot[np.arange(len(y)), y] = 1
        return y_onehot


# 2. CONVOLUTIONAL NEURAL NETWORKS

class Conv2D:
    """2D Convolution layer"""

    def __init__(self, num_filters: int, filter_size: int, stride: int = 1, padding: int = 0):
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.stride = stride
        self.padding = padding

        # Initialize filters and biases
        self.filters = np.random.randn(num_filters, filter_size, filter_size) * 0.1
        self.biases = np.zeros((num_filters, 1))

    def forward(self, input_volume: np.ndarray) -> np.ndarray:
        """Forward pass through convolution layer"""

        self.input = input_volume
        batch_size, height, width, channels = input_volume.shape

        # Calculate output dimensions
        out_height = (height - self.filter_size + 2 * self.padding) // self.stride + 1
        out_width = (width - self.filter_size + 2 * self.padding) // self.stride + 1

        # Initialize output volume
        output = np.zeros((batch_size, out_height, out_width, self.num_filters))

        # Add padding if needed
        if self.padding > 0:
            padded_input = np.pad(input_volume,
                                ((0, 0), (self.padding, self.padding),
                                 (self.padding, self.padding), (0, 0)),
                                mode='constant')
        else:
            padded_input = input_volume

        # Convolution operation
        for b in range(batch_size):
            for f in range(self.num_filters):
                for i in range(0, out_height):
                    for j in range(0, out_width):
                        # Extract receptive field
                        i_start = i * self.stride
                        j_start = j * self.stride

                        receptive_field = padded_input[b,
                                                     i_start:i_start + self.filter_size,
                                                     j_start:j_start + self.filter_size,
                                                     :]

                        # Convolution
                        output[b, i, j, f] = np.sum(receptive_field * self.filters[f]) + self.biases[f]

        return output

    def backward(self, dL_dout: np.ndarray, learning_rate: float) -> np.ndarray:
        """Backward pass for convolution layer"""

        batch_size, out_height, out_width, num_filters = dL_dout.shape
        _, height, width, channels = self.input.shape

        # Initialize gradients
        dL_dinput = np.zeros_like(self.input)
        dL_dfilters = np.zeros_like(self.filters)
        dL_dbiases = np.zeros_like(self.biases)

        # Add padding if needed
        if self.padding > 0:
            padded_input = np.pad(self.input,
                                ((0, 0), (self.padding, self.padding),
                                 (self.padding, self.padding), (0, 0)),
                                mode='constant')
            padded_dL_dinput = np.pad(dL_dinput,
                                    ((0, 0), (self.padding, self.padding),
                                     (self.padding, self.padding), (0, 0)),
                                    mode='constant')
        else:
            padded_input = self.input
            padded_dL_dinput = dL_dinput

        # Compute gradients
        for b in range(batch_size):
            for f in range(num_filters):
                for i in range(out_height):
                    for j in range(out_width):
                        # Gradient w.r.t. output
                        grad_output = dL_dout[b, i, j, f]

                        # Extract receptive field
                        i_start = i * self.stride
                        j_start = j * self.stride

                        receptive_field = padded_input[b,
                                                     i_start:i_start + self.filter_size,
                                                     j_start:j_start + self.filter_size,
                                                     :]

                        # Gradient w.r.t. filters
                        dL_dfilters[f] += grad_output * receptive_field[0]  # Simplified for single channel

                        # Gradient w.r.t. input
                        padded_dL_dinput[b,
                                       i_start:i_start + self.filter_size,
                                       j_start:j_start + self.filter_size,
                                       :] += grad_output * self.filters[f]

                        # Gradient w.r.t. biases
                        dL_dbiases[f] += grad_output

        # Remove padding from input gradients
        if self.padding > 0:
            dL_dinput = padded_dL_dinput[:, self.padding:-self.padding, self.padding:-self.padding, :]

        # Update parameters
        self.filters -= learning_rate * dL_dfilters
        self.biases -= learning_rate * dL_dbiases

        return dL_dinput


class MaxPooling2D:
    """2D Max Pooling layer"""

    def __init__(self, pool_size: int = 2, stride: int = 2):
        self.pool_size = pool_size
        self.stride = stride

    def forward(self, input_volume: np.ndarray) -> np.ndarray:
        """Forward pass through max pooling layer"""

        self.input = input_volume
        batch_size, height, width, channels = input_volume.shape

        # Calculate output dimensions
        out_height = (height - self.pool_size) // self.stride + 1
        out_width = (width - self.pool_size) // self.stride + 1

        # Initialize output volume and max indices
        output = np.zeros((batch_size, out_height, out_width, channels))

        # Max pooling operation
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        # Extract pooling region
                        i_start = i * self.stride
                        j_start = j * self.stride

                        pool_region = input_volume[b,
                                                i_start:i_start + self.pool_size,
                                                j_start:j_start + self.pool_size,
                                                c]

                        # Max pooling
                        output[b, i, j, c] = np.max(pool_region)

        return output


class Flatten:
    """Flatten layer for CNN"""

    def forward(self, input_volume: np.ndarray) -> np.ndarray:
        """Flatten 4D input to 2D"""
        self.input_shape = input_volume.shape
        return input_volume.reshape(input_volume.shape[0], -1)


class SimpleCNN:
    """Simple Convolutional Neural Network"""

    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int):
        self.input_shape = input_shape
        self.num_classes = num_classes

        # Build network
        self.conv1 = Conv2D(num_filters=8, filter_size=3, stride=1, padding=1)
        self.pool1 = MaxPooling2D(pool_size=2, stride=2)
        self.flatten = Flatten()
        self.fc = NeuralNetwork(
            input_size=self._calculate_flatten_size(),
            hidden_sizes=[64],
            output_size=num_classes,
            activation='relu'
        )

    def _calculate_flatten_size(self) -> int:
        """Calculate flattened feature size after convolution and pooling"""
        # Simplified calculation for demo
        height = (self.input_shape[0] - 3 + 2 * 1) // 1 + 1  # Conv2D
        height = (height - 2) // 2 + 1  # MaxPooling2D
        width = height  # Assuming square
        return height * width * 8  # 8 filters

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward pass through CNN"""
        X = self.conv1.forward(X)
        X = self.pool1.forward(X)
        X = self.flatten.forward(X)
        X = self.fc.forward(X)[0]  # Get output from neural network
        return X


# 3. RECURRENT NEURAL NETWORKS

class SimpleRNN:
    """Simple RNN cell"""

    def __init__(self, input_size: int, hidden_size: int):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights
        self.W_xh = np.random.randn(input_size, hidden_size) * 0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.W_hy = np.random.randn(hidden_size, 1) * 0.01  # For binary classification
        self.b_h = np.zeros((1, hidden_size))
        self.b_y = np.zeros((1, 1))

        # Hidden state
        self.h = None

    def forward(self, x: np.ndarray, h_prev: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Forward pass through RNN cell"""

        if h_prev is None:
            h_prev = np.zeros((1, self.hidden_size))

        # Compute hidden state
        h = np.tanh(np.dot(x, self.W_xh) + np.dot(h_prev, self.W_hh) + self.b_h)
        self.h = h

        # Compute output
        y = self._sigmoid(np.dot(h, self.W_hy) + self.b_y)

        return y, h

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


class RNNClassifier:
    """RNN for sequence classification"""

    def __init__(self, input_size: int, hidden_size: int, sequence_length: int):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length

        # Create RNN cells
        self.rnn_cells = [SimpleRNN(input_size, hidden_size) for _ in range(sequence_length)]

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward pass through RNN sequence"""

        batch_size = X.shape[0]
        h = None

        # Process sequence
        for t in range(self.sequence_length):
            x_t = X[:, t, :].reshape(batch_size, -1)
            _, h = self.rnn_cells[t].forward(x_t, h)

        return h  # Return final hidden state


# 4. TRANSFORMERS

class MultiHeadAttention:
    """Multi-Head Attention mechanism"""

    def __init__(self, d_model: int, num_heads: int):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Initialize weights
        self.W_q = np.random.randn(d_model, d_model) * 0.01
        self.W_k = np.random.randn(d_model, d_model) * 0.01
        self.W_v = np.random.randn(d_model, d_model) * 0.01
        self.W_o = np.random.randn(d_model, d_model) * 0.01

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Multi-head attention forward pass"""

        batch_size = Q.shape[0]

        # Linear transformations and reshape for multiple heads
        Q = np.dot(Q, self.W_q).reshape(batch_size, -1, self.num_heads, self.d_k)
        K = np.dot(K, self.W_k).reshape(batch_size, -1, self.num_heads, self.d_k)
        V = np.dot(V, self.W_v).reshape(batch_size, -1, self.num_heads, self.d_k)

        # Scaled dot-product attention
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)
        attention_weights = self._softmax(scores)
        attention_output = np.matmul(attention_weights, V)

        # Concatenate heads
        attention_output = attention_output.reshape(batch_size, -1, self.d_model)

        # Final linear transformation
        output = np.dot(attention_output, self.W_o)

        return output

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax function"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class TransformerBlock:
    """Transformer encoder block"""

    def __init__(self, d_model: int, num_heads: int, d_ff: int = 2048):
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = lambda x: self._layer_norm(x)
        self.norm2 = lambda x: self._layer_norm(x)

        # Feed-forward network
        self.W1 = np.random.randn(d_model, d_ff) * 0.01
        self.W2 = np.random.randn(d_ff, d_model) * 0.01
        self.b1 = np.zeros((1, d_ff))
        self.b2 = np.zeros((1, d_model))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass through transformer block"""

        # Multi-head attention with residual connection
        attn_output = self.attention.forward(x, x, x)
        x = self.norm1(x + attn_output)

        # Feed-forward network with residual connection
        ff_output = np.dot(np.maximum(0, np.dot(x, self.W1) + self.b1), self.W2) + self.b2
        x = self.norm2(x + ff_output)

        return x

    def _layer_norm(self, x: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
        """Layer normalization"""
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + epsilon)


# 5. DEEP LEARNING DEMONSTRATIONS

class DeepLearningDemonstrator:
    """Comprehensive deep learning demonstrations"""

    def __init__(self):
        self.datasets = self._generate_sample_datasets()

    def _generate_sample_datasets(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Generate sample datasets for deep learning"""

        print("\\n🧠 Generating Sample Datasets for Deep Learning")
        print("-" * 50)

        # Classification dataset
        X_clf, y_clf = make_classification(
            n_samples=2000, n_features=20, n_informative=10,
            n_redundant=5, n_classes=3, random_state=42
        )

        # Non-linear classification (for neural networks)
        X_moons, y_moons = make_moons(n_samples=1000, noise=0.1, random_state=42)

        # Image-like data (for CNN demo)
        # Create synthetic "images" (28x28 like MNIST)
        n_samples = 1000
        img_size = 8  # Smaller for demo
        X_imgs = np.random.randn(n_samples, img_size, img_size, 1)
        y_imgs = np.random.randint(0, 10, n_samples)  # 10 classes

        # Text-like sequences (for RNN/Transformer demo)
        vocab_size = 100
        seq_length = 20
        embedding_dim = 32
        X_text = np.random.randint(0, vocab_size, (500, seq_length))
        y_text = np.random.randint(0, 2, 500)  # Binary classification

        datasets = {
            'classification': {'X': X_clf, 'y': y_clf},
            'moons': {'X': X_moons, 'y': y_moons},
            'images': {'X': X_imgs, 'y': y_imgs},
            'text': {'X': X_text, 'y': y_text}
        }

        print("✅ Deep learning datasets generated:")
        for name, data in datasets.items():
            print(f"  {name}: {data['X'].shape}")

        return datasets

    def demonstrate_neural_network(self) -> Dict[str, Any]:
        """Demonstrate custom neural network"""

        print("\\n🧠 NEURAL NETWORK DEMONSTRATION")
        print("=" * 35)

        data = self.datasets['moons']
        X_train, X_test, y_train, y_test = train_test_split(
            data['X'], data['y'], test_size=0.2, random_state=42
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Create neural network
        nn = NeuralNetwork(
            input_size=X_train_scaled.shape[1],
            hidden_sizes=[16, 8],
            output_size=2,
            learning_rate=0.1,
            activation='relu'
        )

        # Train neural network
        nn.fit(X_train_scaled, y_train, epochs=500)

        # Make predictions
        y_pred = nn.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"Neural Network Accuracy: {accuracy".4f"}")

        # Plot decision boundary
        self._plot_decision_boundary(nn, X_test_scaled, y_test, scaler, "Neural Network")

        return {
            'model': nn,
            'accuracy': accuracy,
            'loss_history': nn.loss_history
        }

    def demonstrate_cnn(self) -> Dict[str, Any]:
        """Demonstrate convolutional neural network"""

        print("\\n📷 CNN DEMONSTRATION")
        print("=" * 20)

        data = self.datasets['images']
        X_train, X_test, y_train, y_test = train_test_split(
            data['X'], data['y'], test_size=0.2, random_state=42
        )

        # Create CNN
        cnn = SimpleCNN(
            input_shape=(data['X'].shape[1], data['X'].shape[2], data['X'].shape[3]),
            num_classes=10
        )

        print("CNN Architecture:")
        print(f"  Input: {cnn.input_shape}")
        print(f"  Conv2D: 8 filters, 3x3 kernel")
        print(f"  MaxPool: 2x2 pooling")
        print(f"  Flatten: {cnn._calculate_flatten_size()} features")
        print("  Dense: 64 -> 10"

        # Note: Training CNN from scratch would be very slow without proper optimization
        # For demo purposes, we'll use a simplified version

        return {
            'model': cnn,
            'train_data': (X_train, y_train),
            'test_data': (X_test, y_test)
        }

    def demonstrate_rnn(self) -> Dict[str, Any]:
        """Demonstrate recurrent neural network"""

        print("\\n🔄 RNN DEMONSTRATION")
        print("=" * 20)

        data = self.datasets['text']
        X_train, X_test, y_train, y_test = train_test_split(
            data['X'], data['y'], test_size=0.2, random_state=42
        )

        # Create RNN
        rnn = RNNClassifier(
            input_size=100,  # vocab_size
            hidden_size=32,
            sequence_length=20
        )

        print("RNN Architecture:")
        print(f"  Input: {X_train.shape}")
        print("  RNN: 32 hidden units"
        print(f"  Sequence length: {rnn.sequence_length}")

        # Forward pass demo
        sample_batch = X_train[:5]  # Small batch for demo
        output = rnn.forward(sample_batch.reshape(5, 20, 100))

        print(f"  Output shape: {output.shape}")

        return {
            'model': rnn,
            'output_shape': output.shape,
            'sample_output': output
        }

    def demonstrate_transformer(self) -> Dict[str, Any]:
        """Demonstrate transformer architecture"""

        print("\\n🤖 TRANSFORMER DEMONSTRATION")
        print("=" * 30)

        # Create sample input
        batch_size = 4
        seq_length = 10
        d_model = 64

        # Random input (representing embedded tokens)
        x = np.random.randn(batch_size, seq_length, d_model)

        # Create transformer block
        transformer = TransformerBlock(d_model=64, num_heads=8)

        print("Transformer Block:")
        print(f"  Input: {x.shape}")
        print("  Multi-head attention"
        print("  Feed-forward network"
        print("  Layer normalization"

        # Forward pass
        output = transformer.forward(x)

        print(f"  Output: {output.shape}")

        # Demonstrate attention mechanism
        attention = MultiHeadAttention(d_model=64, num_heads=8)
        attn_output = attention.forward(x, x, x)

        print(f"  Attention output: {attn_output.shape}")

        return {
            'model': transformer,
            'attention_output': attn_output,
            'block_output': output
        }

    def _plot_decision_boundary(self, model, X: np.ndarray, y: np.ndarray,
                              scaler: StandardScaler, title: str):
        """Plot decision boundary for 2D data"""

        # Create mesh grid
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                           np.arange(y_min, y_max, 0.02))

        # Scale mesh points
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        mesh_points_scaled = scaler.transform(mesh_points)

        # Predict on mesh
        Z = model.predict(mesh_points_scaled)
        Z = Z.reshape(xx.shape)

        # Plot
        plt.figure(figsize=(10, 8))
        plt.contourf(xx, yy, Z, alpha=0.4, levels=np.arange(len(np.unique(y)) + 1) - 0.5)
        plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', s=50)
        plt.title(f'Decision Boundary - {title}')
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.colorbar()
        plt.grid(True, alpha=0.3)
        plt.show()

    def run_comprehensive_comparison(self) -> Dict[str, Any]:
        """Run comprehensive deep learning comparison"""

        print("\\n🏆 COMPREHENSIVE DEEP LEARNING COMPARISON")
        print("=" * 50)

        results = {}

        # Neural Network
        print("\\n1. Neural Networks:")
        nn_results = self.demonstrate_neural_network()
        results['neural_network'] = nn_results

        # CNN
        print("\\n2. Convolutional Neural Networks:")
        cnn_results = self.demonstrate_cnn()
        results['cnn'] = cnn_results

        # RNN
        print("\\n3. Recurrent Neural Networks:")
        rnn_results = self.demonstrate_rnn()
        results['rnn'] = rnn_results

        # Transformer
        print("\\n4. Transformers:")
        transformer_results = self.demonstrate_transformer()
        results['transformer'] = transformer_results

        # Summary
        print("\\n📊 DEEP LEARNING ARCHITECTURES SUMMARY")
        print("-" * 45)

        print("\\nArchitecture\\t\\tKey Features\\t\\tUse Cases")
        print("-" * 70)

        architectures = [
            ("Neural Networks", "Dense layers, backpropagation", "Structured data, classification"),
            ("CNNs", "Convolution, pooling, hierarchies", "Images, computer vision"),
            ("RNNs", "Sequential processing, memory", "Time series, text sequences"),
            ("Transformers", "Attention, parallel processing", "Text, long sequences")
        ]

        for arch, features, use_cases in architectures:
            print(f"{arch"15"}\\t{features"25"}\\t{use_cases}")

        return results


# 6. MAIN DEMONSTRATION

def main():
    """Run complete deep learning demonstration"""

    print("🧠 DEEP LEARNING & NLP")
    print("=" * 25)

    # Initialize demonstrator
    demonstrator = DeepLearningDemonstrator()

    # Run comprehensive comparison
    results = demonstrator.run_comprehensive_comparison()

    print("\\n✅ Deep Learning & NLP demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Built neural networks from scratch with backpropagation")
    print("• Implemented CNNs with convolution and pooling")
    print("• Created RNNs for sequential data processing")
    print("• Developed transformer attention mechanisms")
    print("• Understood modern deep learning architectures")

    print("\\n🚀 Deep Learning Capabilities Demonstrated:")
    print("• Neural Networks: Universal function approximators")
    print("• CNNs: Spatial hierarchy learning for images")
    print("• RNNs: Temporal dependency modeling")
    print("• Transformers: Attention-based parallel processing")

    print("\\n🎯 Modern DL Architectures Covered:")
    print("• Feed-forward neural networks with various activations")
    print("• Convolutional networks for computer vision")
    print("• Recurrent networks for sequence modeling")
    print("• Attention mechanisms for long-range dependencies")

    print("\\n📚 Ready for Advanced Topics:")
    print("• Model interpretation and explainability")
    print("• Handling imbalanced datasets")
    print("• Ensemble methods for deep learning")
    print("• Production deployment of DL models")


if __name__ == "__main__":
    main()
