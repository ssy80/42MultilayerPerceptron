import numpy as np

class MLP:
    def __init__(
        self,
        layer_sizes=None,
        input_size=None,
        output_size=None,
        hidden_count: int = 2,
        hidden_units: int = 16,
        hidden_sizes=None,
    ):
        """Create an MLP.

        Modes:
        - Provide `layer_sizes` directly as a list: [input, h1, h2, ..., output]
        - Or provide `input_size` and `output_size` and control hidden architecture with either
          `hidden_sizes` (list/tuple) or `hidden_count` + `hidden_units`.

        By default the network will contain `hidden_count=2` hidden layers of `hidden_units=16`.
        """
        if layer_sizes is None:
            if input_size is None or output_size is None:
                raise ValueError("Provide either `layer_sizes` or both `input_size` and `output_size`")

            if hidden_sizes is not None:
                hidden_list = list(hidden_sizes)
            else:
                hidden_list = [hidden_units] * max(1, int(hidden_count))

            self.layer_sizes = [input_size] + hidden_list + [output_size]
        else:
            # If user provided explicit layer_sizes, respect it as-is
            self.layer_sizes = list(layer_sizes)

        self.weights = []
        self.biases = []
        self._initialize_weights()

    def _initialize_weights(self):
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            fan_out = self.layer_sizes[i + 1]
            # He initialization for ReLU: N(0, sqrt(2 / fan_in))
            weight_matrix = np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)
            bias_vector = np.zeros((1, fan_out))
            self.weights.append(weight_matrix)
            self.biases.append(bias_vector)
    
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward(self, X):
        activations = [X]
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = np.dot(activations[-1], W) + b
            #a = np.maximum(0, z)  # ReLU activation
            a = self.relu(z)
            activations.append(a)
        
        # Output layer with softmax activation
        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        a = self.softmax(z)
        activations.append(a)
        
        return activations
    
    def backward(self, activations, y_true):
        """Compute gradients for weights and biases given forward `activations`

        `activations` is the list returned by `forward(X)` (a0=inputs, aL=softmax outputs).
        `y_true` is an integer array of shape (m,) with class labels.

        Returns a list of gradients matching `self.weights + self.biases`.
        """
        m = y_true.shape[0]
        # ensure y_true is 1D integer array
        y_true = y_true.reshape(-1)

        y_pred = activations[-1]
        # initialize lists for gradients
        dWs = [None] * len(self.weights)
        dbs = [None] * len(self.biases)

        # softmax + cross-entropy gradient
        y_onehot = np.zeros_like(y_pred)
        y_onehot[np.arange(m), y_true] = 1
        dZ = (y_pred - y_onehot)  # shape (m, n_classes)

        # backprop through layers
        for i in range(len(self.weights) - 1, -1, -1):
            a_prev = activations[i]  # shape (m, fan_in)
            # gradients for current layer
            dW = a_prev.T.dot(dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m

            dWs[i] = dW
            dbs[i] = db

            if i > 0:
                # propagate to previous layer
                dA_prev = dZ.dot(self.weights[i].T)
                # derivative of ReLU on activations[i] (post-activation)
                dZ = dA_prev * (activations[i] > 0)

        # return grads in same order as params: weights then biases
        grads = dWs + dbs
        return grads

    def loss(self, y_pred, y_true):
        m = y_true.shape[0]
        log_likelihood = -np.log(y_pred[range(m), y_true])
        loss = np.sum(log_likelihood) / m
        return loss
    
    def relu(self, z):
        return np.maximum(0, z)
   
    '''def fit(self, X, y, epochs=100, learning_rate=0.01):
        for epoch in range(epochs):
            activations = self.forward(X)
            loss = self.loss(activations[-1], y)
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")
            self.backward(activations, y)
            self.optimize(X, y, learning_rate)
    '''

    #def predict(self, X):
    #    activations = self.forward(X)
    #    return np.argmax(activations[-1], axis=1)

    def create_adam(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        """Create an `Adam` optimizer bound to this model's parameters.

        Returns an instance of `optim.Adam` that will update `weights` and `biases` in-place.
        """
        try:
            from optim import Adam
        except Exception:
            # relative import fallback
            from .optim import Adam

        params = self.weights + self.biases
        return Adam(params, lr=lr, beta1=beta1, beta2=beta2, eps=eps)

    def predict(self, X, return_proba=False):
        """Return class labels or probabilities for input X.

        Args:
            X: array-like shape (m, n_features)
            return_proba: if True, return softmax probabilities instead of labels

        Returns:
            np.ndarray of shape (m,) with class labels, or (m, n_classes) with probabilities
        """
        activations = self.forward(X)
        probs = activations[-1]
        if return_proba:
            return probs
        return np.argmax(probs, axis=1)

    def train(
        self,
        X,
        y,
        epochs=10,
        batch_size=32,
        lr=0.001,
        shuffle=True,
        verbose=1,
        X_val=None,
        y_val=None,
        early_stopping=False,
        patience=5,
        min_delta=0.0,
    ):
        """Simple training loop using Adam and the implemented backward pass.

        Args:
            X: training inputs (m, n_features)
            y: training integer labels (m,)
            epochs: number of passes over the data
            batch_size: minibatch size (None means full-batch)
            lr: learning rate for Adam
            shuffle: whether to shuffle each epoch
            verbose: 0/1 for logging
            X_val, y_val: optional validation set to track val loss

        Returns:
            history dict with `loss`, `val_loss` (if val provided), `acc`, `val_acc` lists
        """
        m = X.shape[0]
        if batch_size is None:
            batch_size = m

        opt = self.create_adam(lr=lr)

        # early stopping state
        if early_stopping:
            if X_val is None or y_val is None:
                print("Warning: early_stopping enabled but no validation set provided — disabling early stopping")
                early_stopping = False
            else:
                best_val_loss = np.inf
                best_weights = [w.copy() for w in self.weights]
                best_biases = [b.copy() for b in self.biases]
                wait = 0


        history = {"loss": [], "acc": []}
        if X_val is not None:
            history["val_loss"] = []
            history["val_acc"] = []

        for epoch in range(1, epochs + 1):
            # shuffle
            if shuffle:
                perm = np.random.permutation(m)
                X_sh = X[perm]
                y_sh = y[perm]
            else:
                X_sh = X
                y_sh = y

            # minibatch loop
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                Xb = X_sh[start:end]
                yb = y_sh[start:end]

                acts = self.forward(Xb)
                grads = self.backward(acts, yb)
                opt.step(grads)

            # end of epoch — evaluate
            preds = self.forward(X)[-1]
            loss = self.loss(preds, y)
            labels = np.argmax(preds, axis=1)
            acc = np.mean(labels == y)
            history["loss"].append(float(loss))
            history["acc"].append(float(acc))

            if X_val is not None:
                preds_val = self.forward(X_val)[-1]
                val_loss = self.loss(preds_val, y_val)
                val_labels = np.argmax(preds_val, axis=1)
                val_acc = np.mean(val_labels == y_val)
                history["val_loss"].append(float(val_loss))
                history["val_acc"].append(float(val_acc))

                # early stopping check
                if early_stopping:
                    if val_loss + min_delta < best_val_loss:
                        best_val_loss = val_loss
                        best_weights = [w.copy() for w in self.weights]
                        best_biases = [b.copy() for b in self.biases]
                        wait = 0
                    else:
                        wait += 1
                        if wait >= int(patience):
                            # restore best weights and stop
                            self.weights = [w.copy() for w in best_weights]
                            self.biases = [b.copy() for b in best_biases]
                            history["stopped_epoch"] = epoch
                            if verbose:
                                print(f"Early stopping at epoch {epoch}")
                            return history

            if verbose:
                msg = f"Epoch {epoch}/{epochs} — loss: {loss:.4f} — acc: {acc:.4f}"
                if X_val is not None:
                    msg += f" — val_loss: {val_loss:.4f} — val_acc: {val_acc:.4f}"
                print(msg)

        return history
    