import numpy as np

'''
1. Check that gradients match the parameters.
2. Increase the step counter.
3. Update the moving average of gradients.
4. Update the moving average of squared gradients.
5. Correct the early bias.
6. Compute the update.
7. Subtract the update from each parameter.
'''
class Adam:
    """Simple Adam optimizer for lists of numpy parameters.

    Usage:
        opt = Adam(params, lr=0.001)
        opt.step(grads)

    `params` should be a list of numpy arrays (weights and biases).
    `grads` must be a list with the same structure containing gradients.
    """

    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        """
        Initialize the Adam optimizer.

        Args:
            params: List of numpy arrays (weights and biases).
            lr: Learning rate.
            beta1: Exponential decay rate for the first moment estimates.
            beta2: Exponential decay rate for the second moment estimates.
            eps: Small constant for numerical stability.
        """

        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

        # self.ms and self.vs are lists of the same shape as params, initialized to zeros
        # they will store the moving averages of the gradients and squared gradients
        self.ms = [np.zeros_like(p) for p in self.params] 
        self.vs = [np.zeros_like(p) for p in self.params]

    def step(self, grads):
        """Apply one Adam update given a list of gradients matching `params`.

        This updates the arrays in-place.
        """
        if len(grads) != len(self.params):
            raise ValueError("Number of grads must match number of params")

        self.t += 1 # increment timestep
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.ms[i] = self.beta1 * self.ms[i] + (1 - self.beta1) * g          # update biased first moment estimate
            self.vs[i] = self.beta2 * self.vs[i] + (1 - self.beta2) * (g * g)    # update biased second raw moment estimate

            m_hat = self.ms[i] / (1 - self.beta1 ** self.t) # compute bias-corrected first moment estimate
            v_hat = self.vs[i] / (1 - self.beta2 ** self.t) # compute bias-corrected second raw moment estimate

            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps) # compute update
            p -= update # apply update to parameter

    def zero_state(self):
        """Reset optimizer state (ms, vs, timestep)."""
        self.t = 0
        self.ms = [np.zeros_like(p) for p in self.params]
        self.vs = [np.zeros_like(p) for p in self.params]
