import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m, n = X.shape
    y = y.reshape(-1, 1)  # Ensure y is a column vector
    weights = weights.reshape(-1, 1).astype(float)

    if method == 'batch':
        step = m
    elif method == 'stochastic':
        step = 1
    elif method == 'mini_batch':
        step = batch_size
    else:
        raise ValueError("Method must be 'batch', 'stochastic', or 'mini_batch'")

 
    # Your code here: implement gradient descent
    for _ in range(n_epochs):
        for i in range(0, m, step):
            X_batch = X[i : i + step]
            y_batch = y[i : i + step]
            
            # Use actual slice length in case the final batch is smaller than step
            current_batch_size = X_batch.shape[0]
            
            predictions = X_batch @ weights
            error = predictions - y_batch
            gradient = (2 / current_batch_size) * (X_batch.T @ error)
            weights -= learning_rate * gradient
 

    return weights.flatten()

 
