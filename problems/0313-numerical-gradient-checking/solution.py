import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    # Your code here
    
    numerical_grad = np.zeros_like(x, dtype=float)
    
    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        numerical_grad[i] = (f(x_plus) - f(x_minus))/(2*epsilon)
    
    relative_error = (
        np.linalg.norm(analytical_grad - numerical_grad) /
        (np.linalg.norm(analytical_grad) +
         np.linalg.norm(numerical_grad) + epsilon)
    )

    return numerical_grad, relative_error
    