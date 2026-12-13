def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    import numpy as np

    
    return np.divide(np.sum(np.absolute(np.subtract(np.array(forecast),np.array(actual))**2)),len(actual))
