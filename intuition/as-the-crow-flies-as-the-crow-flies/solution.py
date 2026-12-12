def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    import numpy as np

    diff = np.array(b) - np.array(a)


    

    return np.sqrt(np.sum(diff ** 2))
