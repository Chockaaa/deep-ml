def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    import numpy as np
    import math
    dot_product = np.dot(arrow,direction)

    dir_length = math.hypot(direction[0], direction[1])

    if dir_length == 0:
        return 0.0
        
    return dot_product / dir_length

