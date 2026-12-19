def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    import numpy as np

    xs = np.asarray(xs)
    ys = np.asarray(ys)

    return np.sum(xs * ys)/np.sum(xs**2)
