import numpy as np

def pseudo_distance(lat1, lon1, lat2, lon2):
    """Simple Euclidean distance for masked coordinates."""
    return np.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)
