import numpy as np

def zscore_normalize(data):
    """Z-score normalization: z = (x - μ) / σ"""
    return (data - data.mean(axis=0)) / data.std(axis=0)

# Read data
data = np.loadtxt('q10-raw-data.csv', delimiter=',')

# Normalize data
normalized = zscore_normalize(data)

# Output rows 10-15, columns 3-5
print(normalized[10:16, 3:6])

# Save 2nd column
np.savetxt('q10-normalized-column.csv', normalized[:, 1], delimiter=',')