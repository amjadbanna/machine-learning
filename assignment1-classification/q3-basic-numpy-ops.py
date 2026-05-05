import numpy as np


arr= np.arange(1,1 +(20*3),3) 

arr *= 11 

arr = arr.reshape(4,5)

arr[1, 2 ] = -arr[1,2]

arr[arr % 2 != 0] = 111

print(arr.sum(axis=0))
print(arr.max(axis=1))

min_idx = arr.argmin()
min_row = min_idx // arr.shape[1]
min_col = min_idx % arr.shape[1]

sub_array = arr[min_row:, min_col:]

print(sub_array)


