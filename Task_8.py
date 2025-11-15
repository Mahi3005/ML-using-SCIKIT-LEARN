import numpy as np

arr=np.arange(1,17).reshape(4,4)

print("matrix" , arr)

print(arr[2,1])
print(arr[1,:])
print(arr[:,-1])
print(arr[2:,2:])