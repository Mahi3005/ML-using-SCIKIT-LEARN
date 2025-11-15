import numpy as np

np.random.seed(42)

arr=np.random.randint(10,101,50)
print(arr)

print(np.mean(arr))
print(np.median(arr))
print(np.var(arr))
print(np.std(arr))
print(np.max(arr))
print(np.min(arr))

normalized_arr=(arr - arr.min()) / (arr.max() - arr.min())
print(normalized_arr)
