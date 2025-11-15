import numpy as np

# list=[1,2,3,4,5]
# array_list=np.array(list)
# zero=np.zeros((3,4))


# matrix=np.array([[1,2,3],[2,3,4]])
# print(matrix)
# print(zero)

# ones = np.ones((2, 3), dtype=bool)
# print(ones)

# arr=np.arange(0,11,2)
# print(arr)

# arr=np.linspace(0,1,10)
# print(arr)

# identity=np.eye(5)
# print(identity)

a = np.array([[1, 2],
              [3, 4]])

b = np.array([[5, 6],
              [7, 8]])

vstack=np.vstack((a,b))
hstack=np.hstack((a,b))
print(vstack)
print(hstack)

col_stack = np.column_stack((a, b))
print("\nColumn Stack:\n", col_stack)


arr = np.arange(1, 10)
print("\nOriginal Array:", arr)


# Split into 3 equal parts
split_arr = np.split(arr, 3)
print("Split into 3 parts:", split_arr)
