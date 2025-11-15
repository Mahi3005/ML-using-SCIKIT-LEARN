import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy.cluster.hierarchy import dendrogram, linkage
##now we are applying the agglomarative clustering

from sklearn.cluster import AgglomerativeClustering

iris=load_iris()
X=iris.data

df=pd.DataFrame(X,columns=iris.feature_names)

# print(df.head())

model = AgglomerativeClustering(n_clusters=3, affinity='euclidean', linkage='ward')

labels = model.fit_predict(X)

# Add cluster labels to the DataFrame
df['Cluster'] = labels

print(df.head())


plt.figure(figsize=(8, 6))
plt.scatter(X[:, 2], X[:, 3], c=labels, cmap='rainbow', s=80, edgecolor='black')
plt.xlabel('Petal length (cm)')
plt.ylabel('Petal width (cm)')
plt.title('🌼 Hierarchical Clustering on Iris Dataset')
plt.grid(True)
plt.show()

# //plot the dendrogram

# plt.figure(figsize=(10, 7))
# dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
# plt.title("🌲 Dendrogram for Iris Dataset")
# plt.xlabel("Data Points")
# plt.ylabel("Euclidean Distance")
# plt.show()

