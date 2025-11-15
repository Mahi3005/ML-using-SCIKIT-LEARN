from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

iris=load_iris()
X=iris.data

model=KMeans(n_clusters=3,random_state=42)

model.fit(X)

# add predicted clusters to the data frames

df=pd.DataFrame(X,columns=iris.feature_names)
# print(df.head())
df['Cluster'] = model.labels_

print(df.head())

# Extract cluster centers
centers = model.cluster_centers_

# 🌈 Enhanced Visualization
plt.figure(figsize=(10, 7))

# Scatter plot of clusters
sns.scatterplot(
    x=X[:, 2],
    y=X[:, 3],
    hue=model.labels_,
    palette='rainbow',
    s=80,
    edgecolor='black'
)

# Plot centroids (cluster centers)
plt.scatter(
    centers[:, 2],
    centers[:, 3],
    c='black',
    s=200,
    alpha=0.7,
    marker='X',
    label='Centroids'
)

# Labels and title
plt.xlabel('Petal length (cm)', fontsize=12)
plt.ylabel('Petal width (cm)', fontsize=12)
plt.title('🌼 K-Means Clustering of Iris Data (Enhanced Visualization)', fontsize=14)
plt.legend()
plt.grid(True)
plt.show()