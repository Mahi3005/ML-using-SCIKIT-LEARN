import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

iris=load_iris()

X=iris.data
y=iris.target

##apply PCA

pca=PCA(n_components=2)

X_pca=pca.fit_transform(X)

# Create DataFrame
df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
df['Target'] = y

print(df.head())


plt.figure(figsize=(8,6))
plt.scatter(df['PC1'], df['PC2'], c=df['Target'], cmap='rainbow', s=100, edgecolor='black')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("🌈 PCA Visualization of Iris Dataset")
plt.grid(True)
plt.show()