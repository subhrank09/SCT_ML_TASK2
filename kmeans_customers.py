import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import seaborn as sns

# Step 1: Load the data
df = pd.read_csv('Mall_Customers.csv')  # Update filename if needed

print(df.head())

# Step 2: Choose relevant features for clustering
# Typical: 'Annual Income (k$)' and 'Spending Score (1-100)'
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Step 3: Find the optimal number of clusters (the elbow method)
wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, init='k-means++', random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

plt.figure(figsize=(8,4))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# Step 4: Choose number of clusters (e.g., 5) and fit K-means
k = 5
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(X)

# Add cluster labels to the dataframe
df['Cluster'] = clusters

# Step 5: Visualize the clusters
plt.figure(figsize=(8,6))
sns.scatterplot(
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    data=df, 
    hue='Cluster', 
    palette='Set1',
    s=100
)
plt.scatter(
    kmeans.cluster_centers_[:,0], 
    kmeans.cluster_centers_[:,1], 
    s=300, c='yellow', label='Centroids', marker='*'
)
plt.title('Customer Segments by K-means Clustering')
plt.legend()
plt.show()

# Step 6: Save clustered data
df.to_csv('Mall_Customers_with_clusters.csv', index=False)
print(df.head())

