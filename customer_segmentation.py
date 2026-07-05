import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Read the dataset
df = pd.read_csv("customer_segmentation_dataset.csv")

# Display the first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Select features for clustering
X = df[['AnnualIncome', 'SpendingScore']]

# Create K-Means model
kmeans = KMeans(n_clusters=5, random_state=42)

# Train the model
kmeans.fit(X)

# Assign cluster labels
df['Cluster'] = kmeans.labels_

print("\nCustomer Segments:")
print(df.head())

# Save the segmented dataset BEFORE showing the graph
df.to_csv("customer_segmented_output.csv", index=False)

print("\nSegmented dataset saved as customer_segmented_output.csv")

# Plot the clusters
plt.figure(figsize=(10, 6))

plt.scatter(
    df['AnnualIncome'],
    df['SpendingScore'],
    c=df['Cluster'],
    cmap='viridis',
    s=70,
    edgecolors='black'
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.grid(True)

# Save graph
plt.savefig("customer_segments.png", dpi=300)

print("Graph saved as customer_segments.png")

# Show graph
plt.show()

print("\nProject completed successfully!")