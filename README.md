# Customer Clustering

Groups 793 customers from the Superstore sales dataset by their buying behaviour, and compares five clustering methods.

## Approach

1. Build one profile per customer: total sales, number of orders, average sale value and number of categories bought.
2. Apply a log transform and standard scaling.
3. Run the clustering methods and compare their scores.
4. Plot the results using PCA and t-SNE.

## Results

| Algorithm | Clusters | Silhouette Score | Davies-Bouldin Index |
|-----------|----------|------------------|----------------------|
| K-Means (random init) | 3 | 0.2960 | 1.2203 |
| K-Means++ | 3 | 0.2960 | 1.2203 |
| K-Medoids (PAM) | 3 | 0.2589 | 1.1898 |
| Agglomerative (Ward) | 3 | 0.2400 | 1.1849 |
| DBSCAN (eps=0.8, MinPts=5) | 2 | 0.4063 | 1.1585 |

A higher silhouette score and a lower Davies-Bouldin index are better. DBSCAN scores best on both, but its scores leave out the customers it marks as noise, so it isn't a like-for-like comparison.

![PCA vs t-SNE](pca_vs_tsne_output.png)
![Dendrogram](dendrogram_output.png)
![DBSCAN](dbscan_output.png)

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
python clustering_assignment.py
```
