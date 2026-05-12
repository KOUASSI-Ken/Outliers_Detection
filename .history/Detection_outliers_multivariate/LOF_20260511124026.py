import numpy as np
import pandas as pd 

class LOF:
    def __init__(self, n_neighbors=20, contamination=0.1):
        self.k= n_neighbors
        self.contamination= contamination
        self.X_train= None
        
        def fit(self, X):
            self.X_train =  np.array(X)
            return self
        
        def euclidean(self, a, b):
            return np.sqrt(np.sum((a - b) ** 2))
        
        def _k_neighbors(self, x, X):
            #Calculate all the distances between x and the points on X 
                distances = [self._euclidean(x, xi) for xi in X]
                distances = np.array(distances)
                
                sorted_idx = np.argsort(distances)
                knn_idx = sorted_idx[1:self.k + 1]   # we exclude x itself (index 0)
                k_dist = distances[sorted_idx[self.k]] # distance to the k-th neighbor

                return knn_idx, k_dist, distances
            
            
            
        def _reach_dist(self, x, neighbor, k_dist_neighbor):
            # max(k-distance(neighbor), actual distance between x and neighbor)
            d = self._euclidean(x, neighbor)
            return max(k_dist_neighbor, d)
        
        
        
        def _lrd(self, x, X):
            knn_idx, k_dist_x, distances = self._k_neighbors(x, X)

        reach_dists = []
        for idx in knn_idx:
            neighbor = X[idx]
           # We need the k-distance of the neighbor
            _, k_dist_neighbor, _ = self._k_neighbors(neighbor, X)
            rd = self._reach_dist(x, neighbor, k_dist_neighbor)
            reach_dists.append(rd)

        # Inverse of the average reachability distances
        avg_reach = np.mean(reach_dists)
        return 1.0 / avg_reach if avg_reach > 0 else 0
    
    
    def score_samples(self, X):
        X = np.array(X)
        scores = []

        for x in X:
            knn_idx, _, _ = self._k_neighbors(x, X)

            # Density of  x
            lrd_x = self._lrd(x, X)

            # the mean density of neighborm
            lrd_neighbors = np.mean([self._lrd(X[idx], X) for idx in knn_idx])

            # Ratio : neighbor density  / x density 
            lof = lrd_neighbors / lrd_x if lrd_x > 0 else float('inf')
            scores.append(lof)

        return np.array(scores)

    def predict(self, X):
        scores = self.score_samples(X)
        threshold = np.percentile(scores, 100 * (1 - self.contamination))
        return np.where(scores >= threshold, -1, 1)