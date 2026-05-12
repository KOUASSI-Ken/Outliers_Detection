import numpy as np
import pandas as pd 
from .IsolationTree import IsolationTree
 
class IsolationForest:
    
    def __init__(self , n_estimators=100, sample_size=256, contamination=0.1):
        self.n_estimators = n_estimators
        self.sample_size =sample_size
        self.contamination= contamination
        self.trees= []
        self.threshold_ = None
        
    def fit(self, X):
        self.trees = []
        
        max_depth= int(np.ceil(np.log2(self.sample_size)))
        # in this function we choose random points tostart the isolation forest
        for _ in range (self.n_estimators):
            indices = np.random.choice(len(X)), size=min(self.sample_size, len(X), replace=False)
            X_sample = X[indices]
            
            #We create and store the isolation tree
            
            tree = IsolationTree(max_depth=max_depth)
            tree.fit(X_sample)
            self.trees.append(tree)
            
            #Calculate the treshold 
            scores= self.score_samples(X)
            self.threshold_ = np.percentile(scores, 100*(1-self.contamination))
            return self
            
            
            def score_samples(self, X):
                """
                Assign a score to each point. If the score is too high or too low, 
                the point is considered an outlier.
                """
                X=np.array(X)
                c_n = IsolationTree(0)._c(self.sample_size)
                scores=[]
                
                for x in X :
                    """For each point x, 
                     we pass it through each tree; each tree gives a path length, 
                     and we calculate
                     the average of the lengths.
                    """
                    avg_depth = np.mean([tree.path_length(x) for tree in self.trees])
                    # score formula 
                    score = 2 ** (-avg_depth / c_n)
                    scores.append(score)
                    
                return np.array(scores)
            
            def predict(self , x ):
                scores= self.score_samples(X)
                # 1 = normal, -1 = outlier
                return np.where(scores >= self.threshold_, -1, 1)
                
                