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
        
        def euclidean(se)