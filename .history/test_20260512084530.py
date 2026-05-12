import numpy as np
import pandas as pd
import sys
import os
 
# ── Allow running this file directly from any directory ──────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
 
from Detection_outliers_multivariate.IsolationTreeNode import IsolationTreeNode
from Detection_outliers_multivariate.IsolationTree import IsolationTree
from Detection_outliers_multivariate.IsolationForest import IsolationForest
from Detection_outliers_multivariate.LOF import LOF
from Detection_outliers_univariate.gestion_valeurs_aberrantes import Detection_outliers_univariate

# in this file we will test each module in the code 
def assert_equal(val, expected, msg):
    if val == expected:
        print(f"{msg}")
    else:
        print(f"❌ {msg} → got {val}, expected {expected}")

def assert_true(cond, msg):
    if cond: print(f" {msg}")
    else:    print(f" {msg}")
    
    #we make a node and verify each attributes manually 
    
#----------ISOLATION FOREST TEST --------- 
    
node = IsolationTreeNode()
print(node.left)       # must show  None
print(node.right)      # must show  None
print(node.feature)    # must show  None
print(node.threshold)  # must show  None
print(node.size)       # must show  0
print(node.is_leaf)  #must show False 

"""
RESULTS :
None
None
None
None
0
False
"""

#We test the normalization function  _c(n) which estimates the number of remaining cuts for n points .
tree = IsolationTree(max_depth=8)
print(tree._c(1)) # must give 0   ; RESULTS :0
print(tree._c(2))#must give 1 ; RESULTS : 1 
print(tree._c(256)>0) #must give True  ; RESULTS: True
print(tree._c(256) > tree._c(10)) # must give True . RESULTS : True


#We test if the tree is built correctly and calculates consistent path lengths.

np.random.seed(0)
X = np.random.randn(50, 2)
tree = IsolationTree(max_depth=8)
tree.fit(X)

print(tree.root is not None) #must display true to indicate that the root exists ; RESULTS : True

pl = tree.path_length(X[0])
print(type(pl)) # must display int or float for the pathb ; RESULTS :int 
print(pl > 0)#must display true ; RESULTS : True 


outlier = np.array([99.0, 99.0])
inlier  = np.array([0.0, 0.0])
print(tree.path_length(outlier)) # must be small ; RESULT: 4
print(tree.path_length(inlier))# must be big; RESULT: 10.327020052039781


np.random.seed(42)

X_normal  = np.random.randn(200, 2)
X_outlier = np.random.uniform(8, 10, (10, 2))
X_all     = np.vstack([X_normal, X_outlier])

iforest = IsolationForest(n_estimators=50, sample_size=64, contamination=0.05)
#Contamination allows us to tell the forest the percentage of outliers considered
iforest.fit(X_all)

print(iforest.threshold_ is not None)  # must display true for the calculate of th threshold; RESULTS: True 
print(len(iforest.trees)) #must display 50 to say that all trees are create ; RESULTS: 50 
scores = iforest.score_samples(X_all)
print(len(scores) == len(X_all)) #must show true
print(scores.min() >= 0)                # True RESULT:True 
print(scores.max() <= 1)                # True RESULT:True 

mean_normal = scores[:200].mean() 
mean_outlier = scores[200:].mean()
"""This is the central functional test: if the scores of the outliers
    are not higher than those of the normal points, the algorithm is useless.
"""
print(mean_normal) #RESULTS 0.44942809826105795
print(mean_outlier)# RESULTS 0.757791920971119
print(mean_outlier > mean_normal) #RESULTS: true 


"Prediction of the forest "
preds = iforest.predict(X_all)
valeurs_uniques = set(preds)
print(valeurs_uniques)



    
 