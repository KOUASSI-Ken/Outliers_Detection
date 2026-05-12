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
        print(f"✅ {msg}")
    else:
        print(f"❌ {msg} → got {val}, expected {expected}")

def assert_true(cond, msg):
    if cond: print(f"✅ {msg}")
    else:    print(f"❌ {msg}")
    
    #we make a node and verify each attributes manually 
    
    
node = IsolationTreeNode()
print(node.left)       # doit afficher None
print(node.right)      # doit afficher None
print(node.feature)    # doit afficher None
print(node.threshold)  # doit afficher None
print(node.size)       # doit afficher 0
print(node.is_leaf)
    
 