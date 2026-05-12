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

 