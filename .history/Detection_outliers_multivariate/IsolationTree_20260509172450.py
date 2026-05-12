import numpy as np
from .IsolationTreeNode import IsolationTreeNode

class IsolationTree:
        
        """in this class we make a isolationTree 
           and show how it treat a point in the dataset 
        """
        def __init__(self, max_depth):
            self.max_depth = max_depth
            self.root = None
            
        def fit(self, X):
            self.root = self.build(X, depth=0)#Call build to create the entire tree
            return self
        
        def _build(self, X, depth):
            """constructs a node, calls itself to construct the children, and so on.
            """
            node = IsolationTreeNode()
            node.size= len(X)
            
            #Stop condition 
            if depth>= self.max_depth or len(X)<= 1:
                node.is_leaf = True
                return node
            
            #Choose a random feature
            n_features=X.shape[1]
            node.feature = np.random.randint(0, n_features)
            
            #extract values of this feature
            col = X[:, node.feature]
            col_min, col_max= col.min(), col.max()
            
            #If all the points have the same values we have a leaf
            if col_min == col_max:
                node.is_leaf = True
                return node 
            
            #choose a random thresold between the min and the max
            node.threshold = np.random.uniform(col_min,col_max)
            
            
            #separation of points 
            left_mask = col < node.threshold #for small values  
            right_mask = ~left_mask #for great values 
            
            #recursion
            node.left = self._build(X[left_mask], depth + 1)
            node.right= self._build(X[right_mask], depth + 1)
            
            return node
        
        
        
        def path_length(self, x):
            """this function calculates  the numer of split is needed 
            to isolate a point 
            """
            return self._path(x,self.root, current_depth=0)
        
        def _path(self, x , node , current_depth):
            """this function traverses the tree to find until a leaf 
        
            Args:
                x (_type_): _description_
                node (_type_): _description_
                current_depth (_type_): _description_

            Returns:
                _type_: _description_
            """
            if node.is_leaf: 
                #if the node is a leaf we estimate the rest of the path 
                return current_depth + self._c(node.size)
            
            
            #At each step, it compares the characteristic to the threshold and moves left or right.
            if x[node.feature] < node.threshold:
                return self._path(x, node.left, current_depth + 1)
            else:
                return self._path(x, node.right, current_depth + 1)
            
            
            def _c(self, n ):
                #Indicate the number of divisions remaining using the number of points remaining.
                if n <= 1:
                    return 0
                if n==2:
                    return 1
                H= np.log(n-1) + 0.5772156649 #Euler constant 
                return 2*H-(2*(n-1)/n )
            