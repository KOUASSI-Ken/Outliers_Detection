class IsolationTreeNode:
        
        def __init__(self):
            """this function represent 
            a node and his features in an isolationTree
            
            """
            self.left=None
            self.right= None
            self.feature= None
            self.threshold= None
            self.size = 0
            self.is_leaf= False