"""
   The contents of this file include 
   functions for detecting and managing outliers.
"""

import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import math


#-------DETECTION OF OUTLIERS------

"""About detection of outliers  in univariate three methods are used : 
    - Detection with IQR
    - Z-Score 
    
"""

class Detection_outliers_univariate:
    def __init__(self , dataframe):
        self.dataframe = dataframe
        
    def separation_by_type(self) :
        """
        This fonction separe the dataframe into
        numeric column and  and object column

        """
        return self.dataframe.select_dtypes(include=np.number), self.dataframe.select_dtypes(include="O")
         
        
    def vizualisation_outliers( self , color="blue", whis=1.5, size=(20,15)):
        """with this function we vizualize the boxplots of the data 

        Args:
            color (str): Color of the boxplot. Defaults to "blue".
            whis (float): Whisker length multiplier. Defaults to 1.5.
            size (tuple): Figure size. Defaults to (20, 15)
        """
        numeric_df = self.separation_by_type()[0]   # Returning numeric columns
        num_cols = len(numeric_df.columns)
        num_rows = math.ceil(num_cols / 2)          # Rounded number of rows needed
        
        fig, axes = plt.subplots(num_rows, 2, figsize=size)
        axes = axes.flatten()  # Flatten to iterate easily even if grid has empty slots
 
        for indice, column in enumerate(numeric_df.columns):
            axes[indice].boxplot(
                numeric_df[column].dropna(),    # Pass the column values directly
                whis=whis,
                patch_artist=True,
                boxprops=dict(facecolor=color)
            )
            axes[indice].set_title(f"Boxplot of {column}")
            axes[indice].set_ylabel("Values")
 
        # Hide unused subplots if num_cols is odd
        for j in range(num_cols, len(axes)):
            axes[j].set_visible(False)
 
        plt.tight_layout()
        plt.show()
        
    
    
    def IQR_method(self , limite_outliers=1.5) :
        """Finds outliers using the Interquartile Range (IQR) method.
        A value is an outlier if it is below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
 
        Args:
            limite_outliers (float): IQR multiplier. Defaults to 1.5.
 
        Returns:
            dict: Column name → DataFrame of outlier rows
        """
        outliers_dict= {} #store outliers for different columns
        for column in self.separation_by_type()[0].columns:
            Q1, Q3= np.nanpercentile(self.dataframe[column],(25,75))
            IQR = Q3-Q1
            lower = Q1 - limite_outliers * IQR
            upper = Q3 - limite_outliers * IQR
            df_outliers = self.dataframe[(self.dataframe[column] < lower) | (self.dataframe[column] > upper)]
        """If a value in the dataset is below the lower limit  or above 
           the  upper limit,  it is considerate as an  outliers 
        """
        if not df_outliers.empty:
                outliers_dict[column] = df_outliers
                print(
                    f"The outliers in this dataset for the column '{column}' are: "
                    f"{outliers_dict[column].shape[0]}"
                )
 
        return outliers_dict
    
    def Z_score_method(self):
        """Identifies outliers using the Z-Score method.
        A point is an outlier if its Z-score is above 3 or below -3.
        """
        outliers_z_score = {}
 
        for column in self.separation_by_type()[0].columns:
                col_values = self.dataframe[column].dropna()
 
                mean = sum(col_values) / len(col_values)
                var = sum((x - mean) ** 2 for x in col_values) / len(col_values)
                std = var ** 0.5
 
                if std == 0:
                    continue  # Avoid division by zero if all values are identical
 
            # Compute Z-score for each value in the column
                z_scores = [(x - mean) / std for x in col_values]
                z_scores = np.array(z_scores)
 
            # A point is an outlier if its absolute Z-score exceeds 3
                outlier_mask = np.abs(z_scores) > 3
                df_outliers = self.dataframe.loc[col_values.index[outlier_mask]]
 
                if not df_outliers.empty:
                    outliers_z_score[column] = df_outliers
                print(
                    f"The outliers in this dataset for the column '{column}' are: "
                    f"{outliers_z_score[column].shape[0]}"
                )
                return outliers_z_score
    
    def outliers_detection  (self, limite_outliers = 1.5 , method="iqr"):
        """This function detects outliers by calling z_score or iqr function

        Args:
            limite_outliers (float, optional):  Multiplier used by IQR. Defaults to 1.5.
            method (str, optional): z_score or iqr . Defaults to "iqr".
            
        """
        
        if method =="iqr":
            return self.IQR_method(limite_outliers)
        elif method == "z_score":
            return self.Z_score_method()
        else:
            raise ValueError("Invalid method . The available methods  for univariate outliers  are iqr and z_score method")
            
        