import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class StandardScaler(TransformerMixin, BaseEstimator):
    ''' Custom standard scaler. Scales matrix over specific set of axis
        Asumes numpy arrays as input data.
        Attributes:
            mean_:             mean of the data
            scale_:            scale of the data
            axis_:             axis to scale over
        Methods:
            fit:               calculates mean and scale of the data
            transform:         scales the data
            fit_transform:     fit and transform data
            inverse_transform: inverse transform data
    '''

    def __init__(self, axis=0):
        ''' Initializes the class
            Args:
                axis: axis to scale over
        '''
        self.axis_ = axis
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y=None):
        ''' Calculates mean and scale of the data
            Args:
                X: data to fit
                y: not used
            Returns:
                self
        '''
        # Calculates mean and scale over specified axes
        self.mean_ = np.mean(X, axis=self.axis_)#, keepdims=True)
        self.scale_ = np.std(X, axis=self.axis_)#, keepdims=True)

        # Adds dimensions to mean and scale if axis
        self.mean_ = np.expand_dims(self.mean_, axis=self.axis_)
        self.scale_ = np.expand_dims(self.scale_, axis=self.axis_)

        return self

    def transform(self, X, y=None, use_mean=True):
        ''' Scales the data
            Args:
                X: data to transform
                y: not used
            Returns:
                scaled data
        '''
        # Scales data
        if use_mean:
            return (X - self.mean_) / self.scale_
        else:
            return X / self.scale_ 
    
    def fit_transform(self, X, y=None):
        ''' Fit and transform data
            Args:
                X: data to fit and transform
                y: not used
            Returns:
                scaled data
        '''
        # Fit and transform data
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X, y=None, use_mean=True):
        ''' Inverse transform data
            Args:
                X: data to inverse transform
                y: not used
                use_mean: whether to use mean or not
            Returns:
                inverse transformed data
        '''
        if use_mean:
            return X * self.scale_ + self.mean_
        else:
            return X * self.scale_
