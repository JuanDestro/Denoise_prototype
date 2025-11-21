''' Contains custom metrics to be used in general experimentation'''
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K


def custom_mse(y_true, y_pred):
    ''' Defines custom MSE loss that separates y from inverse matrices and calculates the loss 
        Args:
            - y_true: ground truth
            - y_pred: predicted values
        Returns:
            - loss: loss value
    '''

    # Separates y from inverse matrices
    y_true = tf.slice(y_true, [0,0], [-1,int(y_true.shape[1]/3)])
    # Calculates the loss
    return tf.keras.losses.MeanSquaredError()(y_true, y_pred)

def custom_mae(y_true, y_pred):
    ''' Defines custom MAE loss that separates y from inverse matrices and calculates the loss
        Args:
            - y_true: ground truth
            - y_pred: predicted values
        Returns:
            - loss: loss value
    '''
    # Separates y from inverse matrices
    y_true = tf.slice(y_true, [0,0], [-1,int(y_true.shape[1]/3)])
    # Calculates the loss
    return tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)

# Custom metric. Calculates MAE after inverse scalation
def mae_inv_scaled(y_true, y_pred):
    ''' Defines custom MAE after inverse scalation. Scalers are included in Y
        Args:
            - y_true: ground truth
            - y_pred: predicted values
        Returns:
            - loss: loss value
    '''
    # Separates y from inverse matrices
    y_true, offset_matrix_y, scale_matrix_y = tf.split(y_true, 3, axis=1)
    # Inverse scale y_pred and y_true 
    y_pred = tf.multiply(y_pred, scale_matrix_y)
    #y_pred = tf.add(y_pred, offset_matrix_y)
    y_true = tf.multiply(y_true, scale_matrix_y)
    #y_true = tf.add(y_true, offset_matrix_y)

    # Calculates MAE
    return (K.mean(K.abs(y_pred - y_true), axis=-1))

# Custom metric. Calculates MSE after inverse scalation
def mse_inv_scaled(y_true, y_pred):
    ''' Defines custom MSE after inverse scalation. Scalers are included in Y
        Args:
            - y_true: ground truth
            - y_pred: predicted values
        Returns:
            - loss: loss value
    '''
    # Separates y from inverse matrices
    y_true, offset_matrix_y, scale_matrix_y = tf.split(y_true, 3, axis=1)
    # Inverse scale y_pred and y_true 
    y_pred = tf.multiply(y_pred, scale_matrix_y)
    #y_pred = tf.add(y_pred, offset_matrix_y)
    y_true = tf.multiply(y_true, scale_matrix_y)
    #y_true = tf.add(y_true, offset_matrix_y)

    # Calculates RMSE
    return K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))
