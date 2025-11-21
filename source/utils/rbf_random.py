''' Implements a tensorflow keras custom Layer for Radial Basis Function '''
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras import backend as K
import numpy as np

class RBFLayer(Layer):
    ''' Implements a tensorflow keras custom Layer for Radial Basis Function '''
    def __init__(self, output_dim,
                 sigma_max=1,
                 sigma_min=0.1,
                 sigma_init=0.1,
                 rbf_centers=None,
                 rbf_width=None,
                 rbf_norm=None,
                 **kwargs):
        '''
        Initializes the RBFLayer.
        :param output_dim: The number of output dimensions of the layer.
        :param sigma_max: The maximum value of sigma.
        :param sigma_min: The minimum value of sigma.
        :param sigma_init: The initial value of sigma.
        :param rbf_centers: The centers of the RBF.
        :param rbf_width: The width of the RBF.
        :param rbf_norm: The norm of the RBF.
        :param kwargs: Any additional keyword arguments.
        '''
        self.output_dim = output_dim
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.sigma_init = sigma_init
        self.rbf_centers = rbf_centers
        self.rbf_width = rbf_width
        self.rbf_norm = rbf_norm
        super(RBFLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        '''
        Builds the RBFLayer.
        :param input_shape: The input shape of the layer.
        '''
        super(RBFLayer, self).build(input_shape)
        self.sigma = self.add_weight(name='sigma',
                                     shape=(1,),
                                     initializer=tf.keras.initializers.Constant(self.sigma_init),
                                     trainable=True)
        self.rbf_centers = self.add_weight(name='rbf_centers',
                                           shape=(self.output_dim, self.output_dim),
                                           initializer=tf.keras.initializers.Constant(self.rbf_centers),
                                           trainable=False)
        self.rbf_width = self.add_weight(name='rbf_width',
                                         shape=(self.output_dim,),
                                         initializer=tf.keras.initializers.Constant(self.rbf_width),
                                         trainable=False)
        self.rbf_norm = self.add_weight(name='rbf_norm',
                                        shape=(self.output_dim,),
                                        initializer=tf.keras.initializers.Constant(self.rbf_norm),
                                        trainable=False)
    
    def call(self, inputs):
        '''
        Computes the output of the RBFLayer.
        :param inputs: The input to the layer.
        :return: The output of the layer.
        '''
        # Compute the distance between the input and the centers
        diff = inputs - self.rbf_centers
        # Compute the norm of the distance
        norm = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=1))
        # Compute the sigma
        sigma = tf.maximum(self.sigma_min, tf.minimum(self.sigma_max, self.sigma))
        # Compute the output
        output = tf.exp(-1 * tf.square(norm / sigma))
        # Normalize the output
        output = output / tf.reduce_sum(output, axis=0)
        return output
    
    def compute_output_shape(self, input_shape):
        '''
        Computes the output shape of the RBFLayer.
        :param input_shape: The input shape.
        :return: The output shape.
        '''
        return (input_shape[0], self.output_dim)