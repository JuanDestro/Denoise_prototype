from keras.layers import Layer
from keras import backend as K

class RBFLayer(Layer):
    ''' Implements Radial Basis Functions as feature generators
        Attributes:
            - units: number of centers in the RBF
        Methods:
            - __init__: Initializes the layer. Takes the number of units and the gamma value as input.
            - build: builds the layer by initializing its parameters 
            - call: computes the output of the layer
            - compute_output_shape: computes the output shape of the layer
    '''
    
    def __init__(self, units, weight_regularizer = None, **kwargs):
        ''' Initializes the layer. Takes the number of units and the gamma value as input.
            Args:
                - units: number of centers in the RBF
        '''
        # Initializes super class
        super(RBFLayer, self).__init__(**kwargs)
        # Initializes custom attributes
        self.units = units
        self.weight_regularizer = weight_regularizer

    def build(self, input_shape):
        ''' Initializes the parameters of the layer: mu
            Args:
                - input_shape: shape of the input
        '''
        # Initializes rbf_centers
        self.rbf_centers = self.add_weight( name='rbf_centers',
                                            shape=(input_shape[1], self.units),
                                            initializer='uniform',
                                            trainable=True)
        # Initializes rbf_weights
        self.rbf_weights = self.add_weight( name='rbf_weights',
                                            regularizer=self.weight_regularizer,
                                            shape=(input_shape[1], self.units),
                                            initializer='uniform',
                                            trainable=True)
        # Builds the layer
        super(RBFLayer, self).build(input_shape)

    def call(self, inputs):
        ''' Computes the output of the layer
            Args:
                - inputs: input to the layer
            Returns:
                - res: output of the layer
        '''
        # Calculates the difference between the input and the centers
        #diff = K.expand_dims(inputs) - self.mu
        # Calculates the squared difference between the input and the centers
        #l2 = K.sum(diff*diff, axis=1)
        # Calculates the output
        #res = K.exp(-1 * self.gamma * l2)
        return K.exp(-1*K.sum(K.square(self.rbf_weights*(K.expand_dims(inputs) - self.rbf_centers)), axis=1))

    def compute_output_shape(self, input_shape):
        ''' Computes the output shape of the layer
            Args:
                - input_shape: shape of the input
            Returns:
                - output shape of the layer
        '''
        return (input_shape[0], self.units)