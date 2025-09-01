import numpy as np
from dataclasses import dataclass
from tensorflow.keras import models
from tensorflow.keras.layers import (Input, Dense, Conv1D, LSTM, Bidirectional,
                                     MaxPooling1D, BatchNormalization, Flatten)

@dataclass
class BuildConfiguration:
        # Input output configuration
        input_shape : tuple 
        output_shape : tuple
        output_activation : str = 'softmax'

        # LSTM configuration
        units : int = 64

        # CNN 1D configuration
        filters_count: int = 32
        kernel_size: int = 32
        activation : str ='relu'
        padding    : str ='same'
        pool_size  : int = 2 
        include_maxpool: bool = True

class BuildModel:
    def __init__(self, build_conf : BuildConfiguration):
        self.build_conf = build_conf
        self.model_category = ['cnn', 'lstm', 'bilstm']
        self.model = None  

    def add_cnn_layers(self, cnn_layers: int, include_maxpool: bool = True):
        print("=" * 100)

        cond = False

        for layer_idx in range(cnn_layers):
            self.model.add(Conv1D(filters=self.build_conf.filters_count, 
                                kernel_size=self.build_conf.kernel_size, 
                                activation=self.build_conf.activation, 
                                padding=self.build_conf.padding))
            # self.model.add(BatchNormalization())

            if not include_maxpool:
                continue
            
            current_shape = self.model.output_shape  
            current_timesteps = current_shape[1]

            if current_timesteps is None:
                self.model.add(MaxPooling1D(pool_size=self.build_conf.pool_size))
            elif current_timesteps >= self.build_conf.pool_size:
                self.model.add(MaxPooling1D(pool_size=self.build_conf.pool_size))
            else:
                print(f"[INFO] Skipping MaxPooling1D at CNN layer {layer_idx+1} (timesteps={current_timesteps})")
                cond = True

        if cond == True:
            print("=" * 100)

    def add_lstm_layers(self, lstm_layers: int, lstm_type: str = 'lstm_before_dense'): 
        for i in range(lstm_layers):
            if lstm_type == 'lstm_before_dense':
                return_seq = i < (lstm_layers - 1)
            else:
                return_req = False
            self.model.add(LSTM(self.build_conf.units, return_sequences=return_seq, ))
            
    def add_bilstm_layers(self, bilstm_layers: int, lstm_type: str = 'lstm_before_dense'):
        for i in range(bilstm_layers):
            if lstm_type == 'lstm_before_dense':
                return_seq = i < (bilstm_layers - 1)
            else:
                return_req = False
            self.model.add(Bidirectional(LSTM(self.build_conf.units, return_sequences=return_seq, )))

    def build_model(self, model_comp : dict, cnn_type: str = 'cnn_not_before_dense', lstm_type: str = 'lstm_before_dense', ):
        self.model = models.Sequential()
        input_shape = self.build_conf.input_shape
        self.model.add(Input(shape=input_shape))
        
        for key in model_comp.keys():
            if key not in self.model_category:
                raise ValueError(f'Model type "{key}" not recognized. Choose from {self.model_category}')
        if cnn_type not in ['cnn_before_dense', 'cnn_not_before_dense']:
            raise ValueError(f'Model type "{cnn_type}" not recognized. Choose from ["cnn_before_dense", "cnn_not_before_dense"]')
        if lstm_type not in ['lstm_before_dense', 'lstm_not_before_dense', ]:
            raise ValueError(f'Model type "{lstm_type}" not recognized. Choose from ["lstm_before_dense", "lstm_not_before_dense", ]')

        print(f'Building model with :') 
        for key, value in model_comp.items():
            print(f'- {value} {key} layers')

        for key, value in model_comp.items():
            if key == 'cnn':
                self.add_cnn_layers(value, include_maxpool = self.build_conf.include_maxpool)
            elif key == 'lstm':
                self.add_lstm_layers(value, lstm_type = lstm_type)
            elif key == 'bilstm':
                self.add_bilstm_layers(value)

        if cnn_type == 'cnn_before_dense':
            self.model.add(Flatten())

        output_dim = np.prod(self.build_conf.output_shape)
        self.model.add(Dense(output_dim, activation= self.build_conf.output_activation))

        return self.model