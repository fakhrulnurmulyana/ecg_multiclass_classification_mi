import time
import os
import json
import pandas as pd
import tensorflow as tf
from my_addon import Plotter
from datetime import datetime
from dataclasses import dataclass
from tensorflow.keras import callbacks
from my_confusion_matrix import TruePositives, FalsePositives, FalseNegatives, Precision, Recall, F1Score
from tensorflow.keras.optimizers import Adam, SGD, RMSprop


@dataclass
class TrainConfiguration:
    # Input and output 
    input_data: dict
    # Model hyperparameters
    epochs : int = 1000
    batch_size : int = 32
    # Optimizer settings
    optimizer_name : str = 'adam'
    learning_rate : float = 0.001
    # Loss settings
    loss_name : str = 'categorical_crossentropy'

@dataclass
class CallbackConfiguration:
    # Reducer learning rate settings
    rlr_monitor : str ='val_loss'
    rlr_factor : float = 0.1
    rlr_patience : int = 15
    rlr_verbose : int = 1
    rlr_min_lr : float =1e-10
    # Early stopper settings
    es_monitor : str = 'val_accuracy'
    es_patience : int = 50
    es_verbose : int  = 1
    es_min_delta : float = 1e-4
    es_restore_best_weights : bool = True  

    ckpt_filepath: str = 'checkpoint/best_model_checkpoint.keras'   
    history_filename : str  = 'training_history.xlsx'

    include_reducer : bool = True
    include_early_stop : bool = True
    include_model_ckpt : bool = True

def simpan_hasil_evaluasi(file_name, evaluasi, no_model):
    metrics_name = ['loss', 'accuracy', 'TP', 'FP', 'FN', 'precision', 'recall', 'f1_score']
    hasil_evaluasi = dict(zip(metrics_name, evaluasi))

    hasil_evaluasi['Tanggal'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    hasil_evaluasi['Model'] = f'model{no_model}'

    # Pastikan folder 'evaluate' ada
    folder_path = os.path.join(os.getcwd(), 'evaluate')
    os.makedirs(folder_path, exist_ok=True)

    file_path = os.path.join(folder_path, file_name)

    try:
        # Membaca file Excel jika sudah ada
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        # Jika file belum ada, buat DataFrame dengan header baru
        df = pd.DataFrame(columns=['Tanggal', 'Model'] + metrics_name)
    
    # Menambahkan hasil baru ke DataFrame
    df = pd.concat([df, pd.DataFrame([hasil_evaluasi])], ignore_index=True)

    # Menyimpan ke file Excel (di path yang konsisten)
    df.to_csv(file_path, index=False)

    # Log info
    print(f"Hasil evaluasi model {no_model} berhasil disimpan ke {file_path}")

class MyOptimizer:
    @staticmethod
    def get_optimizer(conf : TrainConfiguration):
        name = conf.optimizer_name.lower()
        lr = conf.learning_rate
        if name == 'sgd':
            return SGD(learning_rate=lr,)
        elif name == 'adam':
            return Adam(learning_rate=lr,)
        elif name == 'rmsprop':
            return RMSprop(learning_rate=lr,)
        else:
            raise ValueError(f"Unsupported optimizer: {conf.optimizer_name}")


class BatchMetricsLogger(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.batch_metrics = []  # Ini yang penting

    def on_test_batch_end(self, batch, logs=None):
        logs = logs or {}
        self.batch_metrics.append(logs)
        print(f"Batch {batch}: ", {k: round(v, 4) for k, v in logs.items()})
        
class TrainModel:
    def __init__(self, train_conf : TrainConfiguration, nama_file_eval : str = "", callback_conf :CallbackConfiguration = None, ):
        if callback_conf is None:
            callback_conf = CallbackConfiguration()
        self.c_conf = callback_conf
        self.t_conf = train_conf
        self.f_eval = nama_file_eval
    
    def get_callbacks(self, ):
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor=self.c_conf.rlr_monitor,
            factor=self.c_conf.rlr_factor,
            patience=self.c_conf.rlr_patience,
            verbose=self.c_conf.rlr_verbose,
            min_lr=self.c_conf.rlr_min_lr
        )

        early_stop = callbacks.EarlyStopping(
            monitor=self.c_conf.es_monitor,
            patience=self.c_conf.es_patience,
            verbose=self.c_conf.es_verbose,
            min_delta=self.c_conf.es_min_delta,
            restore_best_weights=self.c_conf.es_restore_best_weights
        )

        model_ckpt = callbacks.ModelCheckpoint(
            filepath= self.c_conf.ckpt_filepath,
            monitor=self.c_conf.es_monitor,
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )

        callbacks_list = []

        if self.c_conf.include_reducer:
            callbacks_list.append(reduce_lr)
        if self.c_conf.include_early_stop:
            callbacks_list.append(early_stop)
        if self.c_conf.include_model_ckpt:
            callbacks_list.append(model_ckpt)

        return callbacks_list
    
    def train_model_function(self, model, model_name : str, label_mode = 'multiclass'):
        callback_add = BatchMetricsLogger()
        plotter = Plotter()
        
        optimizer = MyOptimizer.get_optimizer(self.t_conf)
        callbacks_list = self.get_callbacks()

        # if label_mode == 'binary':
        #     eval_met = BinaryClassificationMetrics()
        # elif label_mode == 'multiclass':
        #     eval_met = MulticlassClassificationMetrics()
        # elif label_mode == 'multilabel':
        #     eval_met = MultilabelClassificationMetrics()

        loss = self.t_conf.loss_name
        
        model.compile(
                loss = loss,
                optimizer = optimizer,
                metrics=['accuracy',
                         TruePositives(),
                         FalsePositives(),
                         FalseNegatives(),
                         Precision(),
                         Recall(),
                         F1Score()])
        
        model.summary()
        print("=" * 100)
        
        start_time = time.time()
        history = model.fit(self.t_conf.input_data['x_train'],
                            self.t_conf.input_data['y_train'],
                            validation_data=(
                                self.t_conf.input_data['x_val'], 
                                self.t_conf.input_data['y_val'],),
                            epochs= self.t_conf.epochs,
                            batch_size= self.t_conf.batch_size,
                            callbacks=callbacks_list
                            ) 
        
        print("=" * 100)
        end_time = time.time()
        training_time = end_time - start_time

        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        seconds = int(training_time % 60)

        print(f"Training time: {hours}h {minutes}m {seconds}s")
        print("=" * 100)
        history2 = history.history
        df = pd.DataFrame(history2)
        df.to_excel('history/' + self.c_conf.history_filename, index_label='epoch')
        
        eval_list = ['accuracy', 'loss', 'precision', 'recall', 'f1_score']
        plotter.ploting(titles = [ f"{eval} history {model_name}" for eval in eval_list], 
                        plot_data = [ ((history2[f'{eval}'], f'{eval}'), (history2[f'val_{eval}'], f'Validation {eval}' ))
                                      for eval in eval_list], 
                        labels = [('Epoch', f'{eval}')
                                   for eval in eval_list],
                        eval_list = eval_list,
                        model_name = model_name)
        
        print(f"History saved to {self.c_conf.history_filename}")

        print("=" * 100)

        model_evaluate = model.evaluate(self.t_conf.input_data['x_test'], 
                                        self.t_conf.input_data['y_test'], 
                                        callbacks=[callback_add], 
                                        verbose=2)

        result = {f'batch{i+1}': batch for i, batch in enumerate(callback_add.batch_metrics)}

        with open(f'evaluate/eval_by_batch{model_name}.json', 'w') as f:
            json.dump(result, f, indent=4)

        simpan_hasil_evaluasi(file_name = self.f_eval, 
                              evaluasi = model_evaluate, 
                              no_model = model_name, )
        print("=" * 100)

        return model