import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix

# class BinaryClassificationMetrics(tf.keras.metrics.Metric):
#     def __init__(self, name="binary_metrics", **kwargs):
#         super().__init__(name=name, **kwargs)
#         self.tp = self.add_weight(name="tp", initializer="zeros")
#         self.fp = self.add_weight(name="fp", initializer="zeros")
#         self.fn = self.add_weight(name="fn", initializer="zeros")
#         self.tn = self.add_weight(name="tn", initializer="zeros")

#     def update_state(self, y_true, y_pred, sample_weight=None):
#         y_pred = tf.cast(tf.round(y_pred), tf.float32)
#         y_true = tf.cast(y_true, tf.float32)

#         self.tp.assign_add(tf.reduce_sum(y_true * y_pred))
#         self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
#         self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))
#         self.tn.assign_add(tf.reduce_sum((1-y_true) * (1-y_pred)))

#     def result(self):
#         precision = tf.math.divide_no_nan(self.tp, self.tp + self.fp)
#         recall = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
#         f1_score = tf.math.divide_no_nan( 2 * (precision * recall), (precision + recall))
    
#         return {
#             "TP" : self.tp,
#             "FP" : self.fp,
#             "FN" : self.fn,
#             "TN" : self.tn, 
#             "precision" : precision,
#             "recall": recall,
#             "f1_score" : f1_score,
#         }

#     def reset_state(self):
#         for var in [self.tp, self.fp, self.fn, self.tn]:
#             var.assign(0)

# class MulticlassClassificationMetrics(tf.keras.metrics.Metric):
#     def __init__(self, name="precision_recall", **kwargs):
#         super(MulticlassClassificationMetrics, self).__init__(name=name, **kwargs)
#         self.tp = self.add_weight(name="tp", initializer="zeros")
#         self.fp = self.add_weight(name="fp", initializer="zeros")
#         self.fn = self.add_weight(name="fn", initializer="zeros")
#         self.tn = self.add_weight(name="tn", initializer="zeros")

#     def update_state(self, y_true, y_pred, sample_weight=None):
#         y_pred = tf.cast(tf.round(y_pred), tf.float32)
#         y_true = tf.cast(y_true, tf.float32)
#         self.tp.assign_add(tf.reduce_sum(y_true * y_pred))
#         self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
#         self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))
#         self.tn.assign_add(tf.reduce_sum((1-y_true) * (1-y_pred)))

#     def result(self):
#         accuracy = tf.math.divide_no_nan(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn)
#         precision = tf.math.divide_no_nan(self.tp, self.tp + self.fp)
#         recall = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
#         f1_score = tf.math.divide_no_nan( 2 * (precision * recall), (precision + recall))
#         return {
#             "TP" : self.tp,
#             "FP" : self.fp,
#             "FN" : self.fn,
#             "TN" : self.tn,
#             "precision" : precision,
#             "recall": recall,
#             "f1_score" : f1_score,
#         }

#     def reset_state(self):
#         for var in [self.tp, self.fp, self.fn, self.tn]:
#             var.assign(0)

# class MultilabelClassificationMetrics(tf.keras.metrics.Metric):
#     def __init__(self, name="multilabel_metrics", **kwargs):
#         super().__init__(name=name, **kwargs)
#         self.tp = self.add_weight(name="tp", initializer="zeros")
#         self.fp = self.add_weight(name="fp", initializer="zeros")
#         self.fn = self.add_weight(name="fn", initializer="zeros")
#         self.tn = self.add_weight(name="tn", initializer="zeros")

#     def update_state(self, y_true, y_pred, sample_weight=None):
#         y_pred = tf.cast(tf.round(y_pred), tf.float32)
#         y_true = tf.cast(y_true, tf.float32)

#         self.tp.assign_add(tf.reduce_sum(y_true * y_pred))
#         self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
#         self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))
#         self.tn.assign_add(tf.reduce_sum((1-y_true) * (1-y_pred)))

#     def result(self):
#         precision = tf.math.divide_no_nan(self.tp, self.tp + self.fp)
#         recall = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
#         f1_score = tf.math.divide_no_nan( 2 * (precision * recall), (precision + recall))
#         return {
#             "TP" : self.tp,
#             "FP" : self.fp,
#             "FN" : self.fn,
#             "TN" : self.tn, 
#             "precision" : precision,
#             "recall": recall,
#             "f1_score" : f1_score,
#         }

#     def reset_state(self):
#         for var in [self.tp, self.fp, self.fn, self.tn]:
#             var.assign(0)

class TruePositives(tf.keras.metrics.Metric):
    def __init__(self, name='true_positives', **kwargs):
        super(TruePositives, self).__init__(name=name, **kwargs)
        self.tp = self.add_weight(name='tp', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.round(tf.cast(y_pred, tf.float32))
        y_true = tf.cast(y_true, tf.float32)
        values = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, 1), tf.equal(y_pred, 1)), tf.float32))
        self.tp.assign_add(values)

    def result(self):
        return self.tp

    def reset_state(self):
        self.tp.assign(0.0)


class FalsePositives(tf.keras.metrics.Metric):
    def __init__(self, name='false_positives', **kwargs):
        super(FalsePositives, self).__init__(name=name, **kwargs)
        self.fp = self.add_weight(name='fp', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.round(tf.cast(y_pred, tf.float32))
        y_true = tf.cast(y_true, tf.float32)
        values = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, 0), tf.equal(y_pred, 1)), tf.float32))
        self.fp.assign_add(values)

    def result(self):
        return self.fp

    def reset_state(self):
        self.fp.assign(0.0)


class FalseNegatives(tf.keras.metrics.Metric):
    def __init__(self, name='false_negatives', **kwargs):
        super(FalseNegatives, self).__init__(name=name, **kwargs)
        self.fn = self.add_weight(name='fn', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.round(tf.cast(y_pred, tf.float32))
        y_true = tf.cast(y_true, tf.float32)
        values = tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(y_true, 1), tf.equal(y_pred, 0)), tf.float32))
        self.fn.assign_add(values)

    def result(self):
        return self.fn

    def reset_state(self):
        self.fn.assign(0.0)


class Precision(tf.keras.metrics.Metric):
    def __init__(self, name='precision', **kwargs):
        super(Precision, self).__init__(name=name, **kwargs)
        self.tp = TruePositives()
        self.fp = FalsePositives()

    def update_state(self, y_true, y_pred, sample_weight=None):
        self.tp.update_state(y_true, y_pred)
        self.fp.update_state(y_true, y_pred)

    def result(self):
        tp = self.tp.result()
        fp = self.fp.result()
        return tf.math.divide_no_nan(tp, tp + fp)

    def reset_state(self):
        self.tp.reset_states()
        self.fp.reset_states()


class Recall(tf.keras.metrics.Metric):
    def __init__(self, name='recall', **kwargs):
        super(Recall, self).__init__(name=name, **kwargs)
        self.tp = TruePositives()
        self.fn = FalseNegatives()

    def update_state(self, y_true, y_pred, sample_weight=None):
        self.tp.update_state(y_true, y_pred)
        self.fn.update_state(y_true, y_pred)

    def result(self):
        tp = self.tp.result()
        fn = self.fn.result()
        return tf.math.divide_no_nan(tp, tp + fn)

    def reset_state(self):
        self.tp.reset_states()
        self.fn.reset_states()


class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1_score', **kwargs):
        super(F1Score, self).__init__(name=name, **kwargs)
        self.precision = Precision()
        self.recall = Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision.update_state(y_true, y_pred)
        self.recall.update_state(y_true, y_pred)

    def result(self):
        p = self.precision.result()
        r = self.recall.result()
        return tf.math.divide_no_nan(2 * p * r, p + r)

    def reset_state(self):
        self.precision.reset_states()
        self.recall.reset_states()

class ConfusionMatrix:
    def __init__(self, label_list: list, y_real, y_predict, model_name: str):
        self.label_list = label_list
        self.y_real = y_real
        self.y_predict = y_predict
        self.model_name = model_name

    def visual(self, label_type: str = "non_multilabel"):
        if label_type not in {"non_multilabel", "multilabel"}:
            raise ValueError("label_type must be either 'non_multilabel' or 'multilabel'")

        if label_type == "non_multilabel":
            self._visual_non_multilabel()
        else:
            self._visual_multilabel()

        plt.savefig(f"../visualization/{self.model_name}_confusion_matrix.png",
                    dpi=300, bbox_inches='tight')
                    
        plt.show()

    def _visual_non_multilabel(self):
        y_true = np.argmax(self.y_real, axis=1)
        y_pred = np.argmax(self.y_predict, axis=1)

        cm = confusion_matrix(y_true, y_pred, labels=range(len(self.label_list)))

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=self.label_list,
                    yticklabels=self.label_list,
                    vmin=0, vmax=cm.max())

        plt.xlabel("Predicted Labels")
        plt.ylabel("True Labels")
        plt.title("Confusion Matrix")

    def _visual_multilabel(self, threshold: float = 0.5):
        y_true = (self.y_real >= threshold).astype(int)
        y_pred = (self.y_predict >= threshold).astype(int)
        
        cm = multilabel_confusion_matrix(y_true, y_pred)

        fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(20, 10))
        axes = axes.flatten()

        for i, ax in enumerate(axes):
            sns.heatmap(cm[i], annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Pred 0", "Pred 1"],
                        yticklabels=["True 0", "True 1"],
                        ax=ax)
            ax.set_title(f'Label: {self.label_list[i]}')
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

        plt.tight_layout()
            

        