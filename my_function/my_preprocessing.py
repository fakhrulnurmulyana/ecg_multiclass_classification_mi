import numpy as np
import pywt

class Denoiser:
    @staticmethod
    def dwt_denoise(data, decision_type='greater', wavelet='bior2.2', level=9):
        coeffs = pywt.wavedec(data, wavelet, level = level)
        threshold = (np.median(np.abs(coeffs[-1]))/ 0.6745) * np.sqrt(2 * np.log(len(data)))
        coeffs_thresh = [
            pywt.threshold(c, threshold, mode=decision_type) if i < len(coeffs) - 1 else c
            for i, c in enumerate(coeffs)
        ]
        denoised_signal = pywt.waverec(coeffs_thresh, wavelet)
        return denoised_signal[:len(data)]
    
    def denoise_records(self, records, decision_type='hard', wavelet='db4', level=8):
        print(f"Denoise start ...")
        print("=" * 120)
        print(f"Original shape: {records.shape}")
        records = records.reshape(-1, 5000)
        print(f"Reshaped to: {records.shape}")
        denoised = np.array([self.dwt_denoise(record, decision_type, wavelet, level) for record in records])
        denoised = denoised.reshape(-1, 5000, 1)
        print("=" * 120)
        print("Denoise completed!")
        return denoised


class Normalizer:
    def normalize_record(self, records):
        print(f"Shape before normalize: {records.shape}, dtype={records.dtype}, range=({records.min()}, {records.max()})")        
        print(f"Start normalization ...")
        print("=" * 120)

        min_val = np.min(records, axis=1, keepdims=True)
        max_val = np.max(records, axis=1, keepdims=True)

        norm = (records - min_val) / (max_val - min_val)

        print("=" * 120)
        print(f"Shape after normalization: {norm.shape}, range=({norm.min()}, {norm.max()})")
        print("Normalization completed!")
        return norm


class Segmenter:
    @staticmethod
    def sliding_window(signals, label_list, fold_list, time_size=1, sample_rate=500):
        time_size = time_size
        sample_rate = sample_rate
        step = (time_size * sample_rate) // 2
        window_size = time_size * sample_rate

        windowed_signal = []
        name_signal = []
        fold_signal = []

        for idx, record in enumerate(signals):
            record = np.asarray(record)
            signal_len = len(record)
            num_windows = (signal_len - window_size + step) // step

            # Indeks awal setiap window
            starts = np.arange(0, num_windows * step, step)
            ends = starts + window_size

            # Ambil window menggunakan slicing
            windows = np.lib.stride_tricks.sliding_window_view(record, window_size)[::step]
            windowed_signal.append(windows)

            # Buat label dan fold array sebanyak jumlah window
            label = np.asarray(label_list[idx])
            labels_windowed = np.tile(label, (windows.shape[0], 1))
            name_signal.append(labels_windowed)
            fold_signal.append(np.full((windows.shape[0],), fold_list[idx]))

        # Gabungkan semua hasil
        return (
            np.concatenate(windowed_signal),
            np.concatenate(name_signal),
            np.concatenate(fold_signal)
        )

    def segment(self, signals, label_list, fold_list):
        print(f"Segmentation start...")
        print(f"Signal shape before segmentation: {signals.shape}")
        windowed_signal, name_signal, fold_signal = self.sliding_window(signals, label_list, fold_list)
        print(f"Signal shape after segmentation: {windowed_signal.shape}")
        print("Segmentation complete!")
        return windowed_signal, name_signal, fold_signal


class Splitter:
    @staticmethod
    def split(fold_signal, x_loaded, y_loaded):
        fold_signal = np.asarray(fold_signal)
        x_loaded = np.asarray(x_loaded)
        y_loaded = np.asarray(y_loaded)

        if not (len(fold_signal) == len(x_loaded) == len(y_loaded)) :
            raise ValueError("Feature, label, and fold arrays must be the same length.")
        
        train_mask = fold_signal <= 8
        val_mask = fold_signal == 9
        test_mask = fold_signal == 10

        x_train, y_train = np.expand_dims(x_loaded[train_mask], axis=-1) , y_loaded[train_mask]
        x_val, y_val = np.expand_dims(x_loaded[val_mask], axis=-1), y_loaded[val_mask]
        x_test, y_test = np.expand_dims(x_loaded[test_mask], axis=-1), y_loaded[test_mask]

        return x_train, y_train, x_val, y_val, x_test, y_test


