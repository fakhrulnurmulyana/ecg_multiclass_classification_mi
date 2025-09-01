import matplotlib.pyplot as plt
import pickle
import sys
import os

class ProgressBar:
    def __init__(self, bar_length=50):
        self.bar_length = bar_length
        self.iteration = 0
        self.total = 1  # default to avoid division by zero

    def show_progress_bar(self, iteration, total):
        self.iteration = iteration
        self.total = total
        percent = 100 * (iteration / float(total))
        filled_length = int(self.bar_length * iteration // total)
        bar = f"\033[38;2;167;209;41m{'█' * filled_length}\033[0m{'-' * (self.bar_length - filled_length)}"
        sys.stdout.write(f'\rProgress: |{bar}| {percent:.2f}%')
        sys.stdout.flush()
        if iteration == total:
            print()

    def reset(self):
        """Reset progress to zero state."""
        self.iteration = 0
        self.total = 1
        # Optionally clear the terminal line
        sys.stdout.write('\r' + ' ' * (self.bar_length + 30) + '\r')
        sys.stdout.flush()

class Plotter:
    def __init__(self, figsize=(8, 4)):
        self.figsize = figsize

    def ploting(self, titles, plot_data, labels, eval_list, model_name):
        for title, plot_items, (x_label, y_label), eval_name in zip(list(titles), plot_data, labels, eval_list):
            plt.figure(figsize=(8, 4))
            for plot_x, x_label in plot_items:
                plt.plot(plot_x, label= x_label)
            plt.xlabel(x_label)
            plt.ylabel(y_label) 
            plt.legend()
            plt.title(title)
            plt.grid()
            plt.savefig(f"../visualization/{model_name}_{eval_name}.png", dpi=300, bbox_inches='tight')
            plt.show()

class ImportExport:
    def __init__(self, input_path, output_path = None):
        self.input_path = input_path
        self.output_path = output_path
        self.bar = ProgressBar()

    def import_data(self, fname):
        data = {}
        total_files = len(fname)

        for i, name in enumerate(fname, start=1):
            file_path = os.path.join(self.input_path, f'{name}.pkl')
            with open(file_path, 'rb') as file:
                data[name] = pickle.load(file)

            self.bar.show_progress_bar(i, total_files) 
        
        return data

    def export_data(self, fname_output):
        total_files = len(fname_output)

        for i, (file_name, content) in enumerate(fname_output):
            file_path = os.path.join(self.output_path, f"{file_name}.pkl")
            with open(file_path, 'wb') as file:
                pickle.dump(content, file)
            
            self.bar.show_progress_bar(i + 1, total_files)