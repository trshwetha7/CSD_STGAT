""" Visualize prediction results
author: Chris Liu
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d.axes3d as p3
from matplotlib.animation import FuncAnimation

N_EEG = 340  # number of EEG sensors
N_Scalp = 33254  # number of nodes in scalp model


class VisualizerCSD(object):
    def __init__(self, path='./Data/plotting/'):
        x_pial, y_pial, z_pial, sulci, faces, sensors = read_files(path)
        self.faces = faces
        self.pial = np.concatenate(
            (np.expand_dims(
                x_pial, 1), np.expand_dims(
                y_pial, 1), np.expand_dims(
                z_pial, 1)), axis=1)  # pia is the innermost layer of meninges
        self.sulci = sulci  # sulci is the grooves in brain
        self.sensors = sensors
        self.cmap = mpl.cm.get_cmap('Reds')  # color map

    def render_sensor_data(self, x, y=None):
        """Can either use 2 inputs and render together, or render one.
        Args:
            x: N_EEG x * matrix, values are in [0,1] range. The prediction.
            y: N_EEG x * matrix, values are in [0,1] range. The target. (Optional)
        """
        if y is not None:
            assert x.shape[1] == y.shape[1]
        assert x.shape[0] == N_EEG

        if y is not None:
            fig = plt.figure()
            ax1 = fig.add_subplot(1, 2, 1, projection='3d')
            ax1.set_title('Prediction')
            ax2 = fig.add_subplot(1, 2, 2, projection='3d')
            ax2.set_title('Target')

            _, line1, _ = self.init_sensor_plot(x, ax1, fig)
            _, line2, _ = self.init_sensor_plot(y, ax2, fig)
            anim = FuncAnimation(fig, anime_func, frames=np.arange(
                x.shape[1]), repeat=True, fargs=([x, y], [line1, line2], [ax1, ax2]), interval=10)
        else:
            fig, line, ax = self.init_sensor_plot(x)
            anim = FuncAnimation(
                fig, anime_func, frames=np.arange(
                    x.shape[1]), repeat=True, fargs=(
                    [x], [line], [ax]), interval=10)
        plt.show()

    def init_sensor_plot(self, x, ax=None, fig=None):
        if ax is None and fig is None:
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1, projection='3d')
        ax.axis('off')
        line = ax.scatter(self.sensors[:, 0],
                          self.sensors[:, 1],
                          self.sensors[:, 2],
                          c=x[:, 0],
                          cmap=self.cmap,
                          marker='.',
                          s=20)
        return fig, line, ax


def anime_func(frame, data, line, ax):
    for i in range(len(data)):
        cmap = line[i].get_cmap()
        D = data[i][:, frame]
        rgba = cmap(D)

        # Bad practice. Don't do this!
        line[i]._edgecolor3d = rgba
        line[i]._facecolor3d = rgba
        line[i].stale = True


def read_files(path):
    x_pial = np.genfromtxt(path + 'pials_vertices_x.csvl', delimiter=',')
    y_pial = np.genfromtxt(path + 'pials_vertices_y.csvl', delimiter=',')
    z_pial = np.genfromtxt(path + 'pials_vertices_z.csvl', delimiter=',')
    sulci = np.genfromtxt(path + 'pials_sulci.csvl', delimiter=',')
    faces = np.genfromtxt(path + 'pials_faces.csvl', delimiter=',')
    sensors = np.genfromtxt(path + 'sensor_locs.csvl', delimiter=',')
    return x_pial, y_pial, z_pial, sulci, faces, sensors


if __name__ == '__main__':
    # Small test
    import numpy.matlib as mlb
    A = VisualizerCSD()
    data = np.arange(50) / 50
    data = mlb.repmat(np.expand_dims(data, 0), 340, 1)
    print(len(data))
    A.render_sensor_data(data)  # single input
    A.render_sensor_data(data, data[:, ::-1])  # two inputs (e.g. prediction VS ground truth)
