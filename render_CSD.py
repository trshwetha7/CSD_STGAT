import numpy as np 
import pylab as p
import matplotlib as mpl
import matplotlib.pyplot as plt 
import mpl_toolkits.mplot3d.axes3d as p3
from matplotlib.animation import FuncAnimation

N_EEG = 340
N_Scalp = 33254

class CSD_visualizer(object):
    def __init__(self, path='./Data/plotting/'):
        x_pial, y_pial, z_pial, sulci, sensors = read_files(path)
        self.pial = np.concatenate( (np.expand_dims(x_pial,1), np.expand_dims(y_pial,1), np.expand_dims(z_pial,1)) , axis=1 )
        self.sulci = sulci
        self.sensors = sensors 
    
    def render_subplots_sensor_data(self,x,y):
        """Renders the 2 subplot 3D animation.
        Args:
            x: N x * matrix, values are in [0,1] range. The prediction.
            y: N x * matrix, values are in [0,1] range. The target.
        """
        assert x.shape[1] == y.shape[1]
        fig = plt.figure()
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        ax1.set_title('Prediction')
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        ax2.set_title('Target')

        _,line1,_= self.plot_first_image(x,ax1,fig)
        _,line2,_= self.plot_first_image(y,ax2,fig)

        anim = FuncAnimation( fig, anime_func_sub, frames=np.arange(x.shape[1]),repeat=True, fargs=(x,line1,ax1,y,line2,ax2), interval=10 )
        plt.show()

    def render_sensor_data(self,x,ax=None,fig=None):
        """ Render an animation of the time series on EEG model. 
        Args:
            x: N x * matrix, values are in [0,1] range.
        """
        assert x.shape[0]==N_EEG 
        fig, line, ax = self.plot_first_image(x,ax,fig)
        anim = FuncAnimation( fig, anime_func, frames=np.arange(x.shape[1]),repeat=True, fargs=(x,line,ax), interval=10 )
        plt.show()

    def plot_first_image(self,x,ax=None,fig=None):
        assert x.shape[0]==N_EEG 
        if ax==None and fig==None:
            fig=p.figure()
            ax = p3.Axes3D(fig)
        ax.axis('off')
        line = ax.scatter( self.sensors[:,0],self.sensors[:,1],self.sensors[:,2], c=x[:,0],cmap=mpl.cm.get_cmap('Reds') )
        return fig, line, ax
    
def anime_func(frame, data, line, ax):
    cmap = line.get_cmap()
    D = data[:,frame] 
    rgba = cmap(D)

    #Bad practice. Don't do this!
    line._edgecolor3d = rgba
    line.stale=True

def anime_func_sub(frame, data1, line1, ax1, data2, line2, ax2):
    cmap = line1.get_cmap()
    D1 = data1[:,frame] 
    rgba1 = cmap(D1)
    cmap = line2.get_cmap()
    D2 = data2[:,frame] 
    rgba2 = cmap(D2)

    #Bad practice. Don't do this!
    line1._edgecolor3d = rgba1
    line1.stale=True
    line2._edgecolor3d = rgba2
    line2.stale=True

def read_files(path):
    x_pial = np.genfromtxt(path+'pials_vertices_x.csvl',delimiter=',')
    y_pial = np.genfromtxt(path+'pials_vertices_y.csvl',delimiter=',')
    z_pial = np.genfromtxt(path+'pials_vertices_z.csvl',delimiter=',')
    sulci = np.genfromtxt(path+'pials_sulci.csvl',delimiter=',')
    sensors = np.genfromtxt(path+'sensor_locs.csvl',delimiter=',')
    return x_pial, y_pial, z_pial, sulci, sensors 

if __name__=='__main__':
    #Small test
    import numpy.matlib as mlb
    A = CSD_visualizer()
    data = np.arange(50)/50
    data = mlb.repmat( np.expand_dims(data,0), 340, 1 )
    A.render_subplots_sensor_data( data, data[:,::-1] )