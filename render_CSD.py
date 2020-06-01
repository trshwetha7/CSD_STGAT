import numpy as np 
import pylab as p
import matplotlib as mpl
import matplotlib.pyplot as plt 
import mpl_toolkits.mplot3d.axes3d as p3
from matplotlib.animation import FuncAnimation

N_EEG = 340
N_Scalp = 33254
m=64

class CSD_visualizer(object):
    def __init__(self, path=''):
        x_pial, y_pial, z_pial, sulci, faces, sensors = read_files(path)
        self.faces = faces
        self.pial = np.concatenate( (np.expand_dims(x_pial,1), np.expand_dims(y_pial,1), np.expand_dims(z_pial,1)) , axis=1 )
        self.sulci = sulci
        self.sensors = sensors 
        self.cmap = mpl.cm.get_cmap('Reds')
    
    def render_sensor_data(self,x,y=None):
        """Can either use 2 inputs and render together, or render one.
        Args:
            x: N_EEG x * matrix, values are in [0,1] range. The prediction.
            y: N_EEG x * matrix, values are in [0,1] range. The target. (Optional)
        """
        assert x.shape[1] == y.shape[1]
        if y is None:
            fig = plt.figure()
            ax1 = fig.add_subplot(1, 2, 1, projection='3d')
            ax1.set_title('Prediction')
            ax2 = fig.add_subplot(1, 2, 2, projection='3d')
            ax2.set_title('Target')
            _,line1,_= self.plot_first_sensor_image(x,ax1,fig)
            _,line2,_= self.plot_first_sensor_image(y,ax2,fig)
            anim = FuncAnimation( fig, anime_func_sub, frames=np.arange(x.shape[1]),repeat=True, fargs=(x,line1,ax1,y,line2,ax2), interval=10 )
        else:
            fig, line, ax = self.plot_first_sensor_image(x)
            anim = FuncAnimation( fig, anime_func, frames=np.arange(x.shape[1]),repeat=True, fargs=(x,line,ax), interval=10 )
        plt.show()

    def plot_first_sensor_image(self,x,ax=None,fig=None):
        if ax==None and fig==None:
            fig=p.figure()
            ax = p3.Axes3D(fig)
        ax.axis('off')
        line = ax.scatter( self.sensors[:,0],self.sensors[:,1],self.sensors[:,2], c=x[:,0],cmap=self.cmap, marker='.', s=20)
        return fig, line, ax
    
def anime_func(frame, data, line, ax):
    cmap = line.get_cmap()
    D = data[:,frame] 
    rgba = cmap(D)

    #Bad practice. Don't do this!
    line._edgecolor3d = rgba
    line._facecolor3d = rgba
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
    line1._facecolor3d = rgba1
    line1.stale=True
    line2._edgecolor3d = rgba2
    line2._facecolor3d = rgba2
    line2.stale=True

def read_files(path):
    x_pial = np.genfromtxt(path+'pials_vertices_x.csvl',delimiter=',')
    y_pial = np.genfromtxt(path+'pials_vertices_y.csvl',delimiter=',')
    z_pial = np.genfromtxt(path+'pials_vertices_z.csvl',delimiter=',')
    sulci = np.genfromtxt(path+'pials_sulci.csvl',delimiter=',')
    faces = np.genfromtxt(path+'pials_faces.csvl',delimiter=',')
    sensors = np.genfromtxt(path+'sensor_locs.csvl',delimiter=',')
    return x_pial, y_pial, z_pial, sulci, faces, sensors 

if __name__=='__main__':
    #Small test
    import numpy.matlib as mlb
    A = CSD_visualizer()
    data = np.arange(50)/50
    data = mlb.repmat( np.expand_dims(data,0), 340, 1 )
    A.render_sensor_data( data, data[:,::-1] )