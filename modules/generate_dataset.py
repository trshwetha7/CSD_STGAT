from oct2py import octave
import pickle
octave.addpath('./')

def generate_CSD_dataset(seed, subject, EEG_elec, delta_T, W, eps):
    series, speed_CSD, width_CSD, x, y = octave.data_gen_lite(seed, subject, EEG_elec, delta_T, W, eps)
    # Output of size [EEG_elec, 749, eps]
    for ep in range(eps):
        file_name = '../Data/ready_data/Subject_%d_speed_%.2f_width_%.2f_Alphax_%.1f_Alphay_%.1f/ep_%d.pkl'.format(subject, speed_CSD, width_CSD, x[ep], y[ep], ep)
        with open(file_name, 'wb') as f:
            pickle.dump(series[:,:,ep], f)
