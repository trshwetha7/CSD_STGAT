from get_dataset import DatasetCSD
def create_dtw_graphs(path='.', to_path='./', transform='standard,normal', invalid_tail=80, window_len=100):
    """ This function takes the path of CSD data and creates the 
        DTW matrices between them for each period of CSD.
    """
    dataset = DatasetCSD(root_path=path,
                         invalid_tail=invalid_tail, transform=transform)
    
    for episode_id in range(len(dataset)):
        episode = dataset[episode_id]
        for time_step in range(len())