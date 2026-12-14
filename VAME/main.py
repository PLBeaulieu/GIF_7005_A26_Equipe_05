import vame
import matplotlib
matplotlib.use("Qt5Agg")

import torch

if not torch.cuda.is_available():
    _orig_torch_load = torch.load
    torch.load = lambda *args, **kwargs: _orig_torch_load(
        *args, **{**kwargs, "map_location": kwargs.get("map_location", torch.device("cpu"))}
    )

path = "PrecisionTrack-Clean/"
videos_path = path + 'Data/videos/train/'
working_directory = path

project = 'PrecisionTrack-Clean'
videos = [videos_path + '13-10-02.avi', videos_path + '13-20-02.avi', videos_path + '13-40-02.avi']


#Configuration du projet
#config = vame.init_new_project(project=project, videos=videos, working_directory=working_directory, videotype='.avi')
config = path + '/config.yaml'

# Alignement egocentrique
#vame.egocentric_alignment(config,pose_ref_index=[0,6])

#Entrainement du réseau de neurones
#vame.create_trainset(config, check_parameter=False)
#vame.train_model(config)

# Evalue la reconstruction de l'encodeur et la prdiction du réseau de neurones
#vame.evaluate_model(config)

#Clustering
#vame.pose_segmentation(config)
vame.motif_videos(config, videoType='.avi')
vame.community(config, show_umap=False, cut_tree=2)
vame.visualization(config, label='motif')



