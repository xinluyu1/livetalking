# Borrowed from https://github.com/EvelynFan/FaceFormer/blob/main/data_loader.py
import os
import torch
from collections import defaultdict
from torch.utils import data
import numpy as np
import pickle
from tqdm import tqdm
from transformers import Wav2Vec2Processor
import librosa
import re
import json
from torch.utils.data import Dataset

class Dataset(Dataset):
    """Custom data.Dataset compatible with data.DataLoader."""

    def __init__(self, data, data_type="train"):
        self.data = data
        self.len = len(self.data)
        self.data_type = data_type
        self.audio_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
        # self.audio_processor = Wav2Vec2FeatureExtractor.from_pretrained("/NAS5/speech/models/pretrain/chinese-hubert-large")


    def __getitem__(self, index):
        """Returns one data pair (source and target)."""
        # seq_len, fea_dim
        # file_name = self.data[index]["name"]
        wav_path = self.data[index]["wav"]
        flame_path = self.data[index]["flame_fn"]
        identity = np.load(self.data[index]['shape_fn'])
        identity = torch.FloatTensor(identity) 

        speech_array, sampling_rate = librosa.load(wav_path, sr=16000)
        audio = np.squeeze(self.audio_processor(speech_array, sampling_rate=16000).input_values)
        with open(flame_path, 'rb') as flame_f:
            flame_params = pickle.load(flame_f)['flame']

        # for k, v in flame_params.items():
        #     # print(f"k: {k}, v: {type(v)}")
        #     if k == "shape_params":
        #         flame_params[k] = identity
        #     else:
        #         flame_params[k] = torch.FloatTensor(v)

        jaw_params = torch.FloatTensor(flame_params["jaw_params"])
        expression_params = torch.FloatTensor(flame_params["expression_params"])
        eyelid_params = torch.FloatTensor(flame_params["eyelid_params"])
        pose_params = torch.FloatTensor(flame_params["pose_params"])

        # params = torch.concatenate((expression_params, jaw_params), dim=-1) # exp: (f,50) + jaw: (f,3)         
        # vertice = self.data[index]["vertice"]        
        return torch.FloatTensor(audio), identity, jaw_params, expression_params, eyelid_params, pose_params

    def __len__(self):
        return self.len


def read_data(args):
    print("Loading data...")
    train_json = os.path.join(args.data_dir, "training.json")
    valid_json = os.path.join(args.data_dir, "validation.json")

    with open(train_json, "r") as train_j:
        train_dict = json.load(train_j)

    with open(valid_json, "r") as valid_j:
        valid_dict = json.load(valid_j)

    # data = defaultdict(dict)
    train_data = []
    valid_data = []

    for video_name in train_dict:
        # flame_shape = np.load(train_dict[video_name]["shape_fn"])
        for shape_fn, flame_fn, wav_fn in zip(train_dict[video_name]['shape_fn'], train_dict[video_name]["flame_fn"], 
            train_dict[video_name]["wav_fn"]):
            train_data.append({"shape_fn": shape_fn, "flame_fn": flame_fn, "wav": wav_fn})
    

    for video_name in valid_dict:
        # flame_shape = np.load(valid_dict[video_name]["shape_fn"])
        for shape_fn, flame_fn, wav_fn in zip(valid_dict[video_name]['shape_fn'], valid_dict[video_name]["flame_fn"], 
            valid_dict[video_name]["wav_fn"]):
            valid_data.append({"shape_fn": shape_fn, "flame_fn": flame_fn, "wav": wav_fn})


    # audio_path = os.path.join(args.dataset, args.wav_path)
    # # vertices_path = os.path.join(args.dataset, args.vertices_path)
    # flame_path = os.path.join(args.dataset, args.flame_path)

    # # template_file = os.path.join(args.dataset, args.template_file)
    


    # # MAYNOT need template, use FLAME(shape, exp, ...) to get vertice
    # # with open(template_file, 'rb') as fin:
    #     # templates = pickle.load(fin, encoding='latin1')

    # for r, ds, fs in os.walk(audio_path):
    #     for f in tqdm(fs):
    #         if f.endswith("wav"):
    #             key = re.sub(r"\.wav", "", f)
    #             wav_path = os.path.join(r, f)
    #             speech_array, sampling_rate = librosa.load(wav_path, sr=16000)
    #             input_values = np.squeeze(processor(speech_array, sampling_rate=16000).input_values)
    #             # key = f.replace("wav", "npy")
    #             data[key]["audio"] = input_values
    #             # subject_id = "_".join(key.split("_")[:-1])
    #             # temp = templates[subject_id]


    #             # data[key]["name"] = f
    #             # data[key]["template"] = temp.reshape((-1))
    #             flame_path = os.path.join(vertices_path, f.replace("wav", "npy"))
    #             if not os.path.exists(vertice_path):
    #                 del data[key]
    #             else:
    #                 data[key]["vertice"] = np.load(vertice_path, allow_pickle=True)
    #             #     if args.dataset == "vocaset":
    #             #         data[key]["vertice"] = np.load(vertice_path, allow_pickle=True)[::2, :]
    #             #     elif args.dataset == "BIWI":
    #             #         data[key]["vertice"] = np.load(vertice_path, allow_pickle=True)

    # subjects_dict = {}
    # subjects_dict["train"] = [i for i in args.train_subjects.split(" ")]
    # subjects_dict["val"] = [i for i in args.val_subjects.split(" ")]
    # subjects_dict["test"] = [i for i in args.test_subjects.split(" ")]

    # # splits = {'vocaset': {'train': range(1, 41), 'val': range(21, 41), 'test': range(21, 41)},
    # #           'BIWI': {'train': range(1, 33), 'val': range(33, 37), 'test': range(37, 41)}}

    # for k, v in data.items():
    #     subject_id = "_".join(k.split("_")[:-1])
    #     sentence_id = int(k.split(".")[0][-2:])
    #     if subject_id in subjects_dict["train"] and sentence_id in splits[args.dataset]['train']:
    #         train_data.append(v)
    #     if subject_id in subjects_dict["val"] and sentence_id in splits[args.dataset]['val']:
    #         valid_data.append(v)
    #     if subject_id in subjects_dict["test"] and sentence_id in splits[args.dataset]['test']:
    #         test_data.append(v)

    print('Loaded data: Train-{}, Val-{}'.format(len(train_data), len(valid_data)))
    return train_data, valid_data


def get_dataloaders(args):
    dataset = {}
    train_data, valid_data  = read_data(args)
    train_data = Dataset(train_data, "train")
    dataset["train"] = data.DataLoader(dataset=train_data, batch_size=1, shuffle=True)
    valid_data = Dataset(valid_data, "val")
    dataset["valid"] = data.DataLoader(dataset=valid_data, batch_size=1, shuffle=False)
    return dataset


class ReversibleDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        self.length = len(dataset)
        self.forward = True  # Direction flag

    def get_range(self, i, j):
        indices = []
        while len(indices) < (j - i):
            if self.forward:
                indices.extend(range(i, min(j, self.length)))
                if j > self.length:
                    self.forward = False
                    i = self.length - 1  # Start reversing from the last index
                    j -= self.length
            else:
                indices.extend(range(i, max(i - (j - len(indices)), -1), -1))
                if j > 0:
                    self.forward = True
                    i = 0  # Start moving forward again
                    j -= len(indices)
        
        return [self.dataset[idx] for idx in indices]

# Example usage:
class ExampleDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

# # Sample dataset
# data = list(range(10))  # Example: [0, 1, 2, ..., 9]
# dataset = ExampleDataset(data)
# reversible_dataset = ReversibleDataset(dataset)

# # Example: Get elements from 7 to 15 (should move forward, then reverse)
# subset = reversible_dataset.get_range(7, 15)
# print(subset)  # Output: [7, 8, 9, 8, 7, 6, 5, 4]


if __name__ == "__main__":
    get_dataloaders()


