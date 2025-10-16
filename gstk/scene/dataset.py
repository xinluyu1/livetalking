from torch.utils.data import Dataset
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, focal2fov
import torch
from tqdm import tqdm
from utils.camera_utils import loadCam
from utils.graphics_utils import focal2fov

import os
import cv2

import sys

def create_transformation_matrix(R, T):
    T_homogeneous = np.hstack((R, T.reshape(-1, 1)))  # Concatenate R and T horizontally
    T_homogeneous = np.vstack((T_homogeneous, [0, 0, 0, 1]))  # Add the last row for homogeneous coordinates
    return T_homogeneous


class FourDGSInferencedataset(Dataset):
    def __init__(
        self,
        dataset,
        args,
        dataset_type,
        device="cuda",
        aud=None
    ):  
        self.device = device
        self.args = args
        self.dataset_type=dataset_type
        # prepare samples
        self.dataset = []
        for idx, caminfo in tqdm(enumerate(dataset)):
            sample = self.prepare_sample(caminfo, idx)
            self.dataset.append(sample)

    def __getitem__(self, index):
        return self.dataset[index]
    
    def __len__(self):
        return len(self.dataset)

    def prepare_sample(self, caminfo, index):
        """
        Preprocess single sample for inference.
        """
        R = caminfo.R  # (3, 3)
        T = caminfo.T
        FovX = caminfo.FovX
        FovY = caminfo.FovY
        # image width and height
        image_width, image_height = caminfo.width, caminfo.height

        full_image = None
        if os.path.exists(caminfo.full_image_path):
            full_image = cv2.imread(caminfo.full_image_path)[:, :, :3] # [H, W, 3]
            full_image = cv2.cvtColor(full_image, cv2.COLOR_BGR2RGB)

        torso_image = caminfo.torso_image
        if torso_image is None:
            torso_image = cv2.imread(caminfo.torso_image_path, cv2.IMREAD_UNCHANGED) # [H, W, 4]
            torso_image = cv2.cvtColor(torso_image, cv2.COLOR_BGRA2RGBA)
            torso_image = torso_image.astype(np.float32) / 255 # [H, W, 3/4]
            torso_image = torch.from_numpy(torso_image) # [3/4, H, W]
            torso_image = torso_image.permute(2, 0, 1)
                
        bg_image = caminfo.bg_image
        if bg_image is None:
            bg_img = cv2.imread(caminfo.bg_image_path, cv2.IMREAD_UNCHANGED) # [H, W, 3]
            if bg_img.shape[0] != caminfo.height or bg_img.shape[1] != caminfo.width:
                bg_img = cv2.resize(bg_img, (caminfo.width, caminfo.height), interpolation=cv2.INTER_AREA)
            bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB)
            bg_image = torch.from_numpy(bg_img).permute(2,0,1).float() / 255.0
            
        seg = caminfo.mask
        if seg is None:
            seg = cv2.imread(caminfo.mask_path)
        head_mask = (seg[..., 0] == 255) & (seg[..., 1] == 0) & (seg[..., 2] == 0)
        bg_w_torso = torso_image[:3,...] * torso_image[3:,...] + bg_image * (1-torso_image[3:,...])
                        
        face_rect = caminfo.face_rect
        lhalf_rect = caminfo.lhalf_rect
        eye_rect = caminfo.eye_rect
        lips_rect = caminfo.lips_rect
            
        return Camera(colmap_id=index, R=R, T=T, FoVx=FovX, FoVy=FovY, gt_image=None, 
                      head_mask=head_mask, bg_image=None, image_name=f"{index}", 
                      uid=index, data_device=self.device, 
                      aud_f = caminfo.aud_f, eye_f = caminfo.eye_f, face_rect=face_rect, 
                      lhalf_rect=lhalf_rect, eye_rect=eye_rect, lips_rect=lips_rect, 
                      bg_w_torso = bg_w_torso, image_width=image_width, image_height=image_height, 
                      full_image=full_image)

