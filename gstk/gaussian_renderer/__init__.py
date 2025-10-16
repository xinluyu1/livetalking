#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../submodules/custom-bg-depth-diff-gaussian-rasterization"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../submodules/simple-knn")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../gstk")))

import numpy as np
import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from time import time
    
def render_from_batch(viewpoint_cameras, pc : GaussianModel, pipe, random_color= False, 
                      scaling_modifier = 1.0, stage="fine", batch_size=1, visualize_attention=False, 
                      only_infer = False, canonical_tri_plane_factor_list = None, iteration=None):

    means3D = pc.get_xyz.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 3]
    opacity = pc._opacity.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 1]
    shs = pc.get_features.unsqueeze(0).repeat(batch_size, 1, 1, 1) # [B, N, 16, 3]
    scales = pc._scaling.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 3]
    rotations = pc._rotation.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 4] 
     
    aud_features = []
    eye_features = []
    rasterizers = []
    viewspace_point_tensor_list = []
    means2Ds = []
    bg_w_torso_list = []
    cam_features = []
    
    for idx, viewpoint_camera in enumerate(viewpoint_cameras):
        screenspace_points = torch.zeros_like(pc.get_xyz, 
                                             dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda")
        means2Ds.append(screenspace_points)
        viewspace_point_tensor_list.append(screenspace_points)
        bg_image = viewpoint_camera.bg_w_torso.to('cuda')

        aud_features.append(viewpoint_camera.aud_f.unsqueeze(0).to(means3D.device))
        eye_features.append(torch.from_numpy(np.array([viewpoint_camera.eye_f])).unsqueeze(0).to(means3D.device))
        cam_features.append(torch.from_numpy(np.concatenate((viewpoint_camera.R.reshape(-1), 
                                                             viewpoint_camera.T.reshape(-1))).reshape(1,-1)).to(means3D.device))
        bg_w_torso_list.append(viewpoint_camera.bg_w_torso.cpu())
        
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            
        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx= tanfovx,
            tanfovy= tanfovy,
            bg=bg_image,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform.to('cuda'),
            projmatrix=viewpoint_camera.full_proj_transform.to('cuda'),
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center.to('cuda'),
            prefiltered=False,
            debug=False
        )
        rasterizers.append(GaussianRasterizer(raster_settings=raster_settings))

    if stage == "fine":
        aud_features = torch.cat(aud_features,dim=0).float()
        eye_features = torch.cat(eye_features,dim=0).float()
        cam_features = torch.cat(cam_features,dim=0).float()
        means3D_final, scales_final, rotations_final, opacity_final, shs_final, attention = \
            pc._deformation(means3D, scales, rotations, opacity, shs, aud_features, eye_features,cam_features)
        scales_final = pc.scaling_activation(scales_final)
        rotations_final = torch.nn.functional.normalize(rotations_final,dim=2) 
        opacity_final = pc.opacity_activation(opacity_final)

    rendered_image_list = []
    for idx, rasterizer in enumerate(rasterizers):
        rendered_image, radii, depth = rasterizer(
            means3D = means3D_final[idx],
            means2D = means2Ds[idx],
            shs = shs_final[idx],
            colors_precomp = None,
            opacities = opacity_final[idx],
            scales = scales_final[idx],
            rotations = rotations_final[idx],
            cov3D_precomp = None,)
        rendered_image_list.append(rendered_image.unsqueeze(0))

    rendered_image_tensor = torch.cat(rendered_image_list,0)
    return {"rendered_image_tensor": rendered_image_tensor}
