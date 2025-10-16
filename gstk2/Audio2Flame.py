import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from gstk2.wav2vec import Wav2Vec2Model, Wav2Vec2ForCTC, linear_interpolation
import time
import numpy as np

# from FLAME.FLAME import FLAME

class Audio2Flame(nn.Module):
    def __init__(self, args):
        super(Audio2Flame, self).__init__()
        # self.dataset = args.dataset
        # self.audio_encoder = Wav2Vec2Model.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")
        # self.text_encoder = Wav2Vec2ForCTC.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")
        # for param in self.text_encoder.parameters():
            # param.requires_grad = False
        # self.audio_encoder.feature_extractor._freeze_parameters() 
        # for param in self.audio_encoder.parameters():
            # param.requires_grad = False
        # freeze whole audio_encoder
        # self.flame = FLAME()
        # for param in self.flame.parameters():
        #     param.requires_grad = False

        # if args.dataset == "vocaset":
        #     pkl_path = "./vocaset/FLAME_masks.pkl"
        #     with open(pkl_path, 'rb') as f:
        #         self.lip_mask = pickle.load(f, encoding='latin1')["lips"]
        #         self.lip_map = nn.Linear(254 * 3, 1024)

        # elif args.dataset == "BIWI":
        #     with open('./BIWI/BIWI_lip.pkl', 'rb') as f:
        #         self.lip_mask = pickle.load(f, encoding='latin1')
        #         self.lip_map = nn.Linear(4996 * 3, 1024)

        # # elif args.dataset == "paii":
        # with open("./assets/FLAME2020/FLAME_masks.pkl", "rb") as f:
        #     self.lip_mask = pickle.load(f, encoding='latin1')["lips"]
        #     self.lip_map = nn.Linear(254 * 3, 1024)
    
        # self.biased_mask = init_biased_mask(n_head=4, max_seq_len=600, period=args.period)
        # decoder_layer = nn.TransformerDecoderLayer(d_model=args.feature_dim*2, nhead=4,
                                                #    dim_feedforward=2 * args.feature_dim, batch_first=True)
        # self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=1)
        # encoder_layer = nn.TransformerEncoderLayer(d_model=args.feature_dim, nhead=4,
                                                #    dim_feedforward=2 * args.feature_dim, batch_first=True)
        # self.transformer_encoder = nn.TransformerEncoderencoder_layer, num_layers=1)
        self.transformer = nn.Transformer(args.feature_dim, nhead=4, num_encoder_layers=4,
                                            num_decoder_layers=1, dim_feedforward=2*args.feature_dim,
                                            batch_first=True)
        # if args.dataset == "vocaset" or args.dataset == "paii":
        #     self.audio_feature_map = nn.Linear(1024, args.feature_dim)
        #     self.transformer = nn.Transformer(d_model=1024, batch_first=True)
        # elif args.dataset == "BIWI":
        #     self.audio_feature_map = nn.Linear(2048, args.feature_dim)
        #     self.transformer = nn.Transformer(d_model=1024, batch_first=True)

        self.audio_feature_map = nn.Linear(1024, args.feature_dim) ####TODO: 1024 or 2048, may be related to FPS

        # self.vertice_map_r = nn.Linear(args.feature_dim, args.vertice_dim).
        self.flame_map = nn.Sequential(
                            nn.Linear(args.feature_dim, args.vertice_dim),
                            nn.ReLU(),
                            nn.Linear(args.vertice_dim, args.motion_dim) ### TODO: add motion_dim to args
        )

        self.identity_map = nn.Sequential(
                                nn.Linear(300, 1024),
                                nn.ReLU(),
                                nn.Linear(1024, args.feature_dim)
        )
        self.device = args.device

    # def expand_or_trim_tensor(self, feat, new_dim):
    #     f, d = feat.shape
    #     if f < new_dim:
    #         # Generate indices in back-and-forth pattern
    #         indices = list(range(f)) + list(range(f-2, 0, -1))  # Pattern: 0,1,2...new_dim-1,new_dim,new_dim-1,...,1,0
    #         repeated_indices = (indices * ((new_dim // len(indices)) + 1))[:new_dim]  # Repeat pattern until f2
    #         feat = feat[repeated_indices, :]
    #     else:
    #         # Trim the tensor
    #         feat = feat[:new_dim, :]

    #     return feat


    # def slice4wav2vec2(self, audio, frame_per_chunk=10, context=4,
    #                     kernel=400, stride=320):
    #     # chunk_stride = stride*(frame_per_chunk-1) # 320*10
    #     frame_per_chunk *= 2 # audio fps is video fps / 2
    #     chunk_size = (kernel-stride) + stride*frame_per_chunk #  3280 for chunk=10
    #     # num_iter = audio.shape[1] // clip_length
    #     # expected_T = (audio.shape[1] - (kernel-stride)) // chunk_stride
    #     res_lst = []
    #     start_idx = 0
    #     end_idx = start_idx + chunk_size
    #     cnt = 0
    #     # assert chunk_size > context*2, f"{chunk_size} must be 2 times larger than {context}"
    #     while start_idx < audio.shape[1]:
    #         if end_idx <= audio.shape[1]:
    #             seg = audio[:, start_idx:]
    #             res_lst.append(seg)
    #             break
    #         else:
    #             seg = audio[:, start_idx:end_idx]
    #             # start_idx = end_idx - stride * (frame_per_chunk//2)
    #             start_idx = end_idx - (kernel-stride) # rollback 80 samples
    #             end_idx = start_idx + chunk_size           
    #             res_lst.append(seg)
 
    #         # print(f"start/end {cnt}: {start_idx}/{end_idx}")
    #         cnt += 1
    #     return res_lst


    # def predict_chunk(self, audio, identity, flame_params, chunk_size=10, context=4, smooth=False):
    #     print(f"chunk size: {chunk_size}")
    #     with torch.no_grad():
    #         audio_seg_lst  = self.slice4wav2vec2(audio, frame_per_chunk=chunk_size, context=context)
    #         num_seg = len(audio_seg_lst)
    #         print(f"num of chunk: {num_seg}")
    #         flame_out_all = []

    #         time_flag = False

    #         print(f"Afeter audio enc time: {time.time()}")
    #         for i in range(num_seg):
    #             audio_seg = audio_seg_lst[i]
    #             print(audio_seg.shape)
    #             hs_chunk = self.audio_encoder(audio_seg, self.dataset).last_hidden_state
    
    #             bsz, frame_num , _ = hs_chunk.shape

    #             aud_emb = self.audio_feature_map(hs_chunk)
    #             identity_expand = identity.expand(bsz, frame_num, -1)
    #             iden_emb = self.identity_map(identity_expand)
    #             flame_input = aud_emb + iden_emb
    #             flame_out = self.transformer(flame_input, flame_input)
    #             flame_out = self.flame_map(flame_out)

    #             print(f"predict len: {flame_out.shape[1]}")

    #             print("only 1 segment")
    #             flame_out_all.append(flame_out)
    #             print(flame_out.shape[1])

    #             if not time_flag:
    #                 print(time.time())
    #                 time_flag= True
    #         flame_out_all = torch.concatenate(flame_out_all, dim=1)
    #         print(f"flame_out_all: {flame_out_all.shape}")
    #         pred_flame = flame_params.copy()
    #         for k, v in pred_flame.items():
    #             d = v.shape[-1]
    #             v = v.reshape(-1, d)
    #             pred_flame[k] = self.expand_or_trim_tensor(v, flame_out_all.shape[1])

    #         pred_flame['expression_params'] = flame_out_all[:, :, :50].reshape(-1, 50)
    #         pred_flame['jaw_params'] = flame_out_all[:, :, 50:].reshape(-1, 3)
    #         if smooth:
    #             pred_flame['expression_params'] = weighted_moving_average(pred_flame['expression_params'], k=3)
    #             pred_flame['jaw_params'] = weighted_moving_average(pred_flame['jaw_params'], k=3)
    #         vertice_pred = self.flame.forward(pred_flame)['vertices']
    #     return vertice_pred, pred_flame


    def predict_stream(self, audio_hs, identity, smooth=False):
        """
        Streaming inference.
        audio: audio wav2vec2 feature chunk (b, chunck_size, 1024)
        identity: character identity feature (FLAME shape parameter), (b, 100)
        flame params: other flame_params dict.
        chun
        """
        with torch.no_grad():
            bsz, frame_num , _ = audio_hs.shape
            aud_emb = self.audio_feature_map(audio_hs)
            identity_expand = identity.expand(bsz, frame_num, -1)
            iden_emb = self.identity_map(identity_expand)
            flame_input = aud_emb + iden_emb
            flame_out = self.transformer(flame_input, flame_input)
            flame_out = self.flame_map(flame_out)

        expr_param = flame_out[:,:,:50].reshape(-1, 50)
        jaw_param = flame_out[:, :, 50:].reshape(-1, 3)
        return expr_param, jaw_param

def weighted_moving_average(data: torch.Tensor, k: int=3, weights: torch.Tensor= None) -> torch.Tensor:
    if k % 2 == 0:
        raise ValueError("Window size k must be odd to have a clear center.")

    # Initialize weights
    weights = torch.zeros(k, dtype=data.dtype, device=data.device)
    center_idx = k // 2  # Find center index
    weights[center_idx] = 0.6  # Assign center weight

    # Distribute remaining weight evenly across other positions
    remaining_weight = 0.4
    num_other_positions = k - 1
    distributed_weight = remaining_weight / num_other_positions
    weights[:center_idx] = distributed_weight
    weights[center_idx + 1:] = distributed_weight

    # Normalize weights (should already sum to 1, but just in case)
    weights /= weights.sum()

    n, d = data.shape
    smoothed_data = torch.zeros_like(data)

    # Apply weighted moving average for each feature separately
    for i in range(d):
        smoothed_data[:, i] = torch.nn.functional.conv1d(
                    data[:, i].view(1, 1, -1),  # Add batch and channel dimensions
                    weights.view(1, 1, -1),  # Reshape weights for convolution
                    padding=k // 2
                ).squeeze()
    return smoothed_data