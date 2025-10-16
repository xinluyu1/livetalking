from argparse import Namespace, ArgumentParser

import numpy as np
import torch, copy
from scipy.io import wavfile
import os
import yaml
import cv2
from tqdm import tqdm
import mmcv
import copy
import time
import resampy
from datetime import datetime
import asyncio
import queue
from queue import Queue
import multiprocessing as mp
from av import AudioFrame, VideoFrame
from enum import Enum
from utils_logger import logger
from PIL import Image

# Audio2Motion modules
from gstk2.Audio2Flame import Audio2Flame 
from gstk2.wav2vec import Wav2Vec2Model
from transformers import Wav2Vec2Processor
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d

# Motion2Video modules
import FLAME.transforms_stream as f_transforms
import FLAME.face_gs_model as f_gaussian_model
import FLAME.mouth_gs_model as mouth_model
from FLAME.dataset_stream import FaceDataset
import FLAME.face_renderer as f_renderer

import soundfile as sf
# import tensorflow.compat.v1 as tf
# tf.disable_v2_behavior()
# final step
from post_process.image_composition import ImagePostprocessor

class State(Enum):
    SPEAKING = 0
    PAUSE = 1


class Wav2vecFeaturer(object):
    _instance = None

    def __init__(self, wav2vec_model_path, audio_enc_path, sample_rate=16000, gpu_id=0):
        # tensorflow 1.x model preloading
        # self.model_path = model_path
        # self.config = tf.compat.v1.ConfigProto()
        # self.config.gpu_options.allow_growth = True
        # self.config.device_count['GPU'] = 1

        # self.audio_window_size = audio_window_size
        # self.audio_window_stride = audio_window_stride
        self.gpu_id = gpu_id
        self.device = f"cuda:{self.gpu_id}"

        self.prepare_wav2vec(wav2vec_model_path, audio_enc_path)

        # queue to hold audio chunks
        self.queue = Queue()
        self.output_queue = mp.Queue()
         
        # audio feature dim (wav2vec2)
        self.audio_dim = 1024
        # audio feature step size in sec
        self.chunk_dur = 0.04
        self.sample_rate = sample_rate
        # default is 160 frames, i.e. 40ms, 16Hz
        self.chunk = int(round(self.sample_rate * self.chunk_dur))
        # audio feature related params
        # self.att_mode = att_mode
        # self.stride_left_size = 0
        self.rollback_size = 80 # wav2vec rollback 80samples
        self.rollback = None
        self.context_size = 8
        self.rollback_pad = None # need to pad 80ms at the begining of each wav2vec audio input, 

        # current audio frames
        self.frames = []
        self.frames_status = []
        # if self.stride_left_size > 0:
            # self.frames.extend([np.zeros(self.chunk, dtype=np.float32)] * self.stride_left_size)
            # self.frames_status.extend([1] * self.stride_left_size)

        # the extracted features 
        # use a loop queue to efficiently record endless features: [f--t---][-------][-------]
        self.feat_buffer_size = 4
        self.feat_buffer_idx = 0
        # self.feat_queue = torch.zeros((self.feat_buffer_size * self.context_size, 
        #                                self.audio_dim), dtype=torch.float32, 
        #                               device=self.device)
                                    
        # self.status_queue = np.zeros((self.feat_buffer_size * self.context_size,), 
        #                               dtype=np.int16)

        self.feat_queue = Queue()
        self.status_queue = Queue()
        # TODO: hard coded 16 and 8 window size...
        # self.front = self.feat_buffer_size * self.context_size - int(self.context_size/2)
        # self.tail = int(self.context_size/2)
        self.front = 0
        self.tail = self.context_size
        # self.front = self.feat_buffer_size * self.context_size - 4
        # self.tail = 4

        # warm up steps needed: mid + right + window_size + attention_size, 28
        # self.warm_up_steps = self.context_size + self.stride_left_size + \
                            #  self.stride_right_size
        # self.warm_up_steps = self.context_size # TODO: avoid Hardcode
        self.warm_up_steps = 0
        self.tmp_audios = []
        self.tmp_feat = []
        self.ar_frames = []
        self.max_ar_len = 100

    @classmethod
    def get_instance(cls, wav2vec_model_path, audio_enc_path, sample_rate=16000, 
                        gpu_id=0):
        if cls._instance is None:
            cls._instance = cls(wav2vec_model_path=wav2vec_model_path, 
                                audio_enc_path=audio_enc_path, 
                                sample_rate=sample_rate, 
                                gpu_id=gpu_id)
        return cls._instance

    def prepare_wav2vec(self, wav2vec_dir, audio_enc_pth):
        """
        Load and prepare customized wav2vec2 network.

        Parameters
        ----------
        audio_enc_path : str
            Path to audio_enc model.

        Returns
        -------
        """
        # Load graph and place_holders:
        self.audio_processor = Wav2Vec2Processor.from_pretrained(wav2vec_dir)
        # print(wav2vec_dir)
        self.audio_encoder = Wav2Vec2Model.from_pretrained(wav2vec_dir)
        # self.audio_encoder = Wav2Vec2Model.from_pretrained("./gstk2/model_dir/wav2vec2-large-xlsr-53-english")
        # print(audio_enc_pth)
        self.audio_encoder.load_state_dict(torch.load(audio_enc_pth, map_location=torch.device(self.device)))
        self.audio_encoder = self.audio_encoder.to(torch.device(self.device))
        # self.audio_encoder.load_state_dict(torch.load("gstk2/model_dir/A2M/audio_encoder.pth"))

    def extract_audio_feats(self, audio):
        """
        Get customized wav2vec2 audio features given input audio frames
        """
        start_time = time.perf_counter()

        audio_feature = np.squeeze(self.audio_processor(audio, sampling_rate=16000).input_values)
        audio_feature = np.reshape(audio_feature, (-1, audio_feature.shape[0]))
        audio_feature = torch.FloatTensor(audio_feature).to(device=self.device)
        with torch.no_grad():
            audio_hs = self.audio_encoder(audio_feature, "paii").last_hidden_state

        # net_output = ds_features.reshape(-1, self.audio_dim)
        # : {time.perf_counter()-start_time}  "
            #  f"{audio.shape}  {net_output.shape}", flush=True)

        return audio_hs.squeeze(0)

    def pause_talk(self):
        while not self.queue.empty():
            self.queue.get()

    def put_audio_frame(self, audio_chunk):
        self.queue.put(audio_chunk)

    def get_audio_frame(self):
        try:
            frame = self.queue.get(block=True,timeout=0.01)
            audio_type = 0
        except queue.Empty:
            # silence
            frame = np.zeros(self.chunk, dtype=np.float32)
            audio_type = 1

        return frame, audio_type

    def is_audio_frame_empty(self):
        return self.queue.empty()
    
    def get_audio_out(self):
        return self.output_queue.get()

    def warm_up(self):
        """
        Start to pre-fill the queues
        """
        t = time.time()
        for _ in range(self.warm_up_steps): 
            self.run_step()
        t = time.time() - t 
        logger.info(f'Warm-up done, actual latency = {t:.6f}s')

    def get_next_feat(self):
        att_feat = []
        status_tmp = []
        for i in range(self.context_size):
            att_feat.append(self.feat_queue.get())
            status_tmp.append(self.status_queue.get())

        # if self.front < self.tail:
        #     att_feat = self.feat_queue[self.front:self.tail]
        #     status_tmp = self.status_queue[self.front:self.tail]
        # else:
        #     # [++t-----------f+]
        #     att_feat = torch.cat([self.feat_queue[self.front:], 
        #                           self.feat_queue[:self.tail]], dim=0)
        #     status_tmp = np.concatenate([self.status_queue[self.front:], 
        #                                  self.status_queue[:self.tail]], axis=0)
        att_feat = torch.stack(att_feat, dim=0)
        feat_status = status_tmp[len(status_tmp)//2]

        if att_feat.shape[0] < 1:
            logger.warning(f"*** ERROR: {att_feat.shape}, {self.feat_queue.shape}  "
                           f"{self.front}  {self.tail}", flush=True)
        
        # self.front = (self.front + 1) % self.feat_queue.shape[0]
        # self.tail = (self.tail + 1) % self.feat_queue.shape[0]
        return att_feat, feat_status
        # att_feat = self.feat_queue[self.current:self.current+self.context_size]
        # feat_status= self.status_queue[self.current:self.current+self.context_size]

        # if att_feat.shape[0] < 1:
        #     logger.warning(f"*** ERROR: {att_feat.shape}, {self.feat_queue.shape}  "
        #                    f"{self.current}", flush=True)
        
        # self.current = (self.current + self.context_size) % self.feat_queue.shape[0]
        # return att_feat, feat_status

    def run_step(self):
        # get a frame of audio
        # while len(self.frames) < self.context_size:
        frame, audio_type = self.get_audio_frame()
    
        self.frames.append(frame)
        self.frames_status.append(audio_type)
            # put to output
        self.output_queue.put((frame, audio_type))
        self.ar_frames.append(frame)

        ###
        # self.tmp_audios.append(frame)
        
        # if len(self.tmp_audios) >= 300:
        #     torch.save(self.tmp_feat, "./tmp/wav_feat0.pt")
        #     tmp_audios = np.ravel(self.tmp_audios)
        #     np.save("./tmp/audio0.npy", tmp_audios)
        #     sf.write("./tmp/audio0.wav", tmp_audios, 16000, subtype="PCM_16")
        # context not enough, do not run model prediction
        if len(self.frames) < self.context_size:
            return

        if len(self.ar_frames) > self.max_ar_len:
            self.ar_frames = self.ar_frames[-self.max_ar_len:]
        # print(f"frame type: {frame.dtype}")
        
        inputs = np.concatenate(self.ar_frames) 
        # inputs = np.concatenate(self.frames) # [N * chunk] each chunk 40ms 
        # self.tmp_audios.append(inputs)
        # if len(self.tmp_audio) % 500 == 0:
        #    np.save("./tmp/audio.npy", np.array(self.tmp_audio))
        # pad rollback at the begining
        if self.rollback is None:
            self.rollback = np.zeros(self.rollback_size, dtype=np.float32)                                     
        inputs = np.concatenate([self.rollback, inputs]) # 105ms
        curr_status = np.array(self.frames_status, dtype=np.int16)

        self.frames = []
        self.frames_status = []
        # discard the old part to save memory
        # last_n = (self.stride_left_size + self.stride_right_size)
        # self.frames = self.frames[-last_n:]
        # self.frames_status = self.frames_status[-last_n:]

        # update rollback
        self.rollback = inputs[-self.rollback_size:].copy() # 5ms
        # print(f"audio input size {len(inputs)}, {(len(inputs)-80)/320/2} frames")
        wav2vec_feats = self.extract_audio_feats(inputs)[-self.context_size:]
        # print(f"audio feature size {wav2vec_feats.shape}")

        # self.tmp_audios.append(frame)
        # self.tmp_feat.append(wav2vec_feats)
        # if len(self.tmp_feat) % 10 == 0:
            # torch.save(self.tmp_feat, "./tmp/w2v_feat1.pt")
            # np.save("./tmp/audio1.npy", np.ravel(self.tmp_audios))
            # exit()
        # record the feats efficiently.. (no concat, constant memory)
        # wav2vec_feats = torch.from_numpy(wav2vec_feats) # 4 or less
        # curr_status = curr_status[:-last_n]


        # start = self.feat_buffer_idx * self.context_size
        # end = start + wav2vec_feats.shape[0]

        # feat_queue_len = self.feat_queue.shape[0]
        # print(f"wav2vec shape: {wav2vec_feats.shape}, feat_queue_len: {feat_queue_len}, start: {start}, end: {end}")
        for i in range(self.context_size):
            self.feat_queue.put(wav2vec_feats[i])
            self.status_queue.put(curr_status[i])
        # if end <= feat_queue_len:
        #     self.feat_queue[start:end] = wav2vec_feats
        #     self.status_queue[start:end] = curr_status
        # else:
        #     self.feat_queue[start:] = wav2vec_feats[:feat_queue_len-start]
        #     self.feat_queue[:end-feat_queue_len] = wav2vec_feats[feat_queue_len-start:]
        #     self.status_queue[start:] = curr_status[:feat_queue_len-start]
        #     self.status_queue[:end-feat_queue_len] = curr_status[feat_queue_len-start:]

        # self.feat_buffer_idx = (self.feat_buffer_idx + 1) % self.feat_buffer_size

    def create_bytes_stream(self, byte_stream, sample_rate):
        stream = np.frombuffer(byte_stream, dtype=np.int16)
        stream = stream / 32768.0
        if stream.ndim > 1:
            logger.info(f'audio has {stream.shape[1]} channels, only use the first.')
            stream = stream[:, 0]
    
        if sample_rate != self.sample_rate and stream.shape[0] > 0:
            logger.info(f'audio sample rate is {sample_rate}, resampling into {self.sample_rate}.')
            
            stream = resampy.resample(x=stream.astype(np.float64), sr_orig=sample_rate, 
                                      sr_new=self.sample_rate)
            # stream = (stream * 32768).astype(np.float32)

        return stream


class GSRender(object):
    def __init__(self, config_yaml_fn):
        """
        Initialization
        """
        super().__init__()
        parser = ArgumentParser()
        # compile args
        args = compile_args(config_yaml_fn)
        # self.model_params = ModelParams(parser, sentinel=True).extract(args)
        # self.pipeline = PipelineParams(parser).extract(args)
        # self.hyperparam = ModelHiddenParams(parser).extract(args)
        self.args = args

        # self.iteration = args.iteration
        self.model_path = args.model_path
        self.batch_size = args.batch_size
        self.gpu_id = args.gpu_id
        self.device = f"cuda:{args.gpu_id}"
        self.reach_end_count = 0
        # self.jaw = None
        # self.exp = None
        # Initialize system state (RNG)
        # safe_state(False, device=self.device)

        # self.gaussians = GaussianModel(self.model_params.sh_degree, 
        #                                self.hyperparam)
        

        # audio feature extractor
        self.w2v_extractor = Wav2vecFeaturer.get_instance(
            wav2vec_model_path=args.w2v_model_path, audio_enc_path=args.audio_enc_path,
            gpu_id=self.gpu_id)
        self.w2v_extractor.warm_up()

        self.a2m = Audio2Flame(args.a2m_configs)
        self.a2m.load_state_dict(torch.load(args.a2m_model_path,
            map_location=torch.device(args.device)))
        self.a2m = self.a2m.to(self.device)
        self.a2m.eval()

        self.identity = np.load(os.path.join(args.model_path, "identity.npy"))
        self.identity = torch.FloatTensor(self.identity).to(device=args.device)

        self.data_dir = self.args.source_path
        self.dataset = self.create_init_dataset()
        self.dummy_frame = copy.deepcopy(self.dataset.output_list[0])

        self.face_gaussians = f_gaussian_model.GaussianModel(args.m2v_configs.sh_degree) \

        self.face_gaussians.create_from_face(self.dummy_frame, args.m2v_configs, 
            args.m2v_configs.camera_extent)
        mouth_file0 = args.m2v_configs.mouth_up_file
        mouth_file1 = args.m2v_configs.mouth_down_file

        # Usually not such txt file, use default value
        mouth_offsetfile = os.path.join(args.source_path, "offset.txt")
        if os.path.exists(mouth_offsetfile):
            mouth_offset = np.loadtxt(mouth_offsetfile, dtype=np.float32)
        else:
            mouth_offset = np.array([3.3226e-4, 2.29566e-3, -1.21933e-3], dtype=np.float32)

        self.mouth_gaussians_up = mouth_model.GaussianModel(args.m2v_configs.sh_degree, 0) # back of head only
        self.mouth_gaussians_down = mouth_model.GaussianModel(args.m2v_configs.sh_degree, 1) # jaw

        self.mouth_gaussians_up.create_from_face(mouth_file0, mouth_offset, args.m2v_configs, 
            args.m2v_configs.camera_extent)
        self.mouth_gaussians_down.create_from_face(mouth_file1, mouth_offset, args.m2v_configs, 
            args.m2v_configs.camera_extent)

        # playing seq from dataloader
        self.loader = iter(self.dataset)
        # self.gaussians.eval()
        self.audio_sample_rate = args.audio_sample_rate
        self.video_fps = args.video_fps
        self.audio_chunk_dur = args.audio_chunk_dur # 40ms * 4
        self.buffer_size = args.buffer_size # sil pad at the end of audio sentece
        # current status, either speaking or pause
        self.status = State.SPEAKING

        # TODO Replace with sil expr
        sil_feat = np.repeat(np.load(args.sil_feat_path), 8, axis=0) # [8, 29, 16] for GaussianTalker
        self.sil_feat = torch.from_numpy(sil_feat).to(self.device)
        #post process for different character
        self.character_dict = yaml.safe_load(open(args.post_process_fn, "r"))
        self.character = self.character_dict[args.character]
        print(f'character : {self.character}')
        if args.bc:
            self.bg_file = os.path.join(args.model_path, 'bc.jpg')
            self.bc = Image.open(self.bg_file).convert("RGBA")
        else:
            self.bc = None
        self.compositor = ImagePostprocessor(character=self.character, bc=self.bc)

        ## Generate rigid transfer according to anchor points on the back of the head
        # used to transfer upper teeth

        fix_checkpoint = os.path.join(args.m2v_configs.model_path,"fix_chkpnt.pth")
        (model_params, first_iter) = torch.load(fix_checkpoint)
        self.face_gaussians.restore(model_params, args.m2v_configs)

        fix_checkpoint2 = os.path.join(args.m2v_configs.model_path,"acc.npy")
        self.face_gaussians.load_acc_dict(fix_checkpoint2)

        mouth_checkpoint0 = os.path.join(args.m2v_configs.model_path, "mouth0_chkpnt.pth")
        (model_params, first_iter) = torch.load(mouth_checkpoint0)
        self.mouth_gaussians_up.restore(model_params, args.m2v_configs)
        #
        mouth_checkpoint1 = os.path.join(args.m2v_configs.model_path, "mouth1_chkpnt.pth")
        (model_params, first_iter) = torch.load(mouth_checkpoint1)
        self.mouth_gaussians_down.restore(model_params, args.m2v_configs)

        s_t = time.perf_counter()


        # prepare M2V vertices
        # self.vertices0 = f_transforms.get_rest_pose_vertices(self.face_gaussians, self.dummy_frame, args.m2v_configs)

        ## Generate blendshape consistency scalar
        f_transforms.get_expr_consistency_face(self.face_gaussians, self.dummy_frame, mask_function, args.m2v_configs, ignore_neck=True)
        ## Generate deformation transfers for each expression blendshape
        f_transforms.get_expr_rot(self.face_gaussians, self.dummy_frame, args.m2v_configs, light=True)
        ## Get pose blendshapes and eyelid blendshapes
        f_transforms.get_pose_tensor(self.face_gaussians, args.m2v_configs)

        # TODO MOVE to inference:
        
        # Will be used to generate rigid transfer according to anchor points on the back of the head
        # used to transfer upper teeth
        self.points_neutral, self.back_head_vertex_idx = f_transforms.rigid_transfer_init(self.dataset, self.face_gaussians, args.m2v_configs)
        # used to transfer lower teeth
        self.jawTrans0 = f_transforms.rigid_transfer_for_mouth2_init(self.dataset, self.face_gaussians, args.m2v_configs)
        ## Will be used to get joints and joint transfers for each frame.
        self.J_transformed0, self.A0 = f_transforms.from_mesh_to_prepare_point(self.dataset, self.face_gaussians, args.m2v_configs)


        self.gaussians = [self.face_gaussians, self.mouth_gaussians_up, self.mouth_gaussians_down]

        bg_color = [1,1,1] if args.m2v_configs.white_bkgd else [0, 0, 0]
        self.background = torch.tensor(bg_color, dtype=torch.float32, device=self.device)

        self.seq_dataset = self.dataset.output_list

        # for full image mode 
        self.use_full_image = args.use_full_image or False
        self.start_w = args.start_w
        self.start_h = args.start_h

        self.tmp_audios = []
        self.rollback = None

    def is_speaking(self):
        return self.status == State.SPEAKING

    def pause_talk(self):
        self.w2v_extractor.pause_talk()
        self.status = State.PAUSE
    
    def start_talk(self):
        self.status = State.SPEAKING

    @property
    def chunk_dur(self):
        return self.w2v_extractor.chunk_dur

    @property
    def sample_rate(self):
        return self.w2v_extractor.sample_rate

    def create_init_dataset(self):
        dataset = FaceDataset(driven_dir=self.args.m2v_configs.source_path)
        dataset.prepare_data(reside_image_on_gpu=self.args.m2v_configs.reside_image_on_gpu, 
                            device=self.args.m2v_configs.data_device)
        return dataset

    # def create_init_dataset(self):
    #     scene = Scene(self.model_params, self.gaussians, model_path=self.model_path, 
    #                   load_iteration=self.iteration)
    #     dataset = scene.getCustomCameras().dataset
    #     return dataset

    def put_audio_frame(self, audio_chunk):
        # 16kHz, 40ms PCM
        self.w2v_extractor.put_audio_frame(audio_chunk)

    def read_wav(self, wav_file_path):
        audio_sample_rate, audio = wavfile.read(wav_file_path)
        if audio.ndim != 1:
            logger.info("Audio has multiple channels, the first channel is used")
            audio = audio[:, 0]

        if audio_sample_rate != self.w2v_extractor.sample_rate:
            logger.info(f"[WARN] audio sample rate is {audio_sample_rate}, "
                        f"resampling into {self.w2v_extractor.sample_rate}.")
            audio = resampy.resample(x=audio, sr_orig=sample_rate, 
                                      sr_new=self.w2v_extractor.sample_rate)
        return audio, self.w2v_extractor.sample_rate


    def test_step(self, loop=None, audio_track=None, video_track=None):
        """ 
        4 Single-frames rendering
        """
        # hold the aud ds feature, but won't use it
        # TODO update audio2motion model
        aud_f, feat_status = self.w2v_extractor.get_next_feat()
        aud_f = aud_f.unsqueeze(0)
        # # # TODO handle silice with sil expr
        # if feat_status == State.SPEAKING.value:
        #     aud_f = aud_f.unsqueeze(0)
        # else:
        #     aud_f  = aud_f.unsqueeze(0) # TODO: double check 2.0 here
       

        # for i in range(aud_f.shape[1]):
            # print(f"i: {i}")
            # n = self.w2v_extractor.output_queue.qsize()
            # print(f"queue length: {n}")

                                               
        expr_param, jaw_param = self.a2m.predict_stream(aud_f, self.identity)

        # jaw_param[:,0] = jaw_param[:,0] - 0.028
        # print(f"jaw {jaw_param}")
        # #################################################################################

        # raw_audio = []
        # # send audio context frames
        # for i in range(aud_f.shape[0]):
        #     frame_chunk, audiotype1 = self.w2v_extractor.get_audio_out()
        #     # self.tmp_audios.append(frame_chunk)
        #     raw_audio.append(frame_chunk)
        #     half_chunk = self.w2v_extractor.chunk // 2
        #     for i in range(2):
        #         frame = frame_chunk[i*half_chunk:(i+1)*half_chunk]
        #         ## Only support WebRTC
        #         frame = (frame * 32768).astype(np.int16)
        #         new_frame = AudioFrame(format='s16', layout='mono', 
        #                             samples=frame.shape[0])
        #         new_frame.planes[0].update(frame.tobytes())
        #         new_frame.sample_rate = self.audio_sample_rate
        #         asyncio.run_coroutine_threadsafe(audio_track._queue.put(new_frame), 
        #                                         loop)
        # # if len(self.tmp_audios) >= 300:
        # #     # torch.save(self.tmp_feat, "./tmp/wav_feat1.pt")
        # #     tmp_audios = np.ravel(self.tmp_audios)
        # #     np.save("./tmp/audio2.npy", tmp_audios)
        # #     sf.write("./tmp/audio2.wav", tmp_audios, 16000, subtype="PCM_16")           


        # ### DEBUG HARDCODE
        # inputs = np.concatenate(raw_audio)
        # if self.rollback is None:
        #     self.rollback = np.zeros(self.w2v_extractor.rollback_size, dtype=np.float32) 
        # expand_inputs = np.concatenate([self.rollback, inputs])
        # print(f"expand_inputs shape!!!")
        # print(expand_inputs.shape)
        # wav2vec_feats = self.w2v_extractor.extract_audio_feats(expand_inputs)

        # self.rollback = inputs[-self.w2v_extractor.rollback_size:].copy() 
        # # TODO loop 4 frames:
        # print("w2v shape")
        # print(wav2vec_feats.shape)
        # expr_param, jaw_param = self.a2m.predict_stream(wav2vec_feats.unsqueeze(0), self.identity)
        #################################################################################

        jaw_mtx = axis_angle_to_matrix(jaw_param)
        jaw = matrix_to_rotation_6d(jaw_mtx)
        # if self.jaw is None:
        #     self.jaw = jaw[[0]]
        #     self.exp = expr_param[[0]]

        for i in range(aud_f.shape[1]):
            # print(f"rander i {i}")
            try:
                data = next(self.loader)
            except StopIteration:
                # reverse the seq when it hits the end
                    # from N to 0
                self.dataset.reverse()
                self.loader = iter(self.dataset)
                data = next(self.loader)
            # print(expr_param.shape)
            # print(jaw.shape)
            # print("Prior exp")
            # print(data.exp)
            # print(data.jaw.shape)
            data.exp = expr_param[[i],:]
            data.jaw = jaw[[i],:]

            # data.exp = self.exp.copy()
            # data.jaw = self.jaw.copy()
            # print("Post exp")
            # print(data.exp)

            self.face_gaussians.prepare_merge(data)

            data.J_transformed, data.A, data.A_diff = f_transforms.from_mesh_to_point_stream(data, self.face_gaussians,
                self.A0, self.dummy_frame, self.args.m2v_configs)
            self.face_gaussians.prepare_xyz(data, self.args.m2v_configs)

            data.rjawTrans, data.rjawTransN = f_transforms.rigid_transfer_for_mouth2_stream(data, self.jawTrans0,
                self.face_gaussians, self.dummy_frame, self.args.m2v_configs)
            data.frameR, data.framet, data.frameNR = f_transforms.rigid_transfer_stream(data, self.points_neutral,
                self.back_head_vertex_idx, self.face_gaussians, self.dummy_frame, self.args.m2v_configs)
            self.mouth_gaussians_up.prepare_xyz(data, self.args.m2v_configs)
            self.mouth_gaussians_down.prepare_xyz(data, self.args.m2v_configs)

            rendering = f_renderer.render_alpha(data, self.gaussians, self.args.m2v_configs, self.background)
            image = rendering['render'].permute(1,2,0)
            image = to_image(image) #rgb
            
            alpha0 = rendering['alpha0'] 
            #red_mask: directly get alpha0, so don't need to find the red mask by myself
            alpha_image = torch.stack([alpha0, torch.zeros_like(alpha0), torch.zeros_like(alpha0)],dim=-1)
            alpha_image = to_image(alpha_image)
            alpha0 = alpha0.cpu().detach().numpy()
            # print(alpha0.shape)
            full_image0 = copy.deepcopy(image)
            #TODO: add postprocess code here#
            #input: original image, full_image, predict_image_mask(alpha0)
            #return data type np.asarray(x,dtype=np.uint8)
            #original_image: data.original_image
            #predict_image: image
            #!!!!red mask: alpha0 -> need to convert from tensor to np
            if self.character['bbox'] !=[]:
                post_start = time.time()
                full_image = self.compositor.complex_composite_1(full_image0, alpha0, data.original_image, bbox=self.character['bbox'], blend=True)
                # print(f'post process total duration: {time.time() - post_start}')
            else:
                #need to change to torso algorithm
                post_start = time.time()
                full_image = self.compositor.complex_composite_torso(full_image0, alpha0,
                                                                     data.original_image, self.bc, data.torso_image)
                # print(f'post process total duration: {time.time() - post_start}')
                
            new_frame = VideoFrame.from_ndarray(full_image, format="rgb24")
            asyncio.run_coroutine_threadsafe(video_track._queue.put(new_frame), loop)
            if feat_status == State.SPEAKING.value:
                current_time_audio = datetime.now()
                print(f"#####time to generate {i+1}th frame",
                    current_time_audio.strftime('%Y-%m-%d %H:%M:%S,%f')[:-3])
            # add audio
            frame_chunk, audiotype1 = self.w2v_extractor.get_audio_out()
            # print("ckpt1")
            # self.tmp_audios.append(frame_chunk)
            half_chunk = self.w2v_extractor.chunk // 2
            for i in range(2):
                frame = frame_chunk[i*half_chunk:(i+1)*half_chunk]
                ## Only support WebRTC
                frame = (frame * 32768).astype(np.int16)
                new_frame = AudioFrame(format='s16', layout='mono', 
                                    samples=frame.shape[0])
                new_frame.planes[0].update(frame.tobytes())
                new_frame.sample_rate = self.audio_sample_rate
                asyncio.run_coroutine_threadsafe(audio_track._queue.put(new_frame), 
                    loop)
    #     #    logger.info(f"Speaking mode... Video qsize: {video_track._queue.qsize()}")
            
    #     asyncio.run_coroutine_threadsafe(video_track._queue.put(new_frame), loop)

    # def test_step(self, loop=None, audio_track=None, video_track=None):
    #     """
    #     Single-frame rendering
    #     """
    #     try:
    #         data = next(self.loader)
    #     except StopIteration:
    #         # reverse the seq when it hits the end
    #         self.reach_end_count += 1
    #         if self.reach_end_count % 2 == 1:
    #             # from N to 0
    #             self.loader = iter(self.dataset[::-1])
    #         else:
    #             # from 0 to N
    #             self.loader = iter(self.dataset)
    #         data = next(self.loader)

    #     aud_f, feat_status = self.ds_extractor.get_next_feat()
    #     if feat_status == State.SPEAKING.value:
    #         data.aud_f = aud_f
    #     else:
    #         data.aud_f = self.sil_feat.clone()
        
    #     #send audio
    #     frame_chunk, audiotype1 = self.ds_extractor.get_audio_out()
    #     half_chunk = self.ds_extractor.chunk // 2
    #     for i in range(2):
    #         frame = frame_chunk[i*half_chunk:(i+1)*half_chunk]
    #         ## Only support WebRTC
    #         frame = frame.astype(np.int16)
    #         new_frame = AudioFrame(format='s16', layout='mono', 
    #                                samples=frame.shape[0])
    #         new_frame.planes[0].update(frame.tobytes())
    #         new_frame.sample_rate = self.audio_sample_rate
    #         asyncio.run_coroutine_threadsafe(audio_track._queue.put(new_frame), 
    #                                          loop)
            
    #     #推理视频+贴回
    #     with torch.no_grad():
    #         output = render_from_batch([data], self.gaussians, self.pipeline, 
    #                                    random_color=False, stage='fine',
    #                                    batch_size=1, 
    #                                    visualize_attention=False, 
    #                                    only_infer=True)
    #     image = tensor_to_image(output["rendered_image_tensor"])
    #     image = image.astype(np.uint8)
    #     # full image mode
    #     if self.use_full_image:
    #         height, width = image.shape[:2]
    #         full_image = data.full_image.copy()
    #         full_image[self.start_h:self.start_h+height, 
    #                    self.start_w:self.start_w+width, :] = image[:, :, :]
    #     else:
    #         full_image = image
  
    #     new_frame = VideoFrame.from_ndarray(full_image, format="rgb24")
    #     #if feat_status == State.SPEAKING.value:
    #     #    logger.info(f"Speaking mode... Video qsize: {video_track._queue.qsize()}")
            
    #     asyncio.run_coroutine_threadsafe(video_track._queue.put(new_frame), loop)

    def render(self, quit_event, loop=None, audio_track=None, video_track=None):
        """
        Render the video + audio outputs
        """
        count = 0
        totaltime = 0
        _starttime = time.perf_counter()
        _totalframe = 0

        while not quit_event.is_set(): #todo
            # update texture every frame
            # audio stream thread...
            t = time.perf_counter()
            # run 1 ASR steps (audio is at 25FPS, video is at 25FPS)
            # context size step
            for _ in range(self.w2v_extractor.context_size):
                self.w2v_extractor.run_step()
            self.test_step(loop, audio_track, video_track)
            diff = (time.perf_counter() - t)
            # logger.info(f"**********---diff: {diff}")
            totaltime += diff
            count += 1 
            _totalframe += 1
            if count == 100:
                logger.info(f"---actual avg infer fps***:{4*count/totaltime:.4f}")
                count = 0
                totaltime = 0
            if video_track._queue.qsize() >= 5:
                time.sleep(0.04 * video_track._queue.qsize() * 0.8)
        
        logger.warning('GS thread stop')

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        pass

    def save_output(self, render_path, wav_path, image_tensor):
        """
        Save output as video mp4 file.
        """
        os.makedirs(render_path, exist_ok=True)
        # video without audio
        basename = wav_path.split('/')[-1][:-4]
        tmp_path = os.path.join(render_path, f"tmp_{basename}.mp4")
        out_fn = os.path.join(render_path, f"final_{basename}.mov")
        write_frames_to_video(tensor_to_image(image_tensor), 
                              tmp_path, fps=self.video_fps)
        
        cmd = f"ffmpeg -loglevel quiet -y -i {tmp_path} -i "\
              f"{wav_path} -c:v copy -c:a aac {out_fn}"
        os.system(cmd)
        os.remove(tmp_path)
        return out_fn


def write_frames_to_video(frames, path, codec='mp4v', fps=25):
    fourcc = cv2.VideoWriter_fourcc(*codec)
    video = cv2.VideoWriter(path, fourcc, fps, 
                            (frames[0].shape[1], frames[0].shape[0]))

    for frame in frames:
        video.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    video.release()
    return


def tensor_to_image(tensor, normalize=True):
    if torch.is_tensor(tensor):
        image = tensor.detach().cpu().numpy().squeeze()
    else:
        image = tensor
        
    if normalize:
        image = 255 * image
        image = image.clip(0, 255).astype(np.uint8)

    if len(image.shape) == 3:
        image = image.transpose(1, 2, 0)
    elif len(image.shape) == 4:
        image = image.transpose(0, 2, 3, 1)
    return image        


def compile_args(config_yaml_fn):
    # cmdline args
    with open(config_yaml_fn, "r") as reader:
        input_config = yaml.safe_load(reader)
    args = Namespace(**input_config)
    logger.info(args)
    # combine args with model config args
    # args = get_combined_args(args)

    if args.m2v_config_fn:
        with open(args.m2v_config_fn, "r") as m2v_f:
          m2v_config = yaml.safe_load(m2v_f)  
        args.m2v_configs = Namespace(**m2v_config)

    if args.a2m_config_fn:
        with open(args.a2m_config_fn, "r") as a2m_f:
          a2m_config = yaml.safe_load(a2m_f)  
        args.a2m_configs = Namespace(**a2m_config)
        # config = mmcv.Config.fromfile(args.configs)
        # args = merge_hparams(args, config)

    return args


def mask_function(x,args):
    max_displacement_of_blendshape0 = 0.005703532602638
    max_displacement_of_blendshape49 = 0.000237277025008
    threshold = max_displacement_of_blendshape49 * 0.1
    L = torch.sqrt(torch.clamp(torch.sum(x * x, dim=1),1e-18,None))
    y = torch.clamp((L-threshold) / (max_displacement_of_blendshape0 - threshold),0,None)
    return y

def to_image(x):
    if isinstance(x,torch.Tensor):
        x = x.cpu().detach().numpy()
    x = np.clip(np.round(x * 255.),0.,255.) 
    return np.asarray(x,dtype=np.uint8)


def save_to_wav(audio_buffer, output_path, sample_rate=24000, channel=1, 
                sample_size=2):
    """
    Save audio bytes data to wave file.
    """
    num_frames = len(audio_buffer.getvalue()) // sample_size
    # Convert the bytearray to a NumPy array (optional for processing)
    # audio_np = np.frombuffer(audio_data, dtype=np.int16)

    # Write the audio data to a WAV file
    with wave.open(output_path, 'wb') as wav_file:
        wav_file.setnchannels(channel)
        wav_file.setsampwidth(sample_size)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_buffer.getvalue())
    return output_path


if __name__ == "__main__":
    # main program
    gstk_config_fn = "./gstk2/inference_config2b.yaml"
    gs_render = GSRender(gstk_config_fn)

    # test case
    custom_wavs = ["./gstk/test_data/openai_answer0.wav"]
    output_dirs = ["./gstk/results/openai_answer0"]
    for wav_path, out_dir in zip(custom_wavs, output_dirs):
        logger.info(f"*** wav path: {wav_path}")
        
        gs_render.read_wav(wav_path)
        # gs_render.test_step(audio_track=wav_path,)
