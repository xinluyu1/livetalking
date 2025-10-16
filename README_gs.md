# Documentation for Real-Time Virtual-Being Backend Service

This documentaion focuses on the workflow of the backend service when ```GaussianTalker``` model is enabled. The entry to this model is at ```./gsreal.py```.

## 1. Overall

Below is the workchart that depicts how our VB backend service works. It takes as inputs the streaming audio (PCM format), and it pushes the output streaming media (audio + video) to SRS via WebRTC protocol.

![Flow of VB backend service](./vb_backend.png)

The API of this service are detailed in the [Doc](https://docs.google.com/document/d/1B_12FT6c2YiL9mIu9oaeRGg18YfLZSO58wnWXqDfS0E/edit?tab=t.0#heading=h.uymj4s6fmr1v)

Additional parameters can be specified at the config file:

```
./gstk/inference_config.yaml
```

## 2. Related modules

Each component in the flowchart is detailed below.


### 2.0 Model initialization

The class of the GS model is defined at [GSRender](https://github.com/johnson1228/live_talking/blob/dev-ihchu/gsreal.py#L288). During initialization, it preloads GS model, and the [model data](https://github.com/johnson1228/live_talking/blob/dev-ihchu/gsreal.py#L356). The Dataset class to hold the model data is defined [here](https://github.com/johnson1228/live_talking/blob/main/gstk/scene/dataset.py#L22)


### 2.1 Inputs

The input audio must be with PCM format with a sample size of 16 bit (2 bytes). Since the audio feature extractor requires a sampling rate of 16kHz, any input audio with a different sampling rate will be resampled to 16kHz.

### 2.2 websocket audio handler

The audio handler is located at [./app.py](https://github.com/johnson1228/live_talking/blob/main/app.py#L162). First, it establishes a Websocket connection between the client and the server. Then it performs the following three steps:

- [Get info about the audio](https://github.com/johnson1228/live_talking/blob/main/app.py#L187-L242): the first piece of info (json string) should set ```sendStatus="in_progress"```, and it should include audio info like sampling rate, sampling size, etc.
- [Receive audio data](https://github.com/johnson1228/live_talking/blob/main/app.py#L245-L253): audio data are stored temporarily at [audio_buffer](https://github.com/johnson1228/live_talking/blob/main/app.py#L166)
- [Process audio data](https://github.com/johnson1228/live_talking/blob/main/app.py#L255-L258): the received audio data are normalized, e.g. resample the sampling rate to 16k Hz, and channel size to 1. Subsequently, they are put into the [input queue](https://github.com/johnson1228/live_talking/blob/main/gsreal.py#L57) to ensure that all the data are in a correct order.

### 2.3 rendering

The rendering process is done regularly by calling [render function](https://github.com/johnson1228/live_talking/blob/main/gsreal.py#L437). The control parameters like audio step size can be found [here](https://github.com/johnson1228/live_talking/blob/main/webrtc.py#L15-L20). 

Each time when the render function is called, it performs the following two steps:

- Audio feature extraction: the service retrieves input audio chunks from the input queue. If the input queue is empty (e.g. when the VB is not talking), it always returns a zero-value array corresponding to slient mode. That way, it ensures that output stream is "continuous". See [here](https://github.com/johnson1228/live_talking/blob/main/gsreal.py#L452). The step size of the audio features, and video frames is always 40ms (```FPS=25```)
- Single-frame rendering: The default batch size is 1. In this step, it first loads the current frame from [data loader](https://github.com/johnson1228/live_talking/blob/main/gsreal.py#L383-L394). Then it replaces ```aud_f array``` in that frame (default is zero-array) with the extracted audio feature. Next, [single-frame rendering](https://github.com/johnson1228/live_talking/blob/main/gsreal.py#L418-L422) is performed, where the audio-driven frame is rendered. Finally, the rendered video frame is put in the video track, while the audio chunk is put in the audio track. See [test_step](https://github.com/johnson1228/live_talking/blob/main/gsreal.py#L379)


### 2.4 Outputs

The outputs from the audio track and video track are regularly pushed to SRS service via WebRTC protocol. See [here](https://github.com/johnson1228/live_talking/blob/main/webrtc.py#L142)
