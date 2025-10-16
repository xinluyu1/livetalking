/**
 * Running a local relay server will allow you to hide your API key
 * and run custom logic on the server
 *
 * Set the local relay server address to:
 * REACT_APP_LOCAL_RELAY_SERVER_URL=http://localhost:8081
 *
 * This will also require you to set OPENAI_API_KEY= in a `.env` file
 * You can run it with `npm run relay`, in parallel with `npm start`
 */

import { useEffect, useRef, useCallback, useState } from 'react';

import { RealtimeClient } from '@openai/realtime-api-beta';
import { ItemType } from '@openai/realtime-api-beta/dist/lib/client.js';
import { WavRecorder, WavStreamPlayer } from '../lib/wavtools/index.js';
import { instructions } from '../utils/conversation_config.js';

import { WavRenderer } from '../utils/wav_renderer';
import { X, Zap,} from 'react-feather';
import { Button } from '../components/button/Button';
import { Toggle } from '../components/toggle/Toggle';
import { Video } from '../components/video/Video';

import './ConsolePage.scss';


// 1) OpenAI RealTime API (Real-time chat mode)
const LOCAL_RELAY_SERVER_URL = process.env.REACT_APP_LOCAL_RELAY_SERVER_URL || "ws://172.20.2.232:3000";
// 2) Streaming audio to Real-Time VB service
const VIRTUAL_SERVER_URL = process.env.REACT_APP_VIRTUAL_SERVER_URL || "ws://172.20.2.232:8082/stream_audio";
// 3) Output media via WebRTC protocol
const RTC_URL = process.env.REACT_APP_RTC_URL || "http://172.20.2.232:1985/rtc/v1/whep/?app=live&stream=livestream";

/**
 * Type for result from get_weather() function call
 */
interface Coordinates {
  lat: number;
  lng: number;
  location?: string;
  temperature?: {
    value: number;
    units: string;
  };
  wind_speed?: {
    value: number;
    units: string;
  };
}

/**
 * Type for all event logs
 */
interface RealtimeEvent {
  time: string;
  source: 'client' | 'server';
  count?: number;
  event: { [key: string]: any };
}

function formatTimetamp(date: any){
  // get the date components
    const  year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const day = String(date.getDate()).padStart(2, '0');
    const hours = String(date.getHours()).padStart(2, '0');
    const minutes = String(date.getMinutes()).padStart(2, '0');
    const seconds = String(date.getSeconds()).padStart(2, '0');
    const milliseconds = String(date.getMilliseconds()).padStart(3, '0');

    // Combine into final format
    return `${year}-${month}-${day} ${hours}:${minutes}:${seconds},${milliseconds}`;
}
export function ConsolePage() {
  /**
   * Ask user for API Key
   * If we're using the local relay server, we don't need this
   */
  const apiKey = process.env.REACT_APP_OPENAI_API_KEY;
  
  let virtualChannel: WebSocket | undefined;
  let sendStatus: string = 'completed';
  let isPlaying: boolean = false;
  let sdk: any = null;
  let openId: string = '';
  /**
   * Instantiate:
   * - WavRecorder (speech input)
   * - WavStreamPlayer (speech output)
   * - RealtimeClient (API client)
   */
  const wavRecorderRef = useRef<WavRecorder>(
    new WavRecorder({ sampleRate: 24000 })
  );
  const wavStreamPlayerRef = useRef<WavStreamPlayer>(
    new WavStreamPlayer({ sampleRate: 24000 })
  );
  const clientRef = useRef<RealtimeClient>(
    new RealtimeClient(
      LOCAL_RELAY_SERVER_URL
        ? { url: LOCAL_RELAY_SERVER_URL }
        : {
            apiKey: apiKey,
            dangerouslyAllowAPIKeyInBrowser: true,
          }
    )
  );

  /**
   * References for
   * - Rendering audio visualization (canvas)
   * - Autoscrolling event logs
   * - Timing delta for event log displays
   */
  const clientCanvasRef = useRef<HTMLCanvasElement>(null);
  const serverCanvasRef = useRef<HTMLCanvasElement>(null);
  const eventsScrollHeightRef = useRef(0);
  const eventsScrollRef = useRef<HTMLDivElement>(null);
  const startTimeRef = useRef<string>(new Date().toISOString());

  /**
   * All of our variables for displaying application state
   * - items are all conversation items (dialog)
   * - realtimeEvents are event logs, which can be expanded
   * - memoryKv is for set_memory() function
   * - coords, marker are for get_weather() function
   */
  const [items, setItems] = useState<ItemType[]>([]);
  const [realtimeEvents, setRealtimeEvents] = useState<RealtimeEvent[]>([]);
  const [expandedEvents, setExpandedEvents] = useState<{
    [key: string]: boolean;
  }>({});
  const [isConnected, setIsConnected] = useState(false);
  const [canPushToTalk, setCanPushToTalk] = useState(true);
  const [isRecording, setIsRecording] = useState(false);
  const [memoryKv, setMemoryKv] = useState<{ [key: string]: any }>({});
  const [coords, setCoords] = useState<Coordinates | null>({
    lat: 37.775593,
    lng: -122.418137,
  });
  const [marker, setMarker] = useState<Coordinates | null>(null);

  const [srcObject, setSrcObject] = useState<MediaStream | null>(null);

  /**
   * Utility for formatting the timing of logs
   */
  const formatTime = useCallback((timestamp: string) => {
    const startTime = startTimeRef.current;
    const t0 = new Date(startTime).valueOf();
    const t1 = new Date(timestamp).valueOf();
    const delta = t1 - t0;
    const hs = Math.floor(delta / 10) % 100;
    const s = Math.floor(delta / 1000) % 60;
    const m = Math.floor(delta / 60_000) % 60;
    const pad = (n: number) => {
      let s = n + '';
      while (s.length < 2) {
        s = '0' + s;
      }
      return s;
    };
    return `${pad(m)}:${pad(s)}.${pad(hs)}`;
  }, []);

  /**
   * When you click the API key
   */
  const resetAPIKey = useCallback(() => {
    const apiKey = prompt('OpenAI API Key');
    if (apiKey !== null) {
      localStorage.clear();
      localStorage.setItem('tmp::voice_api_key', apiKey);
      window.location.reload();
    }
  }, []);

  /**
   * Connect to conversation:
   * WavRecorder taks speech input, WavStreamPlayer output, client is API client
   */
  const connectConversation = useCallback(async () => {
    try {
      const client = clientRef.current;
      const wavRecorder = wavRecorderRef.current;
      const wavStreamPlayer = wavStreamPlayerRef.current;
      // Set state variables
      startTimeRef.current = new Date().toISOString();
      setRealtimeEvents([]);
      setItems(client.conversation.getItems());
      // Can set parameters ahead of connecting
      client.updateSession({ voice: 'shimmer' });
      // alloy, ash, ballad, coral, echo, sage, shimmer, verse
      // Connect to virtual being server
      await virtualConnect();
  
      // Connect to microphone
      await wavRecorder.begin();
  
      // Connect to audio output
      await wavStreamPlayer.connect();
  
      // Connect to realtime API
      await client.connect();
      
      setIsConnected(true);

      client.sendUserMessageContent([
        {
          type: `input_text`,
          text: `你好`,
        },
      ]);
  
      if (client.getTurnDetectionType() === 'server_vad') {
        await wavRecorder.record((data) => client.appendInputAudio(data.mono));
      }
    } catch(err) {
      console.error(err);
      disconnectConversation();
      alert('服务异常，请稍后重试');
    }
  }, []);

  /**
   * Disconnect and reset conversation state
   */
  const disconnectConversation = useCallback(async () => {
    setIsConnected(false);
    setRealtimeEvents([]);
    setItems([]);
    setMemoryKv({});
    setCoords({
      lat: 37.775593,
      lng: -122.418137,
    });
    setMarker(null);

    const client = clientRef.current;
    client.disconnect();
    
    const wavRecorder = wavRecorderRef.current;
    await wavRecorder.end();

    const wavStreamPlayer = wavStreamPlayerRef.current;
    await wavStreamPlayer.interrupt();

    // Disconnect to virtual being server
    virtualDisconnect();
    // Stop play SRS stream
    stopPlay();
  }, []);

  const deleteConversationItem = useCallback(async (id: string) => {
    const client = clientRef.current;
    client.deleteItem(id);
  }, []);

  /**
   * In push-to-talk mode, start recording
   * .appendInputAudio() for each sample
   */
  const startRecording = async () => {
    setIsRecording(true);
    const client = clientRef.current;
    const wavRecorder = wavRecorderRef.current;
    const wavStreamPlayer = wavStreamPlayerRef.current;
    const trackSampleOffset = await wavStreamPlayer.interrupt();
    if (trackSampleOffset?.trackId) {
      const { trackId, offset } = trackSampleOffset;
      await client.cancelResponse(trackId, offset);
    }
    await wavRecorder.record((data) => client.appendInputAudio(data.mono));
  };

  /**
   * In push-to-talk mode, stop recording
   */
  const stopRecording = async () => {
    setIsRecording(false);
    const client = clientRef.current;
    const wavRecorder = wavRecorderRef.current;
    await wavRecorder.pause();
    client.createResponse();
  };

  /**
   * Switch between Manual <> VAD mode for communication
   */
  const changeTurnEndType = async (value: string) => {
    const client = clientRef.current;
    const wavRecorder = wavRecorderRef.current;
    if (value === 'none' && wavRecorder.getStatus() === 'recording') {
      await wavRecorder.pause();
    }
    client.updateSession({
      turn_detection: value === 'none' ? null : { type: 'server_vad' },
    });
    if (value === 'server_vad' && client.isConnected()) {
      await wavRecorder.record((data) => client.appendInputAudio(data.mono));
    }
    setCanPushToTalk(value === 'none');
  };

  /**
   * Virtual being server channel connect
   */
  const virtualConnect = async() => {
    return new Promise((resolve, reject) => {
      virtualChannel = new WebSocket(VIRTUAL_SERVER_URL); 
      virtualChannel.onopen = function(evt) {
        console.log('%c Virtual being server websocket connected.','color: green');
        resolve(evt);
      }; 
      virtualChannel.onclose = function(evt) {
        const client = clientRef.current;
        console.log('%c Virtual being server websocket disconnected.','color: blue');
        console.warn(evt);
        console.log('isConnected && sendStatus === completed: ', client.isConnected(), sendStatus)
        if (client.isConnected() && sendStatus === 'completed') { // 当前后台在接收完音频数据后就会断开连接，所以针对这种情况做重连
          virtualConnect();
        }
      }; 
      virtualChannel.onmessage = function(evt) { 
        console.log('Virtual being server websocket received message.');
      }; 
      virtualChannel.onerror = function(evt) {
        console.log('%c Virtual being server websocket received error.','color: red')
        console.error(evt);
        reject(evt);
      };
    });
  }

  /**
   * Virtual being server channel disconnect
   */
  const virtualDisconnect = () => {
    virtualChannel?.close();
  }

  /**
   * start send audio buffer
   */
  const sendStart = async(id: string) => {
    const params = JSON.stringify({
      id, // 取自openai的id，用于识别是否同一通会话
      sample_rate: 24000,
      channel: 1,
      sample_size: 16,
      timestamp: Date.now(),
      sendStatus: 'in_progress', // in_progress表示传输开始，completed表示传输结束
    });
    virtualChannel?.send(params); // 发送开始信令
    if (unit16.length > 0) sendBytes(); // 有缓存数据时，立即发送音频数据
    if (isPlaying === false) startPlay(); // 开始播放
    sendStatus = 'in_progress'; // 表示传输中
    openId = id;
  }

  /**
   * send audio buffer
   */
  let unit16: Uint16Array = new Uint16Array(0);
  const int16Array2Float32Array = (int16Array: Int16Array) => {
    var data = int16Array;
    var len = data.length, i = 0;
    var dataAsFloat32Array = new Float32Array(len);

    while(i < len){
        dataAsFloat32Array[i] = convert(data[i++]);
    }
    function convert(n:any) {
        var v = n < 0 ? n / 32768 : n / 32767;       // convert in range [-32768, 32767]
        return Math.max(-1, Math.min(1, v)); // clamp
    }
    return dataAsFloat32Array
  }
  const float32Array2Uint16Array = (float32Array: Float32Array) => {
    var data = float32Array;
    var len = data.length, i = 0;
    var dataAsUint16Array = new Int16Array(len);

    while(i < len){
        dataAsUint16Array[i] = convert(data[i++]);
    }
    function convert(n: any) {
        var v = n < 0 ? n * 32768 : n * 32767;       // convert in range [-32768, 32767]
        return Math.max(-32768, Math.min(32768, v)); // clamp
    }
    return dataAsUint16Array
  }
  const add16BitPCM = (arrayBuffer: Int16Array | ArrayBuffer) => {
    let buffer;
    if (arrayBuffer instanceof Int16Array) {
      buffer = arrayBuffer;
    } else if (arrayBuffer instanceof ArrayBuffer) {
      buffer = new Int16Array(arrayBuffer);
    } else {
      throw new Error(`argument must be Int16Array or ArrayBuffer`);
    }
    // 后台需要接收bytes，前端对应的类型是Uint16Array
    unit16 = new Uint16Array([ ...unit16, ...float32Array2Uint16Array(int16Array2Float32Array(buffer)) ]);
    return buffer;
  }

  const chunkSize = 960*4; // 后台需要的chunk_size为：960*4
  const sendBytes = () => {
    while (unit16.length >= chunkSize) {
      const unit16Array = unit16.slice(0, chunkSize);
      unit16 = unit16.slice(chunkSize, unit16.length);
      virtualChannel?.send(unit16Array);
      setTimeout(() => { // 延时发送结束指令，确保所有音频数据先于结束指令到达
        console.log('send chunk sleep 160');
      }, 160);
    }
  }

  /**
   * stop send audio buffer
   */
  const sendComplete = (id: string) => {
    if (unit16.length > 0) { // 遗留数据
      virtualChannel?.send(unit16);
      unit16 = new Uint16Array(0);
    } 
    setTimeout(() => { // 延时发送结束指令，确保所有音频数据先于结束指令到达
      console.log('send completed');
      const params = JSON.stringify({
        id, // 取自openai的id，用于识别是否同一通会话
        timestamp: Date.now(),
        sendStatus: 'completed', // in_progress表示传输开始，completed表示传输结束
      });
      virtualChannel?.send(params);
      sendStatus = 'completed';
      openId = '';
    }, 100);
  }

  /**
   *  send interrupt
   */
  const sendInterrupt = () => {
    if (unit16.length > 0) { // 遗留数据
      virtualChannel?.send(unit16);
      unit16 = new Uint16Array(0);
    } 
    setTimeout(() => { // 延时发送结束指令，确保所有音频数据先于结束指令到达
      console.log('send interrupt');
      const params = JSON.stringify({
        id: openId, // 取自openai的id，用于识别是否同一通会话
        timestamp: Date.now(),
        sendStatus: 'interrupt', // in_progress表示传输开始，completed表示传输结束，interrupt表示中断
      });
      virtualChannel?.send(params);
      sendStatus = 'completed';
      openId = '';
    }, 100);
  }

  /**
   * start play SRS
   */
  const startPlay = () => {
    if (sdk) {
      sdk.close();
    }
    // @ts-ignore
    sdk = new SrsRtcWhipWhepAsync();
    setSrcObject(sdk.stream);

    sdk.play(RTC_URL)
      .then(() => {
        isPlaying = true;
      })
      .catch((reason: any) =>{
          sdk.close();
          console.error(reason);
          isPlaying = false;
          setSrcObject(null);
      });
  }


  /**
   * stop play SRS
   */
  const stopPlay = () => {
    if (sdk) {
      sdk.close();          
    }
    isPlaying = false;
    setSrcObject(null);
  }

  /**
   * Auto-scroll the event logs
   */
  useEffect(() => {
    if (eventsScrollRef.current) {
      const eventsEl = eventsScrollRef.current;
      const scrollHeight = eventsEl.scrollHeight;
      // Only scroll if height has just changed
      if (scrollHeight !== eventsScrollHeightRef.current) {
        eventsEl.scrollTop = scrollHeight;
        eventsScrollHeightRef.current = scrollHeight;
      }
    }
  }, [realtimeEvents]);

  /**
   * Auto-scroll the conversation logs
   */
  useEffect(() => {
    const conversationEls = [].slice.call(
      document.body.querySelectorAll('[data-conversation-content]')
    );
    for (const el of conversationEls) {
      const conversationEl = el as HTMLDivElement;
      conversationEl.scrollTop = conversationEl.scrollHeight;
    }
  }, [items]);

  /**
   * Set up render loops for the visualization canvas
   */
  useEffect(() => {
    let isLoaded = true;

    const wavRecorder = wavRecorderRef.current;
    const clientCanvas = clientCanvasRef.current;
    let clientCtx: CanvasRenderingContext2D | null = null;

    const wavStreamPlayer = wavStreamPlayerRef.current;
    const serverCanvas = serverCanvasRef.current;
    let serverCtx: CanvasRenderingContext2D | null = null;

    const render = () => {
      if (isLoaded) {
        if (clientCanvas) {
          if (!clientCanvas.width || !clientCanvas.height) {
            clientCanvas.width = clientCanvas.offsetWidth;
            clientCanvas.height = clientCanvas.offsetHeight;
          }
          clientCtx = clientCtx || clientCanvas.getContext('2d');
          if (clientCtx) {
            clientCtx.clearRect(0, 0, clientCanvas.width, clientCanvas.height);
            const result = wavRecorder.recording
              ? wavRecorder.getFrequencies('voice')
              : { values: new Float32Array([0]) };
            WavRenderer.drawBars(
              clientCanvas,
              clientCtx,
              result.values,
              '#0099ff',
              10,
              0,
              8
            );
          }
        }
        if (serverCanvas) {
          if (!serverCanvas.width || !serverCanvas.height) {
            serverCanvas.width = serverCanvas.offsetWidth;
            serverCanvas.height = serverCanvas.offsetHeight;
          }
          serverCtx = serverCtx || serverCanvas.getContext('2d');
          if (serverCtx) {
            serverCtx.clearRect(0, 0, serverCanvas.width, serverCanvas.height);
            const result = wavStreamPlayer.analyser
              ? wavStreamPlayer.getFrequencies('voice')
              : { values: new Float32Array([0]) };
            WavRenderer.drawBars(
              serverCanvas,
              serverCtx,
              result.values,
              '#009900',
              10,
              0,
              8
            );
          }
        }
        window.requestAnimationFrame(render);
      }
    };
    render();

    return () => {
      isLoaded = false;
    };
  }, []);

  /**
   * Core RealtimeClient and audio capture setup
   * Set all of our instructions, tools, events and more
   */
  useEffect(() => {
    // Get refs
    const wavStreamPlayer = wavStreamPlayerRef.current;
    const client = clientRef.current;

    // Set instructions
    client.updateSession({ instructions: instructions });
    // Set transcription, otherwise we don't get user transcriptions back
    client.updateSession({ input_audio_transcription: { model: 'whisper-1' } });

    // Add tools
    client.addTool(
      {
        name: 'set_memory',
        description: 'Saves important data about the user into memory.',
        parameters: {
          type: 'object',
          properties: {
            key: {
              type: 'string',
              description:
                'The key of the memory value. Always use lowercase and underscores, no other characters.',
            },
            value: {
              type: 'string',
              description: 'Value can be anything represented as a string',
            },
          },
          required: ['key', 'value'],
        },
      },
      async ({ key, value }: { [key: string]: any }) => {
        setMemoryKv((memoryKv) => {
          const newKv = { ...memoryKv };
          newKv[key] = value;
          return newKv;
        });
        return { ok: true };
      }
    );
    client.addTool(
      {
        name: 'get_weather',
        description:
          'Retrieves the weather for a given lat, lng coordinate pair. Specify a label for the location.',
        parameters: {
          type: 'object',
          properties: {
            lat: {
              type: 'number',
              description: 'Latitude',
            },
            lng: {
              type: 'number',
              description: 'Longitude',
            },
            location: {
              type: 'string',
              description: 'Name of the location',
            },
          },
          required: ['lat', 'lng', 'location'],
        },
      },
      async ({ lat, lng, location }: { [key: string]: any }) => {
        setMarker({ lat, lng, location });
        setCoords({ lat, lng, location });
        const result = await fetch(
          `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lng}&current=temperature_2m,wind_speed_10m`
        );
        const json = await result.json();
        const temperature = {
          value: json.current.temperature_2m as number,
          units: json.current_units.temperature_2m as string,
        };
        const wind_speed = {
          value: json.current.wind_speed_10m as number,
          units: json.current_units.wind_speed_10m as string,
        };
        setMarker({ lat, lng, location, temperature, wind_speed });
        return json;
      }
    );

    // handle realtime events from client + server for event logging
    client.on('realtime.event', (realtimeEvent: RealtimeEvent) => {
      setRealtimeEvents((realtimeEvents) => {
        const lastEvent = realtimeEvents[realtimeEvents.length - 1];
        if (lastEvent?.event.type === realtimeEvent.event.type) {
          // if we receive multiple events in a row, aggregate them for display purposes
          lastEvent.count = (lastEvent.count || 0) + 1;
          return realtimeEvents.slice(0, -1).concat(lastEvent);
        } else {
          return realtimeEvents.concat(realtimeEvent);
        }
      });
    });
    client.on('error', (event: any) => console.error(event));
    client.on('conversation.interrupted', async () => {
      console.warn('conversation.interrupted')
      const trackSampleOffset = await wavStreamPlayer.interrupt();
      sendInterrupt();
      if (trackSampleOffset?.trackId) {
        const { trackId, offset } = trackSampleOffset;
        await client.cancelResponse(trackId, offset);
        // 发送中断指令
        //sendInterrupt();
      }
    });
    client.on('conversation.updated', async ({ item, delta }: any) => {
      const items = client.conversation.getItems();
      if (item.role === 'assistant') {
        if (delta?.audio) {
          add16BitPCM(delta.audio);
          sendStatus === 'completed' ? await sendStart(item.id) : sendBytes();
        }
        if (item.status === 'completed' && item.formatted.audio?.length) {
          sendComplete(item.id);
          const now = new Date();
          console.log('conversion end time')
          console.log(formatTimetamp(now));
          
        }
      }
      setItems(items);
    });

    setItems(client.conversation.getItems());

    return () => {
      // cleanup; resets to defaults
      client.reset();
    };
  }, []);

  /**
   * Render the application
   */
  return (
    <div data-component="ConsolePage">
      <div className="content-main">
        <div className="content-logs">
          <div className="content-block events">
            <div className="content-block-body" ref={eventsScrollRef}>
              {
                srcObject ? <Video id="video_player" srcObject={srcObject} controls={true} autoPlay={true}/> : ''
              }
            </div>
          </div>
          <div className="content-block conversation">
            <div className="content-block-title">conversation</div>
            <div className="content-block-body" data-conversation-content>
              {!items.length && `awaiting connection...`}
              {items.map((conversationItem, i) => {
                return (
                  <div className="conversation-item" key={conversationItem.id}>
                    <div className={`speaker ${conversationItem.role || ''}`}>
                      <div>
                        {(
                          conversationItem.role || conversationItem.type
                        ).replaceAll('_', ' ')}
                      </div>
                      <div
                        className="close"
                        onClick={() =>
                          deleteConversationItem(conversationItem.id)
                        }
                      >
                        <X />
                      </div>
                    </div>
                    <div className={`speaker-content`}>
                      {/* tool response */}
                      {conversationItem.type === 'function_call_output' && (
                        <div>{conversationItem.formatted.output}</div>
                      )}
                      {/* tool call */}
                      {!!conversationItem.formatted.tool && (
                        <div>
                          {conversationItem.formatted.tool.name}(
                          {conversationItem.formatted.tool.arguments})
                        </div>
                      )}
                      {!conversationItem.formatted.tool &&
                        conversationItem.role === 'user' && (
                          <div>
                            {conversationItem.formatted.transcript ||
                              (conversationItem.formatted.audio?.length
                                ? '(awaiting transcript)'
                                : conversationItem.formatted.text ||
                                  '(item sent)')}
                          </div>
                        )}
                      {!conversationItem.formatted.tool &&
                        conversationItem.role === 'assistant' && (
                          <div>
                            {conversationItem.formatted.transcript ||
                              conversationItem.formatted.text ||
                              '(truncated)'}
                          </div>
                        )}
                      {conversationItem.formatted.file && (
                        <audio
                          src={conversationItem.formatted.file.url}
                          controls
                        />
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
          <div className="content-actions">
            <Toggle
              defaultValue={false}
              labels={['manual', 'vad']}
              values={['none', 'server_vad']}
              onChange={(_, value) => changeTurnEndType(value)}
            />
            <div className="spacer" />
            {isConnected && canPushToTalk && (
              <Button
                label={isRecording ? 'release to send' : 'push to talk'}
                buttonStyle={isRecording ? 'alert' : 'regular'}
                disabled={!isConnected || !canPushToTalk}
                onMouseDown={startRecording}
                onMouseUp={stopRecording}
              />
              
            )}
            <div className="spacer" />
            <Button
              label={isConnected ? 'disconnect' : 'connect'}
              iconPosition={isConnected ? 'end' : 'start'}
              icon={isConnected ? X : Zap}
              buttonStyle={isConnected ? 'regular' : 'action'}
              onClick={
                isConnected ? disconnectConversation : connectConversation
              }
            />
          </div>
        </div>
      </div>
    </div>
  );
}
