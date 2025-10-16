import asyncio
import aiohttp
import datetime
import json

async def send_audio(file_path):
    chunk_size = 3840
    async with aiohttp.ClientSession() as session:
        #async with session.ws_connect('ws://124.196.65.21:8082/stream_audio') as ws:
        async with session.ws_connect('ws://localhost:8082/stream_audio') as ws:

            start_info = {"id": "testp0", "sendStatus": "in_progress", "sample_rate": 24000, 
                          "channel": 1, "sample_size": 16,
                          "timestamp": str(datetime.datetime.now())}
            start_info = json.dumps(start_info)
            await ws.send_str(start_info)

            # Simulate streaming audio data by reading from a file in chunks
            with open(file_path, 'rb') as f:
                total_size = 0
                while chunk := f.read(chunk_size):
                    total_size += chunk_size
                    print(total_size, chunk_size, flush=True)
                    await ws.send_bytes(chunk)
                    await asyncio.sleep(0.001)  # Simulate real-time streaming

            end_info = {"id": "test", "sendStatus": "completed",
                        "timestamp": str(datetime.datetime.now())}
            end_info = json.dumps(end_info)
            await ws.send_str(end_info)
    
    await session.close()


if __name__ == '__main__':
    #file_path = 'gstk/test_data/openai_answer0_24k.wav'  # Replace with your actual audio file
    file_path = "gstk/test_data/openai_answer0_24k.wav"
    asyncio.run(send_audio(file_path))
