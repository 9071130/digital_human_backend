# This Python file uses the following encoding: utf-8

import json
import os
import time
import requests
from typing import Iterator, Optional, Dict, Any
import uuid
from io import BytesIO
import tempfile

class MinimaxTTSService:
    """Minimax TTS服务类，提供语音合成和声音复刻功能"""
    
    def __init__(self, group_id: str = "", api_key: str = ""):
        """
        初始化Minimax TTS服务
        
        Args:
            group_id: Minimax Group ID
            api_key: Minimax API Key
        """
        self.group_id = group_id
        self.api_key = api_key
        self.base_url = "https://api.minimaxi.com/v1"
        self.headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
        
        # 创建必要的目录
        os.makedirs("voice_clone_files", exist_ok=True)
        os.makedirs("generated_audio", exist_ok=True)
        
    def upload_file(self, file_path: str, purpose: str = "voice_clone") -> Dict[str, Any]:
        """
        上传文件到Minimax
        
        Args:
            file_path: 本地文件路径
            purpose: 文件用途，可选 voice_clone, prompt_audio, retrieval
            
        Returns:
            包含成功状态、文件ID、错误信息和Minimax原始响应的字典
            {
                "success": bool,
                "file_id": str or None,
                "error_msg": str or None,
                "minimax_response": dict or None  # Minimax API的原始响应
            }
        """
        url = f'{self.base_url}/files/upload?GroupId={self.group_id}'
        headers = {
            'Authorization': f'Bearer {self.api_key}'
        }
        
        data = {
            'purpose': purpose
        }
        
        try:
            with open(file_path, 'rb') as f:
                files = {
                    'file': f
                }
                response = requests.post(url, headers=headers, data=data, files=files)
                
            if response.status_code == 200:
                result = response.json()
                file_id = result.get("file", {}).get("file_id")
                return {
                    "success": True,
                    "file_id": file_id,
                    "error_msg": None,
                    "minimax_response": result
                }
            else:
                error_text = response.text
                # 尝试解析JSON响应
                minimax_response = None
                try:
                    minimax_response = response.json()
                except:
                    minimax_response = {"raw_text": error_text}
                
                return {
                    "success": False,
                    "file_id": None,
                    "error_msg": f"文件上传失败: {error_text}",
                    "minimax_response": minimax_response
                }
        except Exception as e:
            return {
                "success": False,
                "file_id": None,
                "error_msg": f"文件上传异常: {str(e)}",
                "minimax_response": None
            }
    
    def clone_voice(self, file_id: str, voice_id: str) -> Dict[str, Any]:
        """
        复刻声音
        
        Args:
            file_id: 上传的音频文件ID
            voice_id: 自定义的声音ID
            
        Returns:
            包含成功状态、错误信息和Minimax原始响应的字典
            {
                "success": bool,
                "error_msg": str or None,
                "voice_id": str,
                "minimax_response": dict or None  # Minimax API的原始响应
            }
        """
        url = f'{self.base_url}/voice_clone?GroupId={self.group_id}'
        
        payload = json.dumps({
            "file_id": file_id,
            "voice_id": voice_id,
            "text":'我回来了，是为你回来的',
            "model":'speech-2.5-hd-preview'
        })
        
        try:
            response = requests.post(url, headers=self.headers, data=payload)
            
            if response.status_code == 200:
                print(f"声音复刻成功: {voice_id}")
                # 尝试解析JSON响应
                minimax_response = None
                try:
                    minimax_response = response.json()
                except:
                    minimax_response = {"raw_text": response.text}
                
                return {
                    "success": True,
                    "error_msg": None,
                    "voice_id": voice_id,
                    "minimax_response": minimax_response
                }
            else:
                error_text = response.text
                # 尝试解析JSON响应
                minimax_response = None
                try:
                    minimax_response = response.json()
                except:
                    minimax_response = {"raw_text": error_text}
                
                return {
                    "success": False,
                    "error_msg": f"声音复刻失败: {error_text}",
                    "voice_id": voice_id,
                    "minimax_response": minimax_response
                }
        except Exception as e:
            return {
                "success": False,
                "error_msg": f"声音复刻异常: {str(e)}",
                "voice_id": voice_id,
                "minimax_response": None
            }
    
    def generate_audio_stream(
        self, 
        text: str, 
        voice_id: str = "male-qn-qingse",
        speed: float = 1.0,
        volume: float = 1.0,
        pitch: int = 0,
        emotion: str = "happy",
        audio_format: str = "mp3",
        sample_rate: int = 32000,
        bitrate: int = 128000,
        pronunciation_dict: Optional[Dict[str, list]] = None,
        subtitle_enable: bool = False
    ) -> Iterator[bytes]:
        """
        流式生成语音
        
        Args:
            text: 要合成的文本
            voice_id: 声音ID（可以是系统预设或复刻的声音ID）
            speed: 语速，默认1.0
            volume: 音量，默认1.0
            pitch: 音调，默认0
            emotion: 情感，默认"happy"
            audio_format: 音频格式，支持 mp3/pcm/flac
            sample_rate: 采样率
            bitrate: 比特率
            pronunciation_dict: 发音词典
            subtitle_enable: 是否启用字幕，默认False
            
        Yields:
            音频数据块
        """
        url = f"{self.base_url}/t2a_v2?GroupId={self.group_id}"
        
        body = {
            "model": "speech-02-hd-preview",
            "text": text,
            "stream": True,
            "voice_setting": {
                "voice_id": voice_id,
                "speed": speed,
                "vol": volume,
                "pitch": pitch,
                "emotion": emotion
            },
            "audio_setting": {
                "sample_rate": sample_rate,
                "bitrate": bitrate,
                "format": audio_format,
                "channel": 1
            },
            "subtitle_enable": subtitle_enable
        }
        
        if pronunciation_dict:
            body["pronunciation_dict"] = pronunciation_dict
        
        # 构建专用于TTS流式请求的headers
        tts_headers = {
            'accept': 'application/json, text/plain, */*',
            'content-type': 'application/json',
            'authorization': f'Bearer {self.api_key}'
        }
        
        response = requests.post(url, headers=tts_headers, data=json.dumps(body), stream=True)
        
        for chunk in response.raw:
            if chunk:
                if chunk[:5] == b'data:':
                    try:
                        data = json.loads(chunk[5:])
                        if "data" in data and "extra_info" not in data:
                            if "audio" in data["data"]:
                                audio_hex = data["data"]["audio"]
                                audio_bytes = bytes.fromhex(audio_hex)
                                yield audio_bytes
                    except json.JSONDecodeError:
                        continue
    
    def generate_audio(
        self, 
        text: str, 
        voice_id: str = "male-qn-qingse",
        **kwargs
    ) -> bytes:
        """
        生成完整的音频数据
        
        Args:
            text: 要合成的文本
            voice_id: 声音ID
            **kwargs: 其他参数，传递给generate_audio_stream
            
        Returns:
            完整的音频数据
        """
        audio_data = b""
        for chunk in self.generate_audio_stream(text, voice_id, **kwargs):
            audio_data += chunk
        return audio_data
    
    def save_audio(
        self, 
        text: str, 
        output_path: str,
        voice_id: str = "male-qn-qingse",
        **kwargs
    ) -> str:
        """
        生成音频并保存到文件
        
        Args:
            text: 要合成的文本
            output_path: 输出文件路径
            voice_id: 声音ID
            **kwargs: 其他参数
            
        Returns:
            保存的文件路径
        """
        audio_data = self.generate_audio(text, voice_id, **kwargs)
        
        with open(output_path, 'wb') as f:
            f.write(audio_data)
        
        return output_path
    
    def clone_voice_from_file(self, audio_file_path: str, voice_id: str) -> Dict[str, Any]:
        """
        从音频文件复刻声音（一站式接口）
        
        Args:
            audio_file_path: 音频文件路径
            voice_id: 自定义的声音ID
            
        Returns:
            包含完整信息的字典
            {
                "success": bool,
                "voice_id": str,
                "file_id": str or None,
                "error_msg": str or None,
                "error_stage": str or None,  # "upload" 或 "clone" 表示失败阶段
                "upload_minimax_response": dict or None,  # 上传文件的Minimax原始响应
                "clone_minimax_response": dict or None  # 复刻声音的Minimax原始响应
            }
        """
        # 上传文件
        upload_result = self.upload_file(audio_file_path, purpose="voice_clone")
        
        if not upload_result["success"]:
            return {
                "success": False,
                "voice_id": voice_id,
                "file_id": None,
                "error_msg": upload_result["error_msg"],
                "error_stage": "upload",
                "upload_minimax_response": upload_result.get("minimax_response"),
                "clone_minimax_response": None
            }
        
        file_id = upload_result["file_id"]
        
        # 复刻声音
        clone_result = self.clone_voice(file_id, voice_id)
        
        if not clone_result["success"]:
            return {
                "success": False,
                "voice_id": voice_id,
                "file_id": file_id,
                "error_msg": clone_result["error_msg"],
                "error_stage": "clone",
                "upload_minimax_response": upload_result.get("minimax_response"),
                "clone_minimax_response": clone_result.get("minimax_response")
            }
        
        return {
            "success": True,
            "voice_id": voice_id,
            "file_id": file_id,
            "error_msg": None,
            "error_stage": None,
            "upload_minimax_response": upload_result.get("minimax_response"),
            "clone_minimax_response": clone_result.get("minimax_response")
        }
    
    def text_to_speech_with_clone(
        self,
        text: str,
        ref_audio_path: str,
        voice_id: Optional[str] = None,
        **kwargs
    ) -> bytes:
        """
        使用参考音频复刻声音并合成语音（一站式接口）
        
        Args:
            text: 要合成的文本
            ref_audio_path: 参考音频路径
            voice_id: 声音ID，如果不提供则自动生成
            **kwargs: 其他TTS参数
            
        Returns:
            音频数据
            
        Raises:
            Exception: 如果声音复刻失败
        """
        # 如果没有提供voice_id，则自动生成
        if not voice_id:
            voice_id = f"cloned_voice_{uuid.uuid4().hex[:8]}"
        
        # 复刻声音
        clone_result = self.clone_voice_from_file(ref_audio_path, voice_id)
        
        if not clone_result["success"]:
            raise Exception(f"声音复刻失败: {clone_result['error_msg']}")
        
        # 使用复刻的声音合成语音
        return self.generate_audio(text, voice_id, **kwargs)
    
    def get_available_voices(self, voice_type: str = "all") -> Dict[str, Any]:
        """
        获取可用的声音列表
        
        Args:
            voice_type: 声音类型，可选 all, preset, cloned
            
        Returns:
            声音列表信息
        """
        url = f'{self.base_url}/get_voice'
        
        headers = {
            'Authorization': f'Bearer {self.api_key}'
        }
        
        data = {
            'voice_type': voice_type
        }
        
        response = requests.post(url, headers=headers, data=data)
        
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"获取声音列表失败: {response.text}")


# 创建全局TTS服务实例（在实际使用时设置group_id和api_key）
minimax_tts_service = MinimaxTTSService()
