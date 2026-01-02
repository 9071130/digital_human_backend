from fastapi import FastAPI,File,Form,UploadFile
import requests
from typing import Optional
from fastapi.responses import StreamingResponse
from io import BytesIO
import uvicorn
import traceback
import os,uuid,json
import signal
import logging
from datetime import datetime
from fastapi.middleware.cors import CORSMiddleware
from DataProcessing import split_raw_by_chapter,spilt_chapters_by_amount,data_cleaning,delete_empty_dic
import subprocess
from pydantic import BaseModel
from ModelInferenceServe import model_manager
from MemoryManager import MemoryManager
from MinimaxTTSService import minimax_tts_service
from relationships_map import get_relationships_graph
from dotenv import load_dotenv
import pandas as pd

# 配置日志
logger = logging.getLogger(__name__)

# 禁用httpx的HTTP请求日志
logging.getLogger("httpx").setLevel(logging.WARNING)

APP = FastAPI()
APP.add_middleware( #跨域问题
    CORSMiddleware,
    allow_origins=["*"],  # 或指定你的前端地址
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
role_name = None #全局变量，储存角色名
book_name = None #小说名字
file_name = None #小说文件名
# api_key = None #deepseek平台API

# 加载环境变量
load_dotenv()

# 初始化Minimax TTS服务
minimax_group_id = os.getenv('MINIMAX_GROUP_ID', '')
minimax_api_key = os.getenv('MINIMAX_API_KEY', '')
if minimax_group_id and minimax_api_key:
    minimax_tts_service.group_id = minimax_group_id
    minimax_tts_service.api_key = minimax_api_key
    minimax_tts_service.headers['Authorization'] = f'Bearer {minimax_api_key}'

@APP.post('/upload_audio')
#类型是 UploadFile，它是 FastAPI 提供的一个类，封装了上传的文件
async def upload_audio(audio: UploadFile = File(...), audio_name: str = Form(...)):
    os.makedirs("ref_audio",exist_ok=True)
    contents = await audio.read()
    audio_id = str(uuid.uuid4())
    with open(f"ref_audio/{audio_id}.wav",'wb') as f: #以二进制写入模式写入文件，用于非文本写入
        f.write(contents)
    return {"status":200, "audio_id":audio_id, "msg":"录音保存成功"}


@APP.get('/select_character') #上传角色接口
async def select_character(character:str):
    global role_name
    role_name = character
    print(file_name,book_name,role_name)
    return {"status": 200, "msg": f"已选择角色：{role_name}"}

@APP.post('/upload_novel') #上传小说接口
#因为拿到的是表单数据，所以得用Form和File来表明数据来源
async def upload_novel(novel_name:str = Form(...),file:UploadFile = File(...)):#HTTP 的上传文件字段中，拿到一个文件，并赋值到参数 file 上，类型是 UploadFile，...表示这是必填项。
    global file_name,book_name
    file_name = file.filename
    book_name = novel_name
    content = await file.read()
    text = content.decode('utf-8') #接收到的是一段二进制字节流，需要进行解码操作
    with open(f"novels/{file_name}",'w',encoding='utf-8') as f:
        f.write(text)
    return {"status":200, "msg":"上传成功"}

@APP.get('/get_task_status') #查询任务的状态
async def get_task_status(task_type:str,task_id:Optional[str]=None):
    if(task_type == 'making_dataset'):
        # 返回dataset_tasks_status文件夹下所有文件的内容
        result_list = []
        dataset_status_dir = "dataset_tasks_status"
        if os.path.exists(dataset_status_dir):
            for filename in os.listdir(dataset_status_dir):
                if filename.endswith('.json'):
                    task_id_from_file = filename[:-5]  # 去掉.json后缀
                    file_path = os.path.join(dataset_status_dir, filename)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            status_list = json.load(f)
                        result_list.append({
                            "task_id": task_id_from_file,
                            "status_list": status_list
                        })
                    except Exception as e:
                        logger.error(f"读取状态文件 {filename} 失败: {str(e)}")
                        continue
        return {"status":200, "msg":"查询成功", "data":result_list}
    else:
        # 返回model_tasks_status文件夹下所有文件的内容
        result_list = []
        model_status_dir = "model_tasks_status"
        if os.path.exists(model_status_dir):
            for filename in os.listdir(model_status_dir):
                if filename.endswith('.json'):
                    task_id_from_file = filename[:-5]  # 去掉.json后缀
                    file_path = os.path.join(model_status_dir, filename)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            status_list = json.load(f)
                        result_list.append({
                            "task_id": task_id_from_file,
                            "status_list": status_list
                        })
                    except Exception as e:
                        logger.error(f"读取状态文件 {filename} 失败: {str(e)}")
                        continue
        return {"status":200, "msg":"查询成功", "data":result_list}

# @APP.get('/get_successful_tasks') #查询所有成功的数据集任务
# async def get_successful_tasks():
#     """
#     查询dataset_tasks_status目录中所有status为success的任务
#     返回成功任务的数组，每个任务包含task_id属性
#     """
#     try:
#         successful_tasks = []
#         dataset_tasks_dir = "dataset_tasks_status"
        
#         # 检查目录是否存在
#         if not os.path.exists(dataset_tasks_dir):
#             return {"status": 200, "msg": "目录不存在", "tasks": []}
        
#         # 遍历目录中的所有JSON文件
#         for filename in os.listdir(dataset_tasks_dir):
#             if filename.endswith('.json'):
#                 file_path = os.path.join(dataset_tasks_dir, filename)
#                 task_id = filename.replace('.json', '')  # 文件名去掉.json扩展名作为task_id
                
#                 try:
#                     with open(file_path, 'r', encoding='utf-8') as f:
#                         task_data = json.load(f)
                    
#                     # 检查任务数据是否为列表格式
#                     if isinstance(task_data, list):
#                         # 查找状态为success的任务
#                         for task_entry in task_data:
#                             if task_entry.get('status') == 'success':
#                                 # 复制任务数据并添加task_id
#                                 task_with_id = task_entry.copy()
#                                 task_with_id['task_id'] = task_id
#                                 successful_tasks.append(task_with_id)
#                                 break  # 找到成功状态就跳出循环
#                     elif isinstance(task_data, dict) and task_data.get('status') == 'success':
#                         # 如果是单个字典格式且状态为success
#                         task_with_id = task_data.copy()
#                         task_with_id['task_id'] = task_id
#                         successful_tasks.append(task_with_id)
                
#                 except Exception as e:
#                     # 如果某个文件读取失败，记录但继续处理其他文件
#                     print(f"读取文件 {filename} 失败: {str(e)}")
#                     continue
        
#         return {
#             "status": 200, 
#             "msg": f"查询成功，找到 {len(successful_tasks)} 个成功的任务", 
#             "tasks": successful_tasks
#         }
        
#     except Exception as e:
#         return {
#             "status": 500,
#             "msg": f"查询失败: {str(e)}",
#             "tasks": []
#         }

# @APP.get('/get_successful_training_tasks') #查询所有成功的模型训练任务
# async def get_successful_training_tasks():
#     """
#     查询model_tasks_status目录中所有status为success的任务
#     返回成功任务的数组，每个任务包含task_id属性
#     """
#     try:
#         successful_tasks = []
#         model_tasks_dir = "model_tasks_status"
        
#         # 检查目录是否存在
#         if not os.path.exists(model_tasks_dir):
#             return {"status": 200, "msg": "目录不存在", "tasks": []}
        
#         # 遍历目录中的所有JSON文件
#         for filename in os.listdir(model_tasks_dir):
#             if filename.endswith('.json'):
#                 file_path = os.path.join(model_tasks_dir, filename)
#                 task_id = filename.replace('.json', '')  # 文件名去掉.json扩展名作为task_id
                
#                 try:
#                     with open(file_path, 'r', encoding='utf-8') as f:
#                         task_data = json.load(f)
                    
#                     # 检查任务数据是否为列表格式
#                     if isinstance(task_data, list):
#                         # 查找状态为success的任务
#                         for task_entry in task_data:
#                             if task_entry.get('status') == 'success':
#                                 # 复制任务数据并添加task_id
#                                 task_with_id = task_entry.copy()
#                                 task_with_id['task_id'] = task_id
#                                 successful_tasks.append(task_with_id)
#                                 break  # 找到成功状态就跳出循环
#                     elif isinstance(task_data, dict) and task_data.get('status') == 'success':
#                         # 如果是单个字典格式且状态为success
#                         task_with_id = task_data.copy()
#                         task_with_id['task_id'] = task_id
#                         successful_tasks.append(task_with_id)
                
#                 except Exception as e:
#                     # 如果某个文件读取失败，记录但继续处理其他文件
#                     print(f"读取文件 {filename} 失败: {str(e)}")
#                     continue
        
#         return {
#             "status": 200, 
#             "msg": f"查询成功，找到 {len(successful_tasks)} 个成功的训练任务", 
#             "tasks": successful_tasks
#         }
        
#     except Exception as e:
#         return {
#             "status": 500,
#             "msg": f"查询失败: {str(e)}",
#             "tasks": []
#         }

class ApiKeyRequest(BaseModel): #定义一个数据结构，适用于前端用json格式发送数据的时候
    api_key: Optional[str] = None

class DeepSeekGenerateRequest(BaseModel): #DeepSeek 生成请求的数据结构
    input_text: str

@APP.post('/start_making_dataset') #制作对话数据集用于训练
async def start_making_dataset(data:ApiKeyRequest):
    chapters=split_raw_by_chapter(f"novels/{file_name}") #将小说原文按章节风格
    spilt_chapters_by_amount(chapters,"output_text_data/dirty_chunks_data.json") #将章节按字数分割，但不破坏句式结构。
    data_cleaning("output_text_data/dirty_chunks_data.json","output_text_data/cleaned_chunks_data.json") #数据清洗
    task_id = str(uuid.uuid4()) #将UUID对象转成字符串，方面后续写入状态文件
    os.makedirs("dataset_tasks_status",exist_ok=True)
    # print("id",task_id)
    subprocess.Popen([ #启动数据集制作子进程，让主进程可以响应其他请求
        "python","DeepSeekServe.py",
        "--book_name",book_name,
        "--role_name",role_name,
        "--cleaned_chunks_data_path","output_text_data/cleaned_chunks_data.json",
        "--formatted_cleaned_data_save_path","output_text_data/formatted_cleaned_data.json",
        # "--api_key",data.api_key,
        "--task_id",task_id
    ])
    # 直接调用get_task_status接口获取所有任务状态
    result = await get_task_status(task_type="making_dataset")
    result["msg"] = f"数据集制作任务已提交。"
    return result

class TrainModelRequest(BaseModel):
    task_id:str
    pretrained_model_path:Optional[str] = None
    hf_api:Optional[str] = None
    upload_path_safetensors:Optional[str] = None
    upload_path_gguf:Optional[str] = None
    book_name:str
    role_name:str
@APP.post('/start_training_model') #开始训练模型
async def start_training_model(data:TrainModelRequest):
    subprocess.Popen([  #执行训练脚本
        "python",
        "ModelTrainingServe.py",
        "--pretrained_model_path",data.pretrained_model_path,
        "--train_data_path", f"output_text_data/train_data/{data.task_id}.json",
        "--task_id",data.task_id,
        "--book_name", data.book_name,
        "--role_name", data.role_name,
        "--spliced_data_save_path", "output_text_data/spliced_data.json",
    ])
    # 直接调用get_task_status接口获取所有任务状态
    result = await get_task_status(task_type="training_model")
    result["msg"] = f"模型微调任务已开启，请耐心等待！"
    return result

# @APP.get('/generate') #获取语言模型生成结果
# async def generate(input_text:str,task_id:str,user_id:Optional[str]=None,relationship:Optional[str]=None):
#     model_manager.load_model(task_id) #切换模型
#     response = model_manager.generate_response(input_text, user_id, relationship)
#     return{
#         "status_code":200,
#         "content":response
#     }

# @APP.get('/generate_deepseek') #使用 DeepSeek 线上模型生成结果
# async def generate_deepseek(input_text:str,user_id:Optional[str]=None,relationship:Optional[str]=None,user_character_name:Optional[str]=None):
#     model_manager.load_model_deepseek() #使用 DeepSeek 线上模型（从 .env 读取 API key）
#     response = model_manager.generate_response(input_text, user_id, relationship, user_character_name)
#     return{
#         "status_code":200,
#         "content":response
#     }

@APP.get('/generate_stream') #获取本地模型流式生成结果
async def generate_stream(input_text:str,task_id:str,user_id:Optional[str]=None,relationship:Optional[str]=None):
    model_manager.load_model(task_id) #切换模型
    
    def stream_generator():
        for chunk in model_manager.generate_response_stream(input_text, user_id, relationship):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )

@APP.get('/generate_deepseek_stream') #使用 DeepSeek 线上模型流式生成结果
async def generate_deepseek_stream(input_text:str,user_id:Optional[str]=None,relationship:Optional[str]=None,user_character_name:Optional[str]=None,session_id:Optional[str]=None):
    model_manager.load_model_deepseek() #使用 DeepSeek 线上模型（从 .env 读取 API key）
    
    def stream_generator():
        for chunk in model_manager.generate_response_stream_deepseek(input_text, user_id, relationship, user_character_name, session_id):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )

@APP.get('/get_audio') #将文字回复转成语音回复
async def get_audio(
    text: str,
    voice_id: str,
    speed: float = 1.0,
    volume: float = 1.0,
    pitch: int = 0,
    audio_format: str = "mp3"
):
    """
    生成语音接口
    
    Args:
        text: 要合成的文本
        voice_id: 声音ID（前端提供的voice_id，可以是预设声音或已复刻的声音）
        speed: 语速（0.5-2.0）
        volume: 音量（0.1-2.0）
        pitch: 音调（-12到12）
        audio_format: 音频格式（mp3/wav/flac）
    """
    try:
        if not minimax_group_id or not minimax_api_key:
            return {
                "status_code": 500,
                "msg": "Minimax TTS服务未配置，请设置MINIMAX_GROUP_ID和MINIMAX_API_KEY环境变量"
            }
        
        # 直接使用前端提供的voice_id生成语音
        audio_data = minimax_tts_service.generate_audio(
            text=text,
            voice_id=voice_id,
            speed=speed,
            volume=volume,
            pitch=pitch,
            audio_format=audio_format
        )
        
        # 返回音频流
        audio_stream = BytesIO(audio_data)
        media_type = f"audio/{audio_format}" if audio_format != "mp3" else "audio/mpeg"
        
        return StreamingResponse(
            status_code=200,
            content=audio_stream,
            media_type=media_type,
            headers={"X-Message": "convert succeeded"}
        )
        
    except Exception as e:
        traceback.print_exc()
        return {
            "status_code": 500,
            "msg": f"语音生成失败: {str(e)}"
        }

@APP.post('/clone_voice') #声音复刻接口
async def clone_voice(
    audio: UploadFile = File(...),
    voice_id: str = Form(...),
    voice_name: Optional[str] = Form(None)
):
    """
    复刻声音接口
    
    Args:
        audio: 参考音频文件
        voice_id: 自定义的声音ID
        voice_name: 声音名称（可选）
    
    Returns:
        成功时返回:
        {
            "status_code": 200,
            "msg": "声音复刻成功",
            "voice_id": str,
            "voice_name": str or None,
            "file_id": str,
            "upload_minimax_response": dict or None,  # Minimax上传文件的原始响应
            "clone_minimax_response": dict or None  # Minimax复刻声音的原始响应
        }
        
        失败时返回:
        {
            "status_code": 500,
            "msg": "错误信息",
            "voice_id": str,
            "voice_name": str or None,
            "error_stage": str or None,  # "upload" 或 "clone" 表示失败阶段
            "upload_minimax_response": dict or None,  # Minimax上传文件的原始响应（如果已执行）
            "clone_minimax_response": dict or None  # Minimax复刻声音的原始响应（如果已执行）
        }
    """
    temp_file_path = None
    try:
        if not minimax_group_id or not minimax_api_key:
            return {
                "status_code": 500,
                "msg": "Minimax TTS服务未配置，请设置MINIMAX_GROUP_ID和MINIMAX_API_KEY环境变量",
                "voice_id": voice_id,
                "voice_name": voice_name
            }
        
        # 保存上传的音频文件
        os.makedirs("voice_clone_files", exist_ok=True)
        temp_file_path = f"voice_clone_files/{voice_id}_temp.wav"
        
        contents = await audio.read()
        with open(temp_file_path, 'wb') as f:
            f.write(contents)
        
        # 执行声音复刻
        result = minimax_tts_service.clone_voice_from_file(temp_file_path, voice_id)
        
        # 删除临时文件
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        
        if result["success"]:
            return {
                "status_code": 200,
                "msg": "声音复刻成功",
                "voice_id": result["voice_id"],
                "voice_name": voice_name,
                "file_id": result["file_id"],
                "upload_minimax_response": result.get("upload_minimax_response"),
                "clone_minimax_response": result.get("clone_minimax_response")
            }
        else:
            return {
                "status_code": 500,
                "msg": result["error_msg"],
                "voice_id": result["voice_id"],
                "voice_name": voice_name,
                "error_stage": result.get("error_stage"),
                "upload_minimax_response": result.get("upload_minimax_response"),
                "clone_minimax_response": result.get("clone_minimax_response")
            }
            
    except Exception as e:
        traceback.print_exc()
        # 清理临时文件
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except:
                pass
        
        return {
            "status_code": 500,
            "msg": f"声音复刻失败: {str(e)}",
            "voice_id": voice_id,
            "voice_name": voice_name
        }

@APP.get('/list_voices') #获取可用声音列表
async def list_voices(voice_type: str = "all"):
    """
    获取所有可用的声音列表
    
    Args:
        voice_type: 声音类型，可选 all（所有）, preset（预设）, cloned（复刻）
    """
    try:
        if not minimax_group_id or not minimax_api_key:
            return {
                "status_code": 500,
                "msg": "Minimax TTS服务未配置"
            }
        
        # 调用Minimax API获取声音列表
        voice_data = minimax_tts_service.get_available_voices(voice_type)
        
        return {
            "status_code": 200,
            "data": voice_data,
            "msg": "获取声音列表成功"
        }
        
    except Exception as e:
        traceback.print_exc()
        return {
            "status_code": 500,
            "msg": f"获取声音列表失败: {str(e)}"
        }

# ========== 共享记忆功能API ==========

# ========== 角色知识图谱API ==========

@APP.post('/initialize_character_graph') #初始化角色知识图谱
async def initialize_character_graph(
    characters_file: UploadFile = File(...),
    relationships_file: UploadFile = File(...),
    character_id: str = Form(...),
    character_name: str = Form(...)
):
    """
    从两个文件初始化指定数字人角色的知识图谱
    
    Args:
        characters_file: 人物信息文件 (Excel/CSV格式)
        relationships_file: 关系信息文件 (Excel/CSV格式)
        character_id: 数字人角色ID (如: CHARACTER_朱元璋)
        character_name: 数字人角色名 (如: 朱元璋)
    
    文件格式要求：
    人物信息文件：
    - 第一列：角色ID
    - 第二列：角色名
    
    关系信息文件：
    - 第一列：起点角色名
    - 第二列：终点角色名  
    - 第三列：关系类型
    """
    temp_characters_path = None
    temp_relationships_path = None
    
    try:
        # 保存上传的人物信息文件
        temp_characters_path = f"temp_characters_{uuid.uuid4()}.{characters_file.filename.split('.')[-1]}"
        characters_contents = await characters_file.read()
        with open(temp_characters_path, 'wb') as f:
            f.write(characters_contents)
        
        # 保存上传的关系信息文件
        temp_relationships_path = f"temp_relationships_{uuid.uuid4()}.{relationships_file.filename.split('.')[-1]}"
        relationships_contents = await relationships_file.read()
        with open(temp_relationships_path, 'wb') as f:
            f.write(relationships_contents)
        
        # 初始化知识图谱
        character_graph = get_relationships_graph(character_name, character_id)
        result = character_graph.initialize_from_files(
            temp_characters_path, 
            temp_relationships_path,
            character_id, 
            character_name
        )
        
        # 删除临时文件
        if temp_characters_path and os.path.exists(temp_characters_path):
            os.remove(temp_characters_path)
        if temp_relationships_path and os.path.exists(temp_relationships_path):
            os.remove(temp_relationships_path)
        
        return {
            "status_code": 200,
            "initialization_result": result,
            "msg": f"{character_name}知识图谱初始化成功"
        }
        
    except Exception as e:
        traceback.print_exc()
        # 清理临时文件
        if temp_characters_path and os.path.exists(temp_characters_path):
            os.remove(temp_characters_path)
        if temp_relationships_path and os.path.exists(temp_relationships_path):
            os.remove(temp_relationships_path)
        return {
            "status_code": 500,
            "msg": f"初始化{character_name}知识图谱失败: {str(e)}"
        }

@APP.get('/query_character_graph') #查询角色关系图谱
async def query_character_graph(character_id: str, character_name: str):
    """
    查询指定数字人角色的完整关系图谱
    
    Args:
        character_id: 数字人角色ID (如: CHARACTER_朱元璋)
        character_name: 数字人角色名 (如: 朱元璋)
        
    Returns:
        完整的关系图谱数据，包括角色信息和所有关系
    """
    try:
        # 获取角色图谱实例
        character_graph = get_relationships_graph(character_name, character_id)
        
        # 查询完整的关系图谱
        graph_data = character_graph.query_character_graph(character_id, character_name)
        
        return {
            "status_code": 200,
            "graph_data": graph_data,
            "msg": f"成功查询{character_name}的关系图谱"
        }
        
    except ValueError as ve:
        return {
            "status_code": 404,
            "msg": str(ve)
        }
    except Exception as e:
        traceback.print_exc()
        return {
            "status_code": 500,
            "msg": f"查询{character_name}关系图谱失败: {str(e)}"
        }

# ========== 会话管理相关API ==========

@APP.post('/create_session') #创建新会话
async def create_session(user_id: str = Form(...), user_name: str = Form(...), session_name: Optional[str] = Form(None)):
    """为用户创建新会话"""
    try:
        session_id = model_manager.session_manager.create_new_session(user_id, user_name, session_name)
        return {
            "status_code": 200,
            "session_id": session_id,
            "msg": f"新会话创建成功"
        }
    except Exception as e:
        return {
            "status_code": 500,
            "msg": f"创建会话失败: {str(e)}"
        }

@APP.get('/list_sessions') #获取所有用户的所有会话列表
async def list_sessions():
    """获取所有用户的所有会话列表（包含历史记录）"""
    try:
        sessions = model_manager.session_manager.list_all_sessions()
        return {
            "status_code": 200,
            "sessions": sessions,
            "count": len(sessions),
            "msg": "会话列表获取成功"
        }
    except Exception as e:
        return {
            "status_code": 500,
            "msg": f"获取会话列表失败: {str(e)}"
        }

@APP.post('/switch_session') #切换会话
async def switch_session(user_id: str = Form(...), session_id: str = Form(...)):
    """切换用户的活跃会话"""
    try:
        success = model_manager.session_manager.switch_session(user_id, session_id)
        if success:
            return {
                "status_code": 200,
                "msg": "会话切换成功"
            }
        else:
            return {
                "status_code": 400,
                "msg": "会话切换失败，会话不存在或不属于该用户"
            }
    except Exception as e:
        return {
            "status_code": 500,
            "msg": f"会话切换失败: {str(e)}"
        }


class FeedbackRequest(BaseModel):
    """用户反馈请求的数据结构"""
    history: str  # 被反馈语句之前的历史记录（字符串格式）
    rejected: str  # 被反馈的AI回复
    prefer: str    # 用户输入的更好的回复
    character_name: str  # 数字人角色名

@APP.post('/submit_feedback') # 收集用户反馈
async def submit_feedback(feedback_data: FeedbackRequest):
    """收集用户对AI回复的反馈并按角色分类保存"""
    try:
        # 创建反馈存储目录
        feedback_dir = f"feedback_storage/{feedback_data.character_name}"
        os.makedirs(feedback_dir, exist_ok=True)
        
        # 生成反馈数据
        feedback_record = {
            "feedback_id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(),
            "character_name": feedback_data.character_name,
            "history": feedback_data.history,
            "rejected_response": feedback_data.rejected,
            "preferred_response": feedback_data.prefer,
        }
        
        # 按日期存储反馈数据
        date_str = datetime.now().strftime("%Y-%m-%d")
        feedback_file = f"{feedback_dir}/{date_str}.json"
        
        # 读取现有反馈数据（如果存在）
        existing_feedbacks = []
        if os.path.exists(feedback_file):
            with open(feedback_file, 'r', encoding='utf-8') as f:
                existing_feedbacks = json.load(f)
        
        # 添加新的反馈
        existing_feedbacks.append(feedback_record)
        
        # 保存反馈数据
        with open(feedback_file, 'w', encoding='utf-8') as f:
            json.dump(existing_feedbacks, f, ensure_ascii=False, indent=2)
        
        # 记录日志
        logger.info(f"收到用户反馈 - 角色: {feedback_data.character_name}, ID: {feedback_record['feedback_id']}")
        
        return {
            "status_code": 200,
            "msg": "反馈提交成功",
            "feedback_id": feedback_record['feedback_id']
        }
        
    except Exception as e:
        logger.error(f"保存反馈失败: {str(e)}")
        traceback.print_exc()
        return {
            "status_code": 500,
            "msg": f"反馈提交失败: {str(e)}"
        }

        
if __name__ == "__main__":
    try:
         # 使用模块路径导入 APP
        uvicorn.run("Api:APP", host="127.0.0.1", port=8001, workers=1, reload=True)  # 启用热加载
    except Exception as e:
        traceback.print_exc()  # 打印错误堆栈
        os.kill(os.getpid(), signal.SIGTERM)  # 给自己发终止信号
        exit(0) # 退出进程