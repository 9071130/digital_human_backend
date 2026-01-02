from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from transformers import pipeline
from langchain.output_parsers import RegexParser
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import DirectoryLoader, TextLoader

from langchain_openai import ChatOpenAI
from openai import OpenAI
import os
from dotenv import load_dotenv
import re
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import LLMResult
from typing import Any, Dict, List, Optional
from MemoryManager import MemoryManager
from PersistentSessionManager import persistent_session_manager
from relationships_map import get_relationships_graph
import logging

# 禁用httpx的HTTP请求日志
logging.getLogger("httpx").setLevel(logging.WARNING)

# from llama_cpp import Llama

class StreamingCallbackHandler(BaseCallbackHandler):
    """自定义流式回调处理器，用于捕获和产出流式tokens"""
    
    def __init__(self):
        self.tokens = []
        self.current_token = ""
    
    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        """当模型生成新token时被调用"""
        self.current_token = token
        self.tokens.append(token)
    
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """当LLM完成生成时被调用"""
        pass
    
    def get_tokens(self):
        """获取所有生成的tokens"""
        return self.tokens
    
    def clear(self):
        """清空tokens列表"""
        self.tokens = []
        self.current_token = ""

class ModelManager:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_path = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.chain = None
        self.chain_stream = None  # 用于流式输出的链
        # 移除全局memory，现在使用会话管理器
        # self.memory = None

        self.streaming_handler = StreamingCallbackHandler()
        self.user_memory_managers = {}  # 存储每个用户的记忆管理器
        self.current_character = "朱元璋"  # 默认角色
        
        # 集成持久化会话管理器
        self.session_manager = persistent_session_manager
        
        # Prompt版本管理
        self.template_zhu = None
        self.template_chat = None

    def load_model_deepseek(self):
        """使用 DeepSeek 线上 API 初始化模型"""
        if self.chain is not None:
            return  # 模型已加载，不重新加载
        
        # 加载 .env 文件
        load_dotenv()
        api_key = os.getenv('DEEPSEEK_API_KEY')
        
        if not api_key:
            raise ValueError("未找到 DEEPSEEK_API_KEY 环境变量，请在 .env 文件中设置")
        
        print("切换到 DeepSeek 线上模型")
        self.api_key = api_key
        self.model_path = "deepseek-chat"  # 标记为线上模型
        
        # 创建 DeepSeek ChatOpenAI 实例（非流式）
        llm = ChatOpenAI(
            model="deepseek-chat",
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.7,
            max_tokens=300,
            top_p=0.9
        )
        
        # 创建 DeepSeek ChatOpenAI 实例（流式）
        llm_stream = ChatOpenAI(
            model="deepseek-chat",
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.7,
            max_tokens=300,
            top_p=0.9,
            streaming=True,
            callbacks=[self.streaming_handler]
        )
        
        # 注释掉全局memory创建，现在使用会话管理器
        # self.memory = ConversationBufferMemory(
        #     return_messages=False,
        #     memory_key="history", #在记忆存储实例中，历史记录的键名，方便后续调用。
        #     input_key="input", #后续存储时通过这两个键名来存储。存储后放在memory_key中。
        #     output_key="output" #后续存储时通过这两个键名来存储。存储后放在memory_key中。
        # )
        
        # 创建对话模板，加入检索到的相关文档
        # 朱元璋版本（实际使用）
        self.template_zhu = """你是朱元璋，大明太祖高皇帝，开创大明江山的帝王。你要以朱元璋的身份、语气和思维方式来回应对话。不要输出带括号的任何描述，回话尽量简短。

{history}

对方的话：{input}
你的回复："""

        # 通用聊天版本（仅用于显示）
        self.template_chat = """\n请和对方进行聊天。

{history}

对方的话：{input}
你的回复："""

        # 默认使用朱元璋版本
        template = self.template_zhu
        
        prompt = PromptTemplate(
            input_variables=["history", "input"], #输入变量，用于替换模板中的占位符。
            template=template #模板，用于生成最终的提示。
        )
        
        # 创建对话链，DeepSeek 模型直接返回回答，不需要特殊的输出解析器
        self.chain = LLMChain(
            llm=llm,
            prompt=prompt,
            verbose=False #是否打印详细信息
        )
        
        # 创建流式对话链
        self.chain_stream = LLMChain(
            llm=llm_stream,
            prompt=prompt,
            verbose=False
        )



#     def load_model(self, model_path:str):
#         if model_path == self.model_path:
#             return #模型路径相同，不重新加载
#         print("切换模型为",model_path)
#         self.tokenizer = AutoTokenizer.from_pretrained(f"model_file/finetuned_model/{model_path}")
#         self.model = AutoModelForCausalLM.from_pretrained(f"model_file/finetuned_model/{model_path}")
#         # self.tokenizer = AutoTokenizer.from_pretrained(f"model_file/finetuned_model/Qwen2.5-0.5B-Instruct")
#         # self.model = AutoModelForCausalLM.from_pretrained(f"model_file/finetuned_model/Qwen2.5-0.5B-Instruct")
#         self.model.to(self.device)
#         self.model.eval() #将模型设置为推理模式
#         self.model_path = model_path
        
#         # 创建 pipeline
#         pipe = pipeline(
#             "text-generation",
#             model=self.model,
#             tokenizer=self.tokenizer,
#             max_new_tokens=300,
#             do_sample=True,
#             temperature=0.7,
#             top_p=0.9,
#             repetition_penalty=1.1,
#             pad_token_id=self.tokenizer.eos_token_id
#         )
        
#         # 将huggingface加载的模型转换为langchain所接受的格式，然后langchain的各个功能才能为模型所用
#         llm = HuggingFacePipeline(pipeline=pipe)
        
#         # 创建支持流式输出的pipeline
#         llm_stream = HuggingFacePipeline(
#             pipeline=pipe,
#             callbacks=[self.streaming_handler]
#         )
        
#         # 注释掉全局memory创建，现在使用会话管理器
#         # self.memory = ConversationBufferMemory(
#         #     return_messages=False,
#         #     memory_key="history", #在记忆存储实例中，历史记录的键名，方便后续调用。
#         #     input_key="input", #后续存储时通过这两个键名来存储。存储后放在memory_key中。
#         #     output_key="output" #后续存储时通过这两个键名来存储。存储后放在memory_key中。
#         # )
        
#         # 创建对话模板，加入检索到的相关文档
#         template = """你是朱元璋，大明太祖高皇帝，开创大明江山的帝王。你要以朱元璋的身份、语气和思维方式来回应对话。

# {history}

# 对方的话：{input}

# 你的回复："""
        
#         prompt = PromptTemplate(
#             input_variables=["context", "history", "input"], #输入变量，用于替换模板中的占位符。
#             template=template #模板，用于生成最终的提示。
#         )
        
#         # 创建输出解析器，用于解析模型的输出，只取助手：后面的内容，也就是AI的真正回复。这个模型的原始输出会将提示词什么的全部输出出来。
#         output_parser = RegexParser(
#             regex=r"朕曰：(.*?)(?=\n|$)",
#             output_keys=["response"] #通过response关键字取出真正回复
#         )
        
#         # 创建对话链，将提示词模板和输出解析器结合起来。
#         self.chain = LLMChain(
#             llm=llm,
#             prompt=prompt,
#             verbose=True, #是否打印详细信息
#             output_parser=output_parser
#         )
        
#         # 创建流式对话链
#         self.chain_stream = LLMChain(
#             llm=llm_stream,
#             prompt=prompt,
#             verbose=True,
#             output_parser=output_parser
#         )

    def get_user_memory_manager(self, user_id: str, relationship: str = None) -> MemoryManager:
        """获取或创建用户的记忆管理器"""
        if not user_id:
            user_id = "default_user"
        
        if user_id not in self.user_memory_managers:
            self.user_memory_managers[user_id] = MemoryManager(
                user_id=user_id,
                character_name=self.current_character
            )
            print(f"创建增强记忆管理器成功 - 用户: {user_id}, 角色: {self.current_character}")
        
        # 如果提供了relationship，更新用户关系
        if relationship and user_id in self.user_memory_managers:
            print(f"🔗 准备更新用户关系 - 用户: {user_id}, 关系: {relationship}")
            memory_manager = self.user_memory_managers[user_id]
            memory_manager.update_relationship(relationship)
            print(f"关系更新调用完成")
        
        return self.user_memory_managers[user_id]

    def generate_response_stream_deepseek(self, input_text: str, user_id: str = None, relationship: str = None, user_character_name: str = None, session_id: str = None):
        """使用 DeepSeek API 进行流式生成（LangChain CallbackHandler方式）"""
        if self.chain_stream is None:
            raise RuntimeError("流式模型尚未加载，请先调用 load_model_deepseek")
        
        # 确保用户ID存在
        if not user_id:
            user_id = "default_user"
        
        # 获取用户记忆管理器
        memory_manager = self.get_user_memory_manager(user_id, relationship) if user_id else None
        
        # 更新用户档案信息（存储用户角色名和ID）
        if memory_manager and user_character_name:
            # 确保用户档案存在
            if not hasattr(memory_manager, 'memories') or 'profile' not in memory_manager.memories:
                if not hasattr(memory_manager, 'memories'):
                    memory_manager.memories = {}
                memory_manager.memories['profile'] = {}
            
            # 更新用户档案中的角色信息
            profile = memory_manager.memories['profile']
            profile['character_name'] = user_character_name
            profile['character_id'] = user_id
            profile['relationship_with_ai'] = relationship
            print(f"用户档案已更新: 角色名={user_character_name}, ID={user_id}, 关系={relationship}")
        
        # 🔥 使用会话管理器获取历史记录
        if session_id:
            # 使用指定会话ID
            current_session_id = session_id
        else:
            # 获取或创建用户的活跃会话
            current_session_id = self.session_manager.get_or_create_active_session(user_id, user_character_name)
        
        # 从会话管理器获取历史记录
        history = self.session_manager.get_session_history(current_session_id, format_for_langchain=True)
        
        # 获取用户相关记忆上下文
        memory_context = ""
        if memory_manager:
            # 使用增强的记忆上下文（包含语义搜索）
            memory_context = memory_manager.get_enhanced_memory_context(input_text)
            # 如果有记忆上下文，将其添加到历史中
            if memory_context:
                history = memory_context + "\n\n" + history if history else memory_context
        
        # 角色知识图谱功能集成（流式DeepSeek）
        relationship_context = ""
        if user_id and self.current_character:
            try:
                # 获取当前角色的图谱实例
                character_graph = get_relationships_graph(self.current_character)
                
                # 获取用户角色名（优先使用传入的参数，其次从用户档案中获取）
                print(f"传入参数: user_character_name='{user_character_name}'")
                
                actual_user_character_name = user_character_name
                if not actual_user_character_name and memory_manager and hasattr(memory_manager, 'memories') and 'profile' in memory_manager.memories:
                    profile = memory_manager.memories.get('profile', {})
                    actual_user_character_name = profile.get('character_name')
                
                # 如果都获取不到，才使用默认值
                if not actual_user_character_name:
                    actual_user_character_name = "用户"
                
                print(f"最终用户角色名: '{actual_user_character_name}'")
                
                # 使用LLM检测用户输入中提及的其他角色
                mentioned_character_ids = character_graph.detect_mentioned_characters_by_llm(
                    input_text, self.current_character, actual_user_character_name
                )
                
                # 如果检测到角色提及，获取关系上下文
                # if mentioned_character_ids:
                relationship_context = character_graph.get_character_relationships_context(
                    mentioned_character_ids, actual_user_character_name
                )
                
                # 记录日志
                logger = logging.getLogger(__name__)
                logger.info(f"检测到角色提及: {mentioned_character_ids}, 用户角色: {actual_user_character_name}, AI角色: {self.current_character}")
                
                # 如果有关系上下文，添加到历史中
                if relationship_context:
                    history = relationship_context + "\n\n" + history if history else relationship_context
                    logger.info(f"已添加{self.current_character}关系上下文到prompt中")
                        
            except Exception as e:
                # 图谱功能出错时不影响正常对话
                logger = logging.getLogger(__name__)
                logger.warning(f"{self.current_character}图谱功能出错(流式DeepSeek): {e}")
        
        # 记忆搜索已经在memory_manager.get_enhanced_memory_context中完成
        # 这里不需要额外的文档检索

        # 清空之前的tokens并创建一个队列来实时获取tokens
        self.streaming_handler.clear()
        
        # 创建实时流式回调处理器
        class RealTimeStreamHandler(BaseCallbackHandler):
            def __init__(self):
                self.tokens = []
                
            def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
                self.tokens.append(token)
        # model_manager.display_prompt_versions(history=history, input_text=input_text)
        chat_prompt = self.template_chat.format(history=history, input=input_text)
        logger.info(f"生成回复的prompt: {chat_prompt}")

        realtime_handler = RealTimeStreamHandler()
        
        # 临时替换回调处理器
        original_callbacks = self.chain_stream.llm.callbacks
        self.chain_stream.llm.callbacks = [realtime_handler]
        
        try:
            # 使用线程运行预测，同时实时yield tokens
            import threading
            import time
            from queue import Queue
            
            result_queue = Queue()
            error_queue = Queue()
            
            def run_prediction():
                try:
                    result = self.chain_stream.predict(history=history, input=input_text)
                    result_queue.put(result)
                except Exception as e:
                    error_queue.put(e)
            
            # 启动预测线程
            prediction_thread = threading.Thread(target=run_prediction)
            prediction_thread.start()
            
            # 实时产出tokens
            yielded_count = 0
            while prediction_thread.is_alive() or yielded_count < len(realtime_handler.tokens):
                # 产出新的tokens
                while yielded_count < len(realtime_handler.tokens):
                    yield realtime_handler.tokens[yielded_count]
                    yielded_count += 1
                
                # 短暂休眠
                time.sleep(0.01)
            
            # 等待预测完成
            prediction_thread.join()
            
            # 检查是否有错误
            if not error_queue.empty():
                raise error_queue.get()
            
            # 获取最终结果并保存到记忆
            if not result_queue.empty():
                result = result_queue.get()
                
                # 🔥 保存到会话管理器（替代全局memory）
                self.session_manager.save_conversation_to_session(current_session_id, input_text, result)
                
                # 保存到用户记忆系统
                if memory_manager:
                    # 保存对话（使用LLM智能分类，不传递importance_score）
                    memory_manager.save_conversation(input_text, result)
        
        finally:
            # 恢复原始回调处理器
            self.chain_stream.llm.callbacks = original_callbacks

    def generate_response_stream(self, input_text: str, user_id: str = None, relationship: str = None, user_character_name: str = None, session_id: str = None):
        """使用本地模型进行流式生成（LangChain方式）"""
        if self.chain_stream is None:
            raise RuntimeError("流式模型尚未加载，请先调用 load_model")
        
        # 确保用户ID存在
        if not user_id:
            user_id = "default_user"
        
        # 获取用户记忆管理器
        memory_manager = self.get_user_memory_manager(user_id, relationship) if user_id else None
        
        # 更新用户档案信息（存储用户角色名和ID）
        if memory_manager and user_character_name:
            # 确保用户档案存在
            if not hasattr(memory_manager, 'memories') or 'profile' not in memory_manager.memories:
                if not hasattr(memory_manager, 'memories'):
                    memory_manager.memories = {}
                memory_manager.memories['profile'] = {}
            
            # 更新用户档案中的角色信息
            profile = memory_manager.memories['profile']
            profile['character_name'] = user_character_name
            profile['character_id'] = user_id
            profile['relationship_with_ai'] = relationship
            print(f"✅ 用户档案已更新: 角色名={user_character_name}, ID={user_id}, 关系={relationship}")
        
        # 🔥 使用会话管理器获取历史记录
        if session_id:
            # 使用指定会话ID
            current_session_id = session_id
        else:
            # 获取或创建用户的活跃会话
            current_session_id = self.session_manager.get_or_create_active_session(user_id, user_character_name)
        
        # 从会话管理器获取历史记录
        history = self.session_manager.get_session_history(current_session_id, format_for_langchain=True)
        
        # 获取用户相关记忆上下文
        memory_context = ""
        if memory_manager:
            # 使用增强的记忆上下文（包含语义搜索）
            memory_context = memory_manager.get_enhanced_memory_context(input_text)
            # 如果有记忆上下文，将其添加到历史中
            if memory_context:
                history = memory_context + "\n\n" + history if history else memory_context
        
        # 角色知识图谱功能集成（本地流式）
        relationship_context = ""
        if user_id and self.current_character:
            try:
                # 获取当前角色的图谱实例
                character_graph = get_relationships_graph(self.current_character)
                
                # 获取用户角色名（优先使用传入的参数，其次从用户档案中获取）
                print(f"🔍 [DEBUG] 传入参数: user_character_name='{user_character_name}'")
                
                actual_user_character_name = user_character_name
                if not actual_user_character_name and memory_manager and hasattr(memory_manager, 'memories') and 'profile' in memory_manager.memories:
                    profile = memory_manager.memories.get('profile', {})
                    actual_user_character_name = profile.get('character_name')
                
                # 如果都获取不到，才使用默认值
                if not actual_user_character_name:
                    actual_user_character_name = "用户"
                
                print(f"🔍 [DEBUG] 最终用户角色名: '{actual_user_character_name}'")
                
                # 使用LLM检测用户输入中提及的其他角色
                mentioned_character_ids = character_graph.detect_mentioned_characters_by_llm(
                    input_text, self.current_character, actual_user_character_name
                )
                
                # 如果检测到角色提及，获取关系上下文
                # if mentioned_character_ids:
                relationship_context = character_graph.get_character_relationships_context(
                    mentioned_character_ids, actual_user_character_name
                )
                
                # 记录日志
                logger = logging.getLogger(__name__)
                logger.info(f"检测到角色提及: {mentioned_character_ids}, 用户角色: {actual_user_character_name}, AI角色: {self.current_character}")
                
                # 如果有关系上下文，添加到历史中
                if relationship_context:
                    history = relationship_context + "\n\n" + history if history else relationship_context
                    logger.info(f"已添加{self.current_character}关系上下文到prompt中")
                        
            except Exception as e:
                # 图谱功能出错时不影响正常对话
                logger = logging.getLogger(__name__)
                logger.warning(f"{self.current_character}图谱功能出错(本地流式): {e}")
        
        # 记忆搜索已经在memory_manager.get_enhanced_memory_context中完成
        # 这里不需要额外的文档检索
        context = ""

        # 清空之前的tokens并创建一个队列来实时获取tokens
        self.streaming_handler.clear()
        
        # 创建实时流式回调处理器
        class RealTimeStreamHandler(BaseCallbackHandler):
            def __init__(self):
                self.tokens = []
                
            def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
                self.tokens.append(token)

        realtime_handler = RealTimeStreamHandler()
        
        # 临时替换回调处理器
        original_callbacks = self.chain_stream.llm.callbacks
        self.chain_stream.llm.callbacks = [realtime_handler]
        
        try:
            # 使用线程运行预测，同时实时yield tokens
            import threading
            import time
            from queue import Queue
            
            result_queue = Queue()
            error_queue = Queue()
            
            def run_prediction():
                try:
                    result = self.chain_stream.predict(history=history, input=input_text)
                    result_queue.put(result)
                except Exception as e:
                    error_queue.put(e)
            
            # 启动预测线程
            prediction_thread = threading.Thread(target=run_prediction)
            prediction_thread.start()
            
            # 实时产出tokens
            yielded_count = 0
            while prediction_thread.is_alive() or yielded_count < len(realtime_handler.tokens):
                # 产出新的tokens
                while yielded_count < len(realtime_handler.tokens):
                    yield realtime_handler.tokens[yielded_count]
                    yielded_count += 1
                
                # 短暂休眠
                time.sleep(0.01)
            
            # 等待预测完成
            prediction_thread.join()
            
            # 检查是否有错误
            if not error_queue.empty():
                raise error_queue.get()
            
            # 获取最终结果并保存到记忆
            if not result_queue.empty():
                result = result_queue.get()
                
                # 🔥 保存到会话管理器（替代全局memory）
                self.session_manager.save_conversation_to_session(current_session_id, input_text, result)
                
                # 保存到用户记忆系统
                if memory_manager:
                    # 保存对话（使用LLM智能分类，不传递importance_score）
                    memory_manager.save_conversation(input_text, result)
        
        finally:
            # 恢复原始回调处理器
            self.chain_stream.llm.callbacks = original_callbacks

model_manager = ModelManager()
