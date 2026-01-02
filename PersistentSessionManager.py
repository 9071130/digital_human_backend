"""
持久化会话管理器
解决当前全局会话混乱问题，实现真正的多用户、多会话隔离和持久化存储
"""

import os
import json
import uuid
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

class PersistentSessionManager:
    """持久化会话管理器 - 支持多用户多会话隔离和持久化存储"""
    
    def __init__(self, base_path: str = "session_storage"):
        """
        初始化会话管理器
        
        Args:
            base_path: 会话存储基础路径
        """
        self.base_path = base_path
        self.sessions_in_memory = {}  # session_id -> {"memory": ConversationMemory, "metadata": {}}
        self.user_sessions = defaultdict(list)  # user_id -> [session_ids]
        self.active_sessions = {}  # user_id -> session_id
        
        # 确保目录结构存在
        self._ensure_directory_structure()
        
        # 加载已存在的会话索引
        self._load_session_indexes()
        
        logger.info(f"持久化会话管理器初始化完成 - 存储路径: {self.base_path}")
    
    def _ensure_directory_structure(self):
        """确保必要的目录结构存在"""
        os.makedirs(self.base_path, exist_ok=True)
        os.makedirs(f"{self.base_path}/users", exist_ok=True)
        os.makedirs(f"{self.base_path}/sessions", exist_ok=True)
    
    def _load_json(self, filepath: str, default: Any = None) -> Any:
        """安全地加载JSON文件"""
        if not os.path.exists(filepath):
            return default if default is not None else {}
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"加载JSON文件失败 {filepath}: {e}")
            return default if default is not None else {}
    
    def _save_json(self, filepath: str, data: Any):
        """安全地保存JSON文件"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存JSON文件失败 {filepath}: {e}")
    
    def _load_session_indexes(self):
        """加载所有用户的会话索引"""
        users_dir = f"{self.base_path}/users"
        if not os.path.exists(users_dir):
            return
        
        for user_dir in os.listdir(users_dir):
            user_path = f"{users_dir}/{user_dir}"
            if os.path.isdir(user_path):
                # 加载用户的会话索引
                index_file = f"{user_path}/session_index.json"
                user_data = self._load_json(index_file, {
                    "sessions": [],
                    "active_session": None
                })
                
                self.user_sessions[user_dir] = user_data.get("sessions", [])
                if user_data.get("active_session"):
                    self.active_sessions[user_dir] = user_data["active_session"]
        
        logger.info(f"已加载 {len(self.user_sessions)} 个用户的会话索引")
    
    def _save_user_session_index(self, user_id: str):
        """保存用户的会话索引"""
        user_dir = f"{self.base_path}/users/{user_id}"
        os.makedirs(user_dir, exist_ok=True)
        
        index_data = {
            "sessions": self.user_sessions[user_id],
            "active_session": self.active_sessions.get(user_id),
            "last_updated": datetime.now().isoformat()
        }
        
        index_file = f"{user_dir}/session_index.json"
        self._save_json(index_file, index_data)
    
    def create_new_session(self, user_id: str, user_name: str, session_name: str = None) -> str:
        """
        为用户创建新会话
        
        Args:
            user_id: 用户ID
            user_name: 用户名称
            session_name: 会话名称（可选）· 
            
        Returns:
            新会话的ID
        """
        session_id = str(uuid.uuid4())
        current_time = datetime.now().isoformat()
        
        # 生成默认会话名
        if not session_name:
            session_name = f"会话 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        # 创建会话元数据
        session_metadata = {
            "session_id": session_id,
            "user_id": user_id,
            "user_name": user_name,  # 新增用户名称
            "session_name": session_name,
            "created_at": current_time,
            "last_activity": current_time,
            "message_count": 0,
            "status": "active"
        }
        
        # 创建会话历史记录
        session_data = {
            "metadata": session_metadata,
            "conversation_history": [],  # [{"input": "...", "output": "...", "timestamp": "..."}]
            "langchain_memory_buffer": ""  # 用于LangChain的格式化历史
        }
        
        # 保存会话到磁盘
        session_file = f"{self.base_path}/sessions/{session_id}.json"
        self._save_json(session_file, session_data)
        
        # 更新用户会话索引
        if user_id not in self.user_sessions:
            self.user_sessions[user_id] = []
        self.user_sessions[user_id].append(session_id)
        
        # 设置为活跃会话
        self.active_sessions[user_id] = session_id
        
        # 保存用户索引
        self._save_user_session_index(user_id)
        
        logger.info(f"新会话创建成功 - 用户: {user_id}, 会话ID: {session_id}, 名称: {session_name}")
        return session_id
    
    def get_or_create_active_session(self, user_id: str, user_name: str = None) -> str:
        """
        获取用户的活跃会话，如果没有则创建新会话
        
        Args:
            user_id: 用户ID
            user_name: 用户名称（创建新会话时需要）
            
        Returns:
            活跃会话ID
        """
        # 检查是否有活跃会话
        if user_id in self.active_sessions:
            session_id = self.active_sessions[user_id]
            # 验证会话是否存在
            if self._session_exists(session_id):
                return session_id
        
        # 没有活跃会话，创建新会话
        if not user_name:
            user_name = f"用户{user_id}"  # 提供默认用户名
        return self.create_new_session(user_id, user_name)
    
    def _session_exists(self, session_id: str) -> bool:
        """检查会话是否存在"""
        session_file = f"{self.base_path}/sessions/{session_id}.json"
        return os.path.exists(session_file)
    
    def _load_session_from_disk(self, session_id: str) -> Optional[Dict]:
        """从磁盘加载会话数据"""
        session_file = f"{self.base_path}/sessions/{session_id}.json"
        return self._load_json(session_file, None)
    
    def _save_session_to_disk(self, session_id: str, session_data: Dict):
        """保存会话数据到磁盘"""
        session_file = f"{self.base_path}/sessions/{session_id}.json"
        self._save_json(session_file, session_data)
    
    def get_session_history(self, session_id: str, format_for_langchain: bool = True) -> str:
        """
        获取会话历史记录
        
        Args:
            session_id: 会话ID
            format_for_langchain: 是否格式化为LangChain需要的格式
            
        Returns:
            格式化的历史记录字符串
        """
        session_data = self._load_session_from_disk(session_id)
        if not session_data:
            return ""
        
        if format_for_langchain:
            # 返回LangChain格式的历史
            langchain_buffer = session_data.get("langchain_memory_buffer", "")
            if langchain_buffer:
                return "以下是你和对方的对话历史：\n" + langchain_buffer
            return ""
        else:
            # 返回原始对话历史
            history = session_data.get("conversation_history", [])
            formatted_history = []
            for entry in history:
                formatted_history.append(f"你: {entry['input']}")
                formatted_history.append(f"对方: {entry['output']}")
            return "\n".join('以下是你和对方的对话历史：\n' + formatted_history)
    
    def save_conversation_to_session(self, session_id: str, input_text: str, output_text: str):
        """
        保存对话到指定会话
        
        Args:
            session_id: 会话ID
            input_text: 用户输入
            output_text: AI输出
        """
        session_data = self._load_session_from_disk(session_id)
        if not session_data:
            logger.error(f"会话不存在: {session_id}")
            return
        
        current_time = datetime.now().isoformat()
        
        # 添加到对话历史
        conversation_entry = {
            "input": input_text,
            "output": output_text,
            "timestamp": current_time
        }
        session_data["conversation_history"].append(conversation_entry)
        
        # 更新LangChain格式的缓冲区
        current_buffer = session_data.get("langchain_memory_buffer", "")
        new_buffer_content = f"对方说：{input_text}\n你说：{output_text}\n"
        session_data["langchain_memory_buffer"] = current_buffer + new_buffer_content
        
        # 实现滑动窗口机制（限制历史长度）
        max_history_length = 50  # 最多保留50轮对话
        if len(session_data["conversation_history"]) > max_history_length:
            # 移除最旧的对话
            session_data["conversation_history"] = session_data["conversation_history"][-max_history_length:]
            
            # 重新构建LangChain缓冲区
            buffer_lines = []
            for entry in session_data["conversation_history"]:
                buffer_lines.append(f"对方说：{entry['input']}")
                buffer_lines.append(f"你说：{entry['output']}")
            session_data["langchain_memory_buffer"] = "\n".join(buffer_lines) + "\n"
        
        # 更新元数据
        session_data["metadata"]["last_activity"] = current_time
        session_data["metadata"]["message_count"] += 1
        
        # 保存到磁盘
        self._save_session_to_disk(session_id, session_data)
        
        logger.debug(f"对话已保存到会话 {session_id}, 消息计数: {session_data['metadata']['message_count']}")
    
    def switch_session(self, user_id: str, session_id: str) -> bool:
        """
        切换用户的活跃会话
        
        Args:
            user_id: 用户ID
            session_id: 目标会话ID
            
        Returns:
            切换是否成功
        """
        # 验证会话存在且属于该用户
        if session_id not in self.user_sessions.get(user_id, []):
            logger.error(f"会话不属于用户 - 用户: {user_id}, 会话: {session_id}")
            return False
        
        if not self._session_exists(session_id):
            logger.error(f"会话不存在: {session_id}")
            return False
        
        # 切换活跃会话
        self.active_sessions[user_id] = session_id
        self._save_user_session_index(user_id)
        
        logger.info(f"用户会话已切换 - 用户: {user_id}, 新会话: {session_id}")
        return True
    
    # def list_user_sessions(self, user_id: str) -> List[Dict]:
    #     """
    #     获取用户的所有会话列表（包含会话历史）
        
    #     Args:
    #         user_id: 用户ID
            
    #     Returns:
    #         包含会话历史的会话信息列表
    #     """
    #     sessions = []
    #     user_session_ids = self.user_sessions.get(user_id, [])
        
    #     for session_id in user_session_ids:
    #         session_data = self._load_session_from_disk(session_id)
    #         if session_data:
    #             metadata = session_data["metadata"]
                
    #             # 格式化会话历史为可读格式
    #             history = session_data.get("conversation_history", [])
    #             formatted_history = []
    #             for entry in history:
    #                 formatted_history.append(f"Human: {entry['input']}")
    #                 formatted_history.append(f"Assistant: {entry['output']}")
    #             history_text = "\n".join(formatted_history)
                
    #             sessions.append({
    #                 "session_id": session_id,
    #                 "session_name": metadata["session_name"],
    #                 "user_id": metadata["user_id"],
    #                 "user_name": metadata.get("user_name", ""),  # 包含用户名
    #                 "created_at": metadata["created_at"],
    #                 "last_activity": metadata["last_activity"],
    #                 "message_count": metadata["message_count"],
    #                 "is_active": (session_id == self.active_sessions.get(user_id)),
    #                 "conversation_history": history_text  # 包含完整的会话历史
    #             })
        
    #     # 按最后活动时间倒序排列
    #     sessions.sort(key=lambda x: x["last_activity"], reverse=True)
    #     return sessions
    
    def list_all_sessions(self) -> List[Dict]:
        """
        获取所有用户的所有会话列表（包含会话历史）
        
        Returns:
            包含所有用户会话历史的会话信息列表
        """
        all_sessions = []
        
        # 遍历所有用户
        for user_id in self.user_sessions.keys():
            user_session_ids = self.user_sessions.get(user_id, [])
            
            for session_id in user_session_ids:
                session_data = self._load_session_from_disk(session_id)
                if session_data:
                    metadata = session_data["metadata"]
                    
                    # 格式化会话历史为可读格式
                    history = session_data.get("conversation_history", [])
                    formatted_history = []
                    for entry in history:
                        formatted_history.append(f"Human: {entry['input']}")
                        formatted_history.append(f"Assistant: {entry['output']}")
                    history_text = "\n".join(formatted_history)
                    
                    all_sessions.append({
                        "session_id": session_id,
                        "session_name": metadata["session_name"],
                        "user_id": metadata["user_id"],
                        "user_name": metadata.get("user_name", ""),  # 包含用户名
                        "created_at": metadata["created_at"],
                        "last_activity": metadata["last_activity"],
                        "message_count": metadata["message_count"],
                        "is_active": (session_id == self.active_sessions.get(user_id)),
                        "conversation_history": history_text  # 包含完整的会话历史
                    })
        
        # 按最后活动时间倒序排列
        all_sessions.sort(key=lambda x: x["last_activity"], reverse=True)
        return all_sessions


# 创建全局会话管理器实例
persistent_session_manager = PersistentSessionManager()
