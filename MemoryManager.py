import os
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import uuid
from pathlib import Path
import numpy as np
from collections import defaultdict
import re
import logging

# 导入高级功能所需的模块
from RAGVectorDatabase import RAGVectorDatabase
from RelationshipGraphManager import RelationshipGraphManager
from relationships_map import get_relationships_graph

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 禁用httpx的HTTP请求日志
logging.getLogger("httpx").setLevel(logging.WARNING)

class MemoryManager:
    """统一的数字生命记忆管理系统 - 包含基础、高级和增强功能"""
    
    def __init__(self, user_id: str, character_name: str):
        """
        初始化记忆管理器
        Args:
            user_id: 用户唯一标识
            character_name: 角色名称（如：朱元璋）
        """
        # === 基础功能初始化 ===
        self.user_id = user_id or "default_user"
        self.character_name = character_name
        self.memory_base_path = "memory_storage"
        self.user_memory_path = f"{self.memory_base_path}/users/{self.user_id}"
        self.shared_memory_path = f"{self.memory_base_path}/shared/{self.character_name}"
        
        # 确保目录结构存在
        self._ensure_directory_structure()
        
        # 加载或初始化记忆
        self.memories = self._load_all_memories()
        
        # === 高级功能初始化 ===
        # 启用LLM智能评分
        self.use_llm_scoring = True
        
        # 初始化RAG向量数据库
        try:
            self.rag_db = RAGVectorDatabase(user_id, character_name)
            logger.info(f"RAG向量数据库已初始化 - 用户: {user_id}")
        except Exception as e:
            logger.error(f"RAG向量数据库初始化失败: {e}")
            self.rag_db = None
        
        # 关系类型对应的初始亲密度和设置
        self.relationship_settings = {
            "spouse": {"intimacy": 1.0, "relationship_level": "close_friend"},
            "mother": {"intimacy": 0.95, "relationship_level": "close_friend"},
            "father": {"intimacy": 0.95, "relationship_level": "close_friend"},
            "child": {"intimacy": 0.9, "relationship_level": "close_friend"},
            "sibling": {"intimacy": 0.85, "relationship_level": "close_friend"},
            "grandparent": {"intimacy": 0.9, "relationship_level": "close_friend"},
            "grandchild": {"intimacy": 0.9, "relationship_level": "close_friend"},
            "relative": {"intimacy": 0.7, "relationship_level": "friend"},
            "close_friend": {"intimacy": 0.8, "relationship_level": "friend"},
            "friend": {"intimacy": 0.6, "relationship_level": "friend"},
            "colleague": {"intimacy": 0.4, "relationship_level": "acquaintance"},
            "classmate": {"intimacy": 0.5, "relationship_level": "acquaintance"},
            "acquaintance": {"intimacy": 0.3, "relationship_level": "acquaintance"},
            "stranger": {"intimacy": 0.1, "relationship_level": "acquaintance"}
        }
        
        # === 增强功能初始化 ===
        # 初始化全局关系图谱管理器（所有用户共享同一个实例）
        self.relationship_manager = RelationshipGraphManager(character_name)
        
        # 初始化角色知识图谱（基于角色名查询）
        self.character_graph = get_relationships_graph(character_name)
        
        # 关系推理配置
        self.enable_relationship_inference = True
        self.auto_update_relationships = True
        
        logger.info(f"统一记忆管理器已初始化 - 用户: {user_id}, 角色: {character_name}")
    
    # ========== 基础记忆管理功能 ==========
    
    def _ensure_directory_structure(self):
        """确保必要的目录结构存在"""
        # 用户专属记忆目录
        os.makedirs(f"{self.user_memory_path}/conversation_history", exist_ok=True)
        
        # 共享记忆目录（角色的核心记忆）
        os.makedirs(self.shared_memory_path, exist_ok=True)
    
    def _load_json(self, filepath: str, default: Any = None) -> Any:
        """安全地加载JSON文件"""
        if not os.path.exists(filepath):
            return default if default is not None else {}
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载JSON文件失败 {filepath}: {e}")
            return default if default is not None else {}
    
    def _save_json(self, filepath: str, data: Any):
        """安全地保存JSON文件"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存JSON文件失败 {filepath}: {e}")
    
    def _load_all_memories(self) -> Dict:
        """加载所有记忆数据"""
        return {
            # 用户画像和关系
            "profile": self._load_json(f"{self.user_memory_path}/profile.json", {
                "user_id": self.user_id,
                "first_interaction": datetime.now().isoformat(),
                "relationship": "acquaintance",  # 熟人关系程度
                "interaction_count": 0
            }),
            
            # 长期记忆（重要事件、承诺等）
            "long_term": self._load_json(f"{self.user_memory_path}/long_term_memory.json", {
                "important_events": [],
                "promises": [],
                "shared_memories": [],
                "user_preferences": {}
            }),
            
            # 短期记忆（最近对话的摘要）
            "short_term": self._load_json(f"{self.user_memory_path}/short_term_memory.json", {
                "recent_topics": [],
                "unfinished_conversations": [],
                "emotional_states": []
            }),
            
            # 核心记忆（从训练数据中提取的角色特征）
            "core": self._load_json(f"{self.shared_memory_path}/core_memory.json", {
                "personality": {},
                "knowledge_base": {},
                "behavioral_patterns": {}
            })
        }
    
    def _update_user_profile(self):
        """更新用户画像"""
        self.memories["profile"]["interaction_count"] += 1
        self.memories["profile"]["last_interaction"] = datetime.now().isoformat()
        
        # 根据互动次数更新关系程度
        count = self.memories["profile"]["interaction_count"]
        if count > 50:
            self.memories["profile"]["relationship"] = "close_friend"  # 亲密朋友
        elif count > 20:
            self.memories["profile"]["relationship"] = "friend"  # 朋友
        elif count > 5:
            self.memories["profile"]["relationship"] = "acquaintance"  # 熟人
        
        self._save_json(f"{self.user_memory_path}/profile.json", self.memories["profile"])
    
    def _update_short_term_memory(self, input_text: str, response: str = None):
        """更新短期记忆（仅基于用户输入）"""
        # 更新最近话题列表（保持最新的10个）
        recent_topics = self.memories["short_term"]["recent_topics"]
        recent_topics.insert(0, {
            "topic": input_text[:50] + "..." if len(input_text) > 50 else input_text,
            "timestamp": datetime.now().isoformat(),
            "summary": f"用户输入：{input_text[:100]}...",
            "user_input": input_text[:100] + "..." if len(input_text) > 100 else input_text
        })
        
        # 只保留最近的10个话题
        self.memories["short_term"]["recent_topics"] = recent_topics[:10]
        
        self._save_json(f"{self.user_memory_path}/short_term_memory.json", 
                       self.memories["short_term"])
    
    def _update_long_term_memory(self, input_text: str, response: str = None, 
                                importance_score: float = 0.5):
        """更新长期记忆（仅基于用户输入）"""
        # 添加重要事件（基于用户输入）
        self.memories["long_term"]["important_events"].append({
            "event": f"用户输入：{input_text[:100]}...",
            "timestamp": datetime.now().isoformat(),
            "importance": importance_score,
            "user_input": input_text
        })
        
        self._save_json(f"{self.user_memory_path}/long_term_memory.json", 
                       self.memories["long_term"])
    
    def calculate_memory_classification_llm(self, input_text: str, response: str) -> Dict:
        """
        使用大模型进行智能记忆分类：重要性评分 + 可共享性判断 + 记忆类型
        
        Returns:
            {
                "importance": 0.0-1.0,
                "is_shareable": true/false,
                "memory_types": ["short_term", "long_term", "shared"],
                "privacy_level": "private/semi_private/public", 
                "share_reason": "原因说明"
            }
        """
        try:
            from openai import OpenAI
            import json
            import os
            from dotenv import load_dotenv
            
            # 加载环境变量
            load_dotenv()
            api_key = os.getenv('DEEPSEEK_API_KEY')
            
            if not api_key:
                raise ValueError("未找到 DEEPSEEK_API_KEY，LLM分类功能不可用")
            
            # 创建客户端
            client = OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com"
            )
            
            # 构建智能分类提示词
            prompt = f"""请分析以下对话，从重要性和共享性两个维度进行分类。

【重要性评分标准（0-1）】：
- 0.0-0.2：问候、天气闲聊等无价值内容
- 0.2-0.4：日常对话（"在干嘛"、"吃了吗"）
- 0.4-0.6：有信息价值（喜好、安排、一般问题）
- 0.6-0.8：重要信息（承诺、家人事件、健康）
- 0.8-1.0：极重要（纪念日、用户明确要求"记住"）

【共享记忆判断标准】：
应该共享：
- 用户明确提到"告诉XX"、"让XX知道"、"分享给"
- 涉及多人的事件、约定、承诺
- 公开性的信息、历史事件
- 与其他角色相关的重要信息

不应该共享：
- 纯个人情感倾诉（除非涉及他人）
- 与其他用户无关的个人事务

用户输入：{input_text}

请返回严格的JSON格式：
{{
    "importance": 0.0到1.0的数字,
    "is_shareable": true或false,
    "share_reason": "判断原因的简短说明"
}}

注意：记忆类型将由系统根据重要性和可共享性自动决定，无需在回复中包含memory_types字段。"""
            
            # 调用DeepSeek API
            response_api = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "你是记忆分类专家，只返回标准JSON格式结果。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=200
            )
            
            result_text = response_api.choices[0].message.content.strip()
            
            # 清理LLM返回的JSON格式标记
            if result_text.startswith("```json"):
                result_text = result_text[7:]  # 移除开头的 ```json
            if result_text.startswith("```"):
                result_text = result_text[3:]   # 移除开头的 ```
            if result_text.endswith("```"):
                result_text = result_text[:-3]  # 移除结尾的 ```
            result_text = result_text.strip()
            
            print(f"清理后的JSON内容: {result_text}")
            
            # 解析JSON结果
            try:
                result = json.loads(result_text)
                
                # 验证和修正结果
                result["importance"] = max(0.0, min(1.0, float(result.get("importance", 0.5))))
                result["is_shareable"] = bool(result.get("is_shareable", False))
                result["share_reason"] = result.get("share_reason", "自动判断")
                
                # memory_types 将由系统根据重要性和可共享性决定，无需从LLM返回中获取
                result["memory_types"] = []  # 占位符，实际值由调用方决定
                
                print(f"LLM记忆分类: 重要性={result['importance']}, 可共享={result['is_shareable']}")
                return result
                
            except json.JSONDecodeError:
                print(f"JSON解析失败，LLM回复: {result_text}")
                # 返回默认分类结果
                return {
                    "importance": 0.5,
                    "is_shareable": False,
                    "memory_types": [],  # 将由系统决定
                    "share_reason": "JSON解析失败，使用默认值"
                }
            
        except Exception as e:
            print(f"LLM记忆分类失败: {e}")
            # 返回默认分类结果
            return {
                "importance": 0.5,
                "is_shareable": False,
                "memory_types": [],  # 将由系统决定
                "share_reason": f"LLM调用失败: {str(e)}"
            }

    def calculate_importance_score_llm(self, input_text: str, response: str) -> float:
        """
        使用大模型进行智能重要性评分（向后兼容方法）
        """
        classification = self.calculate_memory_classification_llm(input_text, response)
        return classification["importance"]
    

    
    # ========== 高级记忆管理功能 ==========
    
    def update_relationship(self, relationship_type: str):
        """
        根据前端传来的关系类型更新用户关系
        Args:
            relationship_type: 关系类型（如：mother, father, spouse等）
        """
        if not relationship_type:
            return
        
        # 获取关系设置
        settings = self.relationship_settings.get(
            relationship_type.lower(), 
            self.relationship_settings["acquaintance"]
        )
        
        # 更新用户画像（每次都更新，确保关系类型正确）
        self.memories["profile"]["relationship_type"] = relationship_type
        self.memories["profile"]["relationship"] = settings["relationship_level"]
        self.memories["profile"]["intimacy_score"] = settings["intimacy"]
        
        # 为子女关系添加特殊标记
        if relationship_type == "child":
            if "identity_info" not in self.memories["profile"]:
                self.memories["profile"]["identity_info"] = {}
            self.memories["profile"]["identity_info"]["is_royal_child"] = True
            self.memories["profile"]["identity_info"]["title"] = "皇子"
        
        # 保存到文件
        self._save_json(f"{self.user_memory_path}/profile.json", self.memories["profile"])
        
        print(f"用户关系已更新: {relationship_type} (亲密度: {settings['intimacy']})")
    
    def save_conversation(self, input_text: str, response: str, 
                         importance_score: float = None, 
                         mentioned_users: List[str] = None):
        """
        智能保存对话到多种记忆类型：短期、长期、共享
        集成了基础、高级和增强功能
        
        Args:
            input_text: 用户输入
            response: AI回复
            importance_score: 手动指定的重要性评分（可选）
            mentioned_users: 对话中提及的其他用户ID列表
        """
        logger.info(f"开始智能记忆分类和保存 - 用户: {self.user_id}")
        
        # 使用新的LLM记忆分类功能
        if importance_score is None:
            memory_classification = self.calculate_memory_classification_llm(input_text, response)
        else:
            # 如果手动指定了重要性评分，使用简化分类
            memory_classification = {
                "importance": importance_score,
                "is_shareable": False,  # 手动评分默认不共享
                "memory_types": ["short_term"],  # 将根据重要性重新决定
                "share_reason": "手动评分"
            }
        
        importance = memory_classification["importance"]
        is_shareable = memory_classification["is_shareable"]
        share_reason = memory_classification["share_reason"]
        
        # 根据用户要求重新决定记忆类型
        memory_types = []
        
        # 1. 长期/短期记忆：根据重要性评分决定
        if importance <= 0.7 and importance >= 0.3:
            memory_types.append("short_term")  # 低重要性 -> 短期记忆
        elif importance > 0.7:
            memory_types.extend(["short_term", "long_term"])  # 中高重要性 -> 短期+长期
        
        # 2. 共享记忆：只根据LLM的"可否共享"标识决定，不管重要性
        if is_shareable:
            memory_types.append("shared")
        
        logger.info(f"记忆分类结果 - 重要性: {importance}, 可共享: {is_shareable}, 类型: {memory_types}")
        
        # 根据分类结果保存到不同的记忆系统
        save_results = {
            "short_term": False,
            "long_term": False, 
            "shared": False,
            "personal_rag": False
        }
        
        # 1. 基础保存流程（来自原MemoryManager）
        # 保存到对话历史（仅保存用户输入）
        conversation_entry = {
            "timestamp": datetime.now().isoformat(),
            "user_input": input_text,
            "importance": importance,
            "conversation_id": str(uuid.uuid4())
        }
        
        # 保存到当天的对话文件
        today = datetime.now().strftime("%Y-%m-%d")
        history_file = f"{self.user_memory_path}/conversation_history/{today}.json"
        
        daily_history = self._load_json(history_file, [])
        daily_history.append(conversation_entry)
        self._save_json(history_file, daily_history)
        
        # 更新用户画像
        self._update_user_profile()
        
        # 2. 短期和长期记忆（个人记忆）
        if "short_term" in memory_types:
            self._update_short_term_memory(input_text, None)
            save_results["short_term"] = True
            logger.info(f"短期记忆保存成功 - 内容: {input_text[:50]}...")
        
        if "long_term" in memory_types:
            self._update_long_term_memory(input_text, None, importance)
            save_results["long_term"] = True
            logger.info(f"长期记忆保存成功 - 重要性: {importance}")
        
        # 同步到个人RAG向量数据库
        if self.rag_db and ("short_term" in memory_types or "long_term" in memory_types):
            try:
                self.rag_db.update_conversation_memories(input_text, response, importance)
                save_results["personal_rag"] = True
                logger.info(f"个人RAG向量数据库保存成功 - 重要性: {importance}, 用户输入长度: {len(input_text)} 字符")
            except Exception as e:
                logger.error(f"保存到个人RAG数据库失败: {e}")
        
        # 3. 共享记忆（使用修复后的向量数据库）
        if "shared" in memory_types and is_shareable:
            logger.info(f"开始保存共享记忆 - 涉及用户: {mentioned_users or []}")
            try:
                # 初始化共享记忆向量数据库（如果还没有）
                if not hasattr(self, 'shared_memory_db') or self.shared_memory_db is None:
                    from SharedMemoryVectorDatabase import SharedMemoryVectorDatabase
                    self.shared_memory_db = SharedMemoryVectorDatabase(self.character_name)
                
                # 确定涉及的用户列表
                involved_users = [self.user_id]
                if mentioned_users:
                    involved_users.extend(mentioned_users)
                
                # 构建共享记忆内容（仅保存纯用户输入内容，角色名保存在元数据中）
                # 获取当前用户的角色名
                current_user_character_name = self.memories["profile"].get("character_name", self.user_id)
                shared_content = input_text  # 只存储纯用户输入内容
                
                # 保存到共享记忆向量数据库
                success = self.shared_memory_db.add_shared_memory(
                    content=shared_content,
                    source_user_id=self.user_id,
                    involved_users=involved_users,
                    memory_type="conversation",
                    importance=importance,
                    metadata={
                        "share_reason": share_reason,
                        "original_input": input_text,
                        "mentioned_users": mentioned_users or [],
                        "source_user_character_name": current_user_character_name  # 保存发送者的角色名
                    }
                )
                
                if success:
                    save_results["shared"] = True
                    logger.info(f"共享记忆保存成功 - 涉及用户: {involved_users}, 角色: {current_user_character_name}, 内容: {shared_content[:60]}...")
                else:
                    logger.error(f"共享记忆保存失败 - 涉及用户: {involved_users}")
                    
            except Exception as e:
                logger.error(f"共享记忆保存异常: {e}")
        
        # 4. 处理关系相关信息（增强功能）
        self._process_relationship_information(input_text, response, mentioned_users)
        
        # 如果对话涉及多个用户，添加到共享记忆（增强功能） 这里应该只是保存正常文本的
        if mentioned_users and len(mentioned_users) > 0:
            involved_users = [self.user_id] + mentioned_users
            memory_content = f"{self.user_id}说: {input_text}"
            logger.info(f"创建共享记忆 - 涉及用户: {involved_users}")
            self.relationship_manager.add_shared_memory(
                involved_users, memory_content, "conversation", importance
            )
            logger.info(f"共享记忆创建完成")
        
        # 记录保存统计和详细结果
        save_summary = {
            "user_id": self.user_id,
            "importance": importance,
            "memory_types_requested": memory_types,
            "memory_types_saved": [k for k, v in save_results.items() if v],
            "is_shareable": is_shareable,
            "mentioned_users": mentioned_users or [],
            "share_reason": share_reason,
            "save_results": save_results
        }
        
        logger.info(f"对话保存完成 - 用户: {self.user_id}, 成功: {len([k for k, v in save_results.items() if v])}/{len(memory_types)} 类型")
        return save_summary
    
    def get_shared_memory_database(self):
        """获取或创建共享记忆数据库实例"""
        if not hasattr(self, 'shared_memory_db') or self.shared_memory_db is None:
            try:
                from SharedMemoryVectorDatabase import SharedMemoryVectorDatabase
                self.shared_memory_db = SharedMemoryVectorDatabase(self.character_name)
                logger.info(f"共享记忆向量数据库已初始化 - 角色: {self.character_name}")
            except Exception as e:
                logger.error(f"初始化共享记忆向量数据库失败: {e}")
                self.shared_memory_db = None
        
        return self.shared_memory_db
    
    def get_enhanced_memory_context(self, current_input: str) -> str:
        """
        获取增强的记忆上下文，返回集成个人记忆和共享记忆的搜索结果
        """
        logger.info(f"开始构建增强记忆上下文 - 用户: {self.user_id}")
        
        # 获取关系类型、亲密度和用户角色名
        relationship_type = self.memories["profile"].get("relationship_type", "acquaintance")
        intimacy_score = self.memories["profile"].get("intimacy_score", 0.3)
        user_character_name = self.memories["profile"].get("character_name", "对方")
        
        # 构建增强的上下文
        enhanced_parts = []
        
        # 添加用户身份信息
        if relationship_type:
            enhanced_parts.append(f"【对方：{user_character_name}，是你的{relationship_type}】")
        else:
            enhanced_parts.append(f"【对方：{user_character_name}】")
        
        # 1. 搜索个人记忆（RAG向量数据库）
        logger.info(f"开始搜索个人记忆 - 查询: {current_input[:50]}...")
        rag_memories = []
        if self.rag_db:
            try:
                # 使用纯语义搜索（RAG搜索），只返回最相关的一条
                # min_similarity=0.85 确保返回的结果有足够的相关性
                rag_memories = self.rag_db.search_similar_memories(current_input, top_k=1, min_similarity=0.85)
                
                # 详细记录个人记忆搜索结果
                if rag_memories:
                    logger.info(f"个人记忆RAG语义搜索完成 - 找到 {len(rag_memories)} 条相关记忆:")
                    mem = rag_memories[0]  # 只有一条
                    score = mem.get('similarity', 0)
                    content_preview = mem['content'][:40] + "..." if len(mem['content']) > 40 else mem['content']
                    memory_type = mem.get('memory_type', 'unknown')
                    logger.info(f"最相关{memory_type} - 相似度: {score:.3f} - {content_preview}")
                else:
                    logger.info(f"个人记忆搜索无结果 - 查询: {current_input[:30]}")
                    
            except Exception as e:
                logger.error(f"RAG语义搜索失败: {e}")
                rag_memories = []
        else:
            logger.info(f"⏭跳过个人记忆搜索 - RAG数据库未初始化")
        
        # 2. 搜索共享记忆（使用修复后的向量数据库）
        logger.info(f"开始搜索共享记忆 - 用户权限: {self.user_id}")
        shared_memories = []
        try:
            shared_memory_db = self.get_shared_memory_database()
            if shared_memory_db:
                # 使用纯语义搜索，只返回最相关的一条
                shared_memories = shared_memory_db.search_shared_memories(
                    query=current_input,
                    top_k=1,
                    user_id=self.user_id
                )
                
                # 详细记录共享记忆搜索结果
                if shared_memories:
                    logger.info(f"共享记忆搜索完成 - 找到 {len(shared_memories)} 条相关记忆:")
                    mem = shared_memories[0]  # 只有一条
                    score = mem.get('similarity', 0)
                    content_preview = mem['content'][:40] + "..." if len(mem['content']) > 40 else mem['content']
                    involved_users = mem.get('involved_users', [])
                    other_users = [u for u in involved_users if u != self.user_id]
                    logger.info(f"最相关共享记忆 - 相似度: {score:.3f} - 涉及: {other_users} - {content_preview}")
                else:
                    logger.info(f"共享记忆搜索无结果 - 权限过滤后无可访问记忆")
            else:
                logger.info(f"跳过共享记忆搜索 - 共享数据库未初始化")
        except Exception as e:
            logger.error(f"共享记忆搜索失败: {e}")
        
        # 3. 收集所有相关记忆
        memory_list = []
        
        # 添加个人记忆
        if rag_memories:
            mem = rag_memories[0]
            content = mem['content']
            if len(content) > 100:
                content = content[:100] + "..."
            memory_list.append(f"{user_character_name}说：{content}")
        
        # 添加共享记忆
        if shared_memories:
            mem = shared_memories[0]
            content = mem['content']  # 现在是纯用户输入内容
            
            # 获取记忆相关信息
            metadata = mem.get('metadata', {})
            
            # 从元数据中获取角色名
            character_name = metadata.get('source_user_character_name')
            
            # 如果元数据中没有角色名，使用默认值
            if not character_name or character_name.startswith('用户'):
                character_name = mem.get('source_user', '某人')
            
            # 直接使用content作为对话内容（已经是纯用户输入）
            dialogue_content = content
            if len(dialogue_content) > 100:
                dialogue_content = dialogue_content[:100] + "..."
            
            memory_list.append(f"{character_name}说：{dialogue_content}")
        
        # 4. 如果有记忆，添加记忆提示词
        if memory_list:
            enhanced_parts.append("\n以下是你大脑中的记忆，请根据对话历史，挑选相关的记忆进行参考，不要使用无关的记忆")
            for i, memory in enumerate(memory_list, 1):
                enhanced_parts.append(f"{i}.{memory}")
        
        final_context = "\n".join(enhanced_parts)
        
        # 计算总记忆数
        total_memories = len(rag_memories) + len(shared_memories)
        
        # 详细的记忆搜索总结日志
        logger.info(f"记忆搜索统计总结:")
        logger.info(f"个人记忆: {len(rag_memories)} 条匹配")
        logger.info(f"共享记忆: {len(shared_memories)} 条匹配")
        logger.info(f"上下文长度: {len(final_context)} 字符")
        logger.info(f"总记忆条数: {total_memories} 条")
        
        if total_memories == 0:
            logger.info(f"警告: 未找到任何相关记忆，AI回复将基于基础知识")
        else:
            # 显示最高相关度的记忆
            all_memories = []
            if rag_memories:
                all_memories.extend([(mem, "个人") for mem in rag_memories])
            if shared_memories:
                all_memories.extend([(mem, "共享") for mem in shared_memories])
            
            if all_memories:
                best_memory, memory_type = max(all_memories, 
                    key=lambda x: x[0].get('similarity', 0))
                best_score = best_memory.get('similarity', 0)
                best_content = best_memory['content'][:60] + "..." if len(best_memory['content']) > 60 else best_memory['content']
                logger.info(f"最佳匹配: {memory_type}记忆 - 相关度: {best_score:.3f} - {best_content}")
        
        logger.info(f"增强记忆上下文构建完成 - 用户: {self.user_id}")
        
        return final_context
    
    # ========== 增强记忆管理功能 ==========
    
    # def update_relationship(self, relationship_type: str, target_user_id: str = None):
    #     """
    #     更新用户关系（增强版本）
        
    #     Args:
    #         relationship_type: 与当前用户的关系类型
    #         target_user_id: 目标用户ID（如果涉及与其他用户的关系）
    #     """
    #     logger.info(f"🔗 开始更新用户关系 - 用户: {self.user_id}, 关系类型: {relationship_type}, 目标用户: {target_user_id}")
        
    #     # 调用基础更新关系方法
    #     if not relationship_type:
    #         return
        
    #     # 获取关系设置
    #     settings = self.relationship_settings.get(
    #         relationship_type.lower(), 
    #         self.relationship_settings["acquaintance"]
    #     )
        
    #     # 更新用户画像
    #     self.memories["profile"]["relationship_type"] = relationship_type
    #     self.memories["profile"]["relationship"] = settings["relationship_level"]
    #     self.memories["profile"]["intimacy_score"] = settings["intimacy"]
        
    #     # 为子女关系添加特殊标记
    #     if relationship_type == "child":
    #         if "identity_info" not in self.memories["profile"]:
    #             self.memories["profile"]["identity_info"] = {}
    #         self.memories["profile"]["identity_info"]["is_royal_child"] = True
    #         self.memories["profile"]["identity_info"]["title"] = "皇子"
        
    #     # 保存到文件
    #     self._save_json(f"{self.user_memory_path}/profile.json", self.memories["profile"])
        
    #     logger.info(f"✅ 基础关系更新完成")
        
    #     # 更新全局关系图谱
    #     if target_user_id:
    #         # 如果指定了目标用户，建立用户间关系
    #         logger.info(f"🔗 添加用户间关系: {self.user_id} -> {target_user_id} ({relationship_type})")
    #         self.relationship_manager.add_user_relationship(
    #             self.user_id, target_user_id, relationship_type, 
    #             confidence=1.0, source="explicit"
    #         )
    #     else:
    #         # 建立与数字生命角色的关系（可以用特殊ID表示角色）
    #         character_id = f"CHARACTER_{self.character_name}"
    #         logger.info(f"🔗 添加与角色关系: {self.user_id} -> {character_id} ({relationship_type})")
    #         self.relationship_manager.add_user_relationship(
    #             self.user_id, character_id, relationship_type,
    #             confidence=1.0, source="explicit"
    #         )
            
    #         # 🧠 关系推理：查找与当前用户有相同角色关系的其他用户，建立用户间关系
    #         logger.info(f"🧠 开始推理用户间关系 - 基于关系类型: {relationship_type}")
    #         self._infer_peer_relationships(relationship_type, character_id)
        
    #     logger.info(f"🎉 用户关系更新完成")
    

    

    
    # def _infer_peer_relationships(self, relationship_type: str, character_id: str): # 应该是已经弃用了
    #     """
    #     推理用户间关系：基于与角色的关系推理用户之间的关系
        
    #     Args:
    #         relationship_type: 当前用户与角色的关系类型
    #         character_id: 角色ID
    #     """
    #     try:
    #         logger.info(f"查找与{character_id}有相同关系的其他用户")
            
    #         # 查找所有与角色有相同关系的其他用户
    #         peer_users = self._find_users_with_same_relationship(character_id, relationship_type)
            
    #         if not peer_users:
    #             logger.info("没有找到其他同类关系用户")
    #             return
            
    #         logger.info(f"找到{len(peer_users)}个同类关系用户: {peer_users}")
            
    #         # 根据关系类型推理用户间关系
    #         peer_relationship = self._determine_peer_relationship(relationship_type)
            
    #         if not peer_relationship:
    #             logger.info(f"无法确定关系类型{relationship_type}的用户间关系")
    #             return
            
    #         logger.info(f"推理出用户间关系类型: {peer_relationship}")
            
    #         # 建立与所有同类用户的关系
    #         for peer_user_id in peer_users:
    #             if peer_user_id != self.user_id:  # 避免自己与自己建立关系
    #                 logger.info(f"🔗 建立推理关系: {self.user_id} ↔ {peer_user_id} ({peer_relationship})")
    #                 self.relationship_manager.add_user_relationship(
    #                     self.user_id, peer_user_id, peer_relationship,
    #                     confidence=0.9, source="inferred"
    #                 )
            
    #         logger.info(f"用户间关系推理完成，建立了{len([u for u in peer_users if u != self.user_id])}个关系")
            
    #     except Exception as e:
    #         logger.error(f"关系推理失败: {e}")
    
    # def _find_users_with_same_relationship(self, character_id: str, relationship_type: str) -> List[str]:
    #     """
    #     查找与角色有相同关系类型的其他用户
    #     """
    #     try:
    #         with self.relationship_manager.driver.session(database=self.relationship_manager.neo4j_database) as session:
    #             query = """
    #             MATCH (u:User)-[r:RELATED_TO]->(c:User {user_id: $character_id})
    #             WHERE r.relationship_type = $relationship_type
    #             RETURN u.user_id as user_id
    #             """
                
    #             result = session.run(query, character_id=character_id, relationship_type=relationship_type)
    #             user_ids = [record["user_id"] for record in result]
                
    #             logger.info(f"🔍 查询结果: 找到{len(user_ids)}个用户与{character_id}有{relationship_type}关系")
    #             return user_ids
                
    #     except Exception as e:
    #         logger.error(f"查询同类关系用户失败: {e}")
    #         return []
    
    # def _determine_peer_relationship(self, relationship_type: str) -> Optional[str]:
    #     """
    #     根据与角色的关系类型，确定用户间的关系类型
    #     """
    #     relationship_mapping = {
    #         # 子女关系 → 兄弟姐妹关系
    #         "child": "sibling",
    #         "son": "sibling", 
    #         "daughter": "sibling",
            
    #         # 父母关系 → 夫妻关系（如果都是父母的话）
    #         "parent": "spouse",
    #         "father": "spouse",
    #         "mother": "spouse",
            
    #         # 配偶关系 → 没有固定关系（可能是妻妾关系）
    #         "spouse": "co_spouse",
    #         "wife": "co_wife",
    #         "husband": "co_husband",
            
    #         # 朋友关系 → 同僚关系
    #         "friend": "peer",
    #         "colleague": "peer",
            
    #         # 其他关系
    #         "minister": "colleague",
    #         "general": "colleague"
    #     }
        
    #     peer_relationship = relationship_mapping.get(relationship_type.lower())
    #     logger.info(f"关系映射: {relationship_type} → {peer_relationship}")
        
    #     return peer_relationship
    
    def _process_relationship_information(self, input_text: str, response: str, 
                                        mentioned_users: List[str] = None):
        """
        处理对话中的关系信息
        """
        if not self.enable_relationship_inference:
            return
        
        # 从对话中推理新的关系
        if mentioned_users:
            for mentioned_user in mentioned_users:
                inferred_relation = self.relationship_manager.infer_relationship_from_conversation(
                    self.user_id, mentioned_user, input_text + response
                )
                
                if inferred_relation:
                    existing_relation = self.relationship_manager.get_relationship_between_users(
                        self.user_id, mentioned_user
                    )
                    
                    # 如果没有现有关系，或者推理的关系更强，则更新
                    if not existing_relation or existing_relation.get("confidence", 0) < 0.8:
                        self.relationship_manager.add_user_relationship(
                            self.user_id, mentioned_user, inferred_relation,
                            confidence=0.7, source="conversation"
                        )
    
# 向后兼容：为旧代码提供别名
AdvancedMemoryManager = MemoryManager
EnhancedAdvancedMemoryManager = MemoryManager
