"""
全局关系图谱管理系统（Neo4j版本）
让数字生命理解用户间的关系网络
"""

import os
import json
from neo4j import GraphDatabase
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple, Any
from collections import defaultdict
import logging
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

logger = logging.getLogger(__name__)


class RelationshipGraphManager:
    """全局用户关系图谱管理器"""
    
    def __init__(self, character_name: str):
        self.character_name = character_name
        self.shared_memory_path = f"memory_storage/shared/{character_name}/shared_memories.json"
        
        # Neo4j连接配置
        self.neo4j_uri = os.getenv('NEO4J_URI', 'neo4j+s://22da8289.databases.neo4j.io')
        self.neo4j_username = os.getenv('NEO4J_USERNAME')
        self.neo4j_password = os.getenv('NEO4J_PASSWORD')
        self.neo4j_database = os.getenv('NEO4J_DATABASE', 'neo4j')
        
        # 创建Neo4j驱动连接
        if self.neo4j_username and self.neo4j_password:
            try:
                self.driver = GraphDatabase.driver(
                    self.neo4j_uri, 
                    auth=(self.neo4j_username, self.neo4j_password)
                )
                self.driver.verify_connectivity()
                self._initialize_database()
                logger.info(f"Neo4j连接成功")
            except Exception as e:
                logger.error(f"Neo4j连接失败: {e}")
                raise
        else:
            raise ValueError("请在.env文件中设置NEO4J_USERNAME和NEO4J_PASSWORD")
        
        # 关系类型权重（用于关系强度计算）
        self.relationship_weights = {
            # 血缘关系
            "parent": 1.0,      # 父母
            "child": 1.0,       # 子女 
            "sibling": 0.9,     # 兄弟姐妹
            "grandparent": 0.8, # 祖父母
            "grandchild": 0.8,  # 孙子女
            "uncle_aunt": 0.6,  # 叔伯姑姨
            "nephew_niece": 0.6, # 侄子外甥
            "cousin": 0.5,      # 堂表兄弟
            
            # 姻亲关系
            "spouse": 1.0,      # 配偶
            "parent_in_law": 0.8, # 岳父母/公婆
            "child_in_law": 0.8,  # 女婿/儿媳
            "sibling_in_law": 0.6, # 姻亲兄弟姐妹
            
            # 社会关系
            "close_friend": 0.7,
            "friend": 0.5,
            "colleague": 0.3,
            "acquaintance": 0.2
        }
        
        # 确保目录存在
        os.makedirs(os.path.dirname(self.shared_memory_path), exist_ok=True)
        
        # 共享记忆存储
        self.shared_memories = self._load_shared_memories()
    
    def _initialize_database(self):
        """初始化Neo4j数据库结构"""
        with self.driver.session(database=self.neo4j_database) as session:
            # 创建约束和索引
            try:
                session.run("CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE")
                session.run("CREATE INDEX relationship_type_index IF NOT EXISTS FOR ()-[r:RELATED_TO]-() ON (r.relationship_type)")
            except Exception as e:
                logger.warning(f"创建约束失败（可能已存在）: {e}")
    
    def add_user_relationship(self, user_id_1: str, user_id_2: str, 
                            relationship_type: str, confidence: float = 1.0,
                            source: str = "explicit"):
        """
        添加用户间关系到Neo4j
        
        Args:
            user_id_1: 用户1 ID
            user_id_2: 用户2 ID  
            relationship_type: 关系类型
            confidence: 关系置信度 (0-1)
            source: 关系来源 (explicit/inferred/conversation)
        """
        with self.driver.session(database=self.neo4j_database) as session:
            # 创建用户节点和关系
            query = """
            MERGE (u1:User {user_id: $user_id_1})
            MERGE (u2:User {user_id: $user_id_2})
            MERGE (u1)-[r:RELATED_TO {relationship_type: $relationship_type}]->(u2)
            SET r.confidence = $confidence,
                r.source = $source,
                r.created_at = datetime(),
                r.weight = $weight
            """
            
            weight = self.relationship_weights.get(relationship_type, 0.5)
            session.run(query, 
                       user_id_1=user_id_1, 
                       user_id_2=user_id_2,
                       relationship_type=relationship_type,
                       confidence=confidence, 
                       source=source,
                       weight=weight)
            
            # 添加反向关系
            reverse_relation = self._get_reverse_relationship(relationship_type)
            if reverse_relation:
                reverse_query = """
                MERGE (u1:User {user_id: $user_id_1})
                MERGE (u2:User {user_id: $user_id_2})
                MERGE (u2)-[r:RELATED_TO {relationship_type: $reverse_relationship}]->(u1)
                SET r.confidence = $confidence,
                    r.source = $source,
                    r.created_at = datetime(),
                    r.weight = $weight
                """
                reverse_weight = self.relationship_weights.get(reverse_relation, 0.5)
                session.run(reverse_query,
                           user_id_1=user_id_1,
                           user_id_2=user_id_2,
                           reverse_relationship=reverse_relation,
                           confidence=confidence,
                           source=source,
                           weight=reverse_weight)
        
        logger.info(f"✅ Neo4j关系添加完成: {user_id_1} -> {user_id_2} ({relationship_type}), 置信度: {confidence}")
    
    def get_user_relationships(self, user_id: str) -> Dict[str, List[Dict]]:
        """获取用户的所有关系"""
        logger.info(f"🔍 开始查询用户关系 - 用户: {user_id}")
        
        relationships = {
            "direct": [],      # 直接关系
            "family": [],      # 家族关系
            "social": [],      # 社交关系
            "inferred": []     # 推理关系
        }
        
        with self.driver.session(database=self.neo4j_database) as session:
            query = """
            MATCH (u:User {user_id: $user_id})-[r:RELATED_TO]->(target)
            RETURN target.user_id as target_user, 
                   r.relationship_type as relationship,
                   r.confidence as confidence,
                   r.source as source
            ORDER BY r.weight DESC, r.confidence DESC
            """
            
            result = session.run(query, user_id=user_id)
            
            for record in result:
                rel_info = {
                    "target_user": record["target_user"],
                    "relationship": record["relationship"],
                    "confidence": record["confidence"],
                    "source": record["source"]
                }
                
                # 分类关系
                rel_type = record["relationship"]
                if record["source"] == "inferred":
                    relationships["inferred"].append(rel_info)
                elif rel_type in ["parent", "child", "sibling", "spouse", "grandparent", "grandchild"]:
                    relationships["family"].append(rel_info)
                else:
                    relationships["social"].append(rel_info)
                    
                relationships["direct"].append(rel_info)
        
        total_relations = len(relationships["direct"])
        family_count = len(relationships["family"])
        social_count = len(relationships["social"])
        inferred_count = len(relationships["inferred"])
        
        logger.info(f"✅ 用户关系查询完成 - 用户: {user_id}, 总关系: {total_relations} (家族: {family_count}, 社交: {social_count}, 推理: {inferred_count})")
        
        return relationships
    
    def get_relationship_between_users(self, user_id_1: str, user_id_2: str) -> Optional[Dict]:
        """获取两个用户间的关系"""
        logger.info(f"🔍 查询用户间关系 - {user_id_1} 与 {user_id_2}")
        
        with self.driver.session(database=self.neo4j_database) as session:
            # 查找直接关系
            direct_query = """
            MATCH (u1:User {user_id: $user_id_1})-[r:RELATED_TO]->(u2:User {user_id: $user_id_2})
            RETURN r.relationship_type as relationship, 
                   r.confidence as confidence,
                   r.source as source
            LIMIT 1
            """
            
            result = session.run(direct_query, user_id_1=user_id_1, user_id_2=user_id_2)
            record = result.single()
            
            if record:
                relation_result = {
                    "type": "direct",
                    "relationship": record["relationship"],
                    "confidence": record["confidence"],
                    "source": record["source"]
                }
                logger.info(f"✅ 找到直接关系: {user_id_1} -> {user_id_2} ({record['relationship']}, 置信度: {record['confidence']})")
                return relation_result
            
            # 如果没有直接关系，查找最短路径
            path_query = """
            MATCH path = shortestPath((u1:User {user_id: $user_id_1})-[*1..4]-(u2:User {user_id: $user_id_2}))
            WHERE u1 <> u2
            RETURN length(path) as path_length
            LIMIT 1
            """
            
            path_result = session.run(path_query, user_id_1=user_id_1, user_id_2=user_id_2)
            path_record = path_result.single()
            
            if path_record:
                relation_result = {
                    "type": "indirect",
                    "path_length": path_record["path_length"],
                    "relationship": self._describe_path_relationship(path_record["path_length"])
                }
                logger.info(f"✅ 找到间接关系: {user_id_1} -> {user_id_2} (路径长度: {path_record['path_length']})")
                return relation_result
        
        logger.info(f"⚠️  未找到关系: {user_id_1} 与 {user_id_2} 之间无关系")
        return None
    
    def add_shared_memory(self, involved_users: List[str], memory_content: str, 
                         memory_type: str = "event", importance: float = 0.8):
        """
        添加共享记忆（涉及多个用户的事件或信息）
        
        Args:
            involved_users: 涉及的用户ID列表
            memory_content: 记忆内容
            memory_type: 记忆类型 (event/conversation/information)
            importance: 重要性评分
        """
        memory_id = f"shared_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.shared_memories)}"
        
        shared_memory = {
            "memory_id": memory_id,
            "involved_users": involved_users,
            "content": memory_content,
            "type": memory_type,
            "importance": importance,
            "created_at": datetime.now().isoformat(),
            "tags": self._extract_memory_tags(memory_content)
        }
        
        self.shared_memories.append(shared_memory)
        self._save_shared_memories()
        
        logger.info(f"✅ 共享记忆添加完成: {memory_id} - 涉及用户: {involved_users}, 重要性: {importance}, 类型: {memory_type}")
    
    def get_relevant_shared_memories(self, user_id: str, query: str = None, 
                                   limit: int = 5) -> List[Dict]:
        """获取与用户相关的共享记忆"""
        logger.info(f"🔍 查询共享记忆 - 用户: {user_id}, 查询: {query}, 限制: {limit}")
        
        relevant_memories = []
        
        for memory in self.shared_memories:
            if user_id in memory["involved_users"]:
                # 如果有查询条件，检查相关性
                if query:
                    if any(word in memory["content"].lower() for word in query.lower().split()):
                        relevant_memories.append(memory)
                else:
                    relevant_memories.append(memory)
        
        # 按重要性和时间排序
        relevant_memories.sort(
            key=lambda x: (x["importance"], x["created_at"]), 
            reverse=True
        )
        
        result_memories = relevant_memories[:limit]
        logger.info(f"✅ 共享记忆查询完成 - 找到 {len(result_memories)} 条相关记忆")
        
        return result_memories
    
    def get_family_context(self, user_id: str) -> str:
        """生成家族关系上下文，供AI使用"""
        relationships = self.get_user_relationships(user_id)
        context_parts = []
        
        # 添加家族关系信息
        if relationships["family"]:
            context_parts.append("【家族关系】：")
            for rel in relationships["family"]:
                target_id = rel["target_user"]
                rel_type = rel["relationship"]
                
                # 根据关系类型生成描述
                if rel_type == "child":
                    context_parts.append(f"- 您的{self._relationship_to_chinese(rel_type)}")
                elif rel_type == "spouse":
                    context_parts.append(f"- 您的{self._relationship_to_chinese(rel_type)}")
                elif rel_type == "parent":
                    context_parts.append(f"- 您的{self._relationship_to_chinese(rel_type)}")
                elif rel_type == "sibling":
                    context_parts.append(f"- 您的{self._relationship_to_chinese(rel_type)}")
        
        # 添加相关的共享记忆
        shared_memories = self.get_relevant_shared_memories(user_id, limit=3)
        if shared_memories:
            context_parts.append("\n【相关家族记忆】：")
            for memory in shared_memories:
                other_users = [uid for uid in memory["involved_users"] if uid != user_id]
                if other_users:
                    context_parts.append(f"- {memory['content']} (涉及: {', '.join(other_users)})")
        
        return "\n".join(context_parts)
    
    def infer_relationship_from_conversation(self, user_id_1: str, user_id_2: str, 
                                           conversation_content: str) -> Optional[str]:
        """
        从对话内容推理用户间关系
        """
        content_lower = conversation_content.lower()
        
        # 家族关系推理规则
        family_patterns = {
            "sibling": ["我弟弟", "我哥哥", "我姐姐", "我妹妹", "兄弟", "姐妹"],
            "child": ["我儿子", "我女儿", "我孩子"],
            "parent": ["我爸爸", "我妈妈", "我父亲", "我母亲"],
            "spouse": ["我老公", "我老婆", "我丈夫", "我妻子"],
            "friend": ["我朋友", "好朋友", "老朋友"]
        }
        
        for relationship, patterns in family_patterns.items():
            if any(pattern in conversation_content for pattern in patterns):
                return relationship
        
        return None
    
    def _get_reverse_relationship(self, relationship: str) -> Optional[str]:
        """获取关系的反向关系"""
        reverse_map = {
            "parent": "child",
            "child": "parent", 
            "sibling": "sibling",
            "spouse": "spouse",
            "grandparent": "grandchild",
            "grandchild": "grandparent",
            "uncle_aunt": "nephew_niece",
            "nephew_niece": "uncle_aunt",
            "cousin": "cousin",
            "friend": "friend",
            "colleague": "colleague"
        }
        return reverse_map.get(relationship)
    
    def _infer_indirect_relationships(self, user_id_1: str, user_id_2: str, 
                                    relationship_type: str):
        """推理间接关系（简化版本）"""
        # 暂时跳过推理功能，保持简单
        pass
    
    def _describe_path_relationship(self, path_length: int) -> str:
        """描述关系路径"""
        if path_length == 1:
            return "直接关系"
        elif path_length == 2:
            return "二度关系" 
        elif path_length == 3:
            return "三度关系"
        else:
            return "远程关系"
    
    def _relationship_to_chinese(self, relationship: str) -> str:
        """关系类型转中文"""
        mapping = {
            "parent": "父母",
            "child": "子女",
            "sibling": "兄弟姐妹", 
            "spouse": "配偶",
            "grandparent": "祖父母",
            "grandchild": "孙子女",
            "uncle_aunt": "叔伯姑姨",
            "nephew_niece": "侄子外甥",
            "cousin": "堂表兄弟",
            "friend": "朋友",
            "colleague": "同事"
        }
        return mapping.get(relationship, relationship)
    
    def _extract_memory_tags(self, content: str) -> List[str]:
        """从记忆内容中提取标签"""
        tags = []
        tag_keywords = {
            "家庭": ["家", "家人", "父", "母", "子", "女", "兄", "弟", "姐", "妹"],
            "工作": ["工作", "公司", "同事", "老板", "项目"],
            "健康": ["病", "医院", "健康", "身体"],
            "情感": ["爱", "喜欢", "想念", "担心", "开心", "难过"],
            "重要日期": ["生日", "纪念日", "节日", "周年"]
        }
        
        for tag, keywords in tag_keywords.items():
            if any(keyword in content for keyword in keywords):
                tags.append(tag)
        
        return tags
    
    def close(self):
        """关闭Neo4j连接"""
        if hasattr(self, 'driver') and self.driver:
            self.driver.close()
            logger.info("✅ Neo4j连接已关闭")
    
    def _load_shared_memories(self) -> List[Dict]:
        """加载共享记忆"""
        try:
            if os.path.exists(self.shared_memory_path):
                with open(self.shared_memory_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"加载共享记忆失败: {e}")
        return []
    
    def _save_shared_memories(self):
        """保存共享记忆"""
        try:
            os.makedirs(os.path.dirname(self.shared_memory_path), exist_ok=True)
            with open(self.shared_memory_path, 'w', encoding='utf-8') as f:
                json.dump(self.shared_memories, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存共享记忆失败: {e}")
    
    def get_relationship_stats(self) -> Dict:
        """获取关系图谱统计信息"""
        with self.driver.session(database=self.neo4j_database) as session:
            # 基础统计
            stats_query = """
            MATCH (u:User)
            OPTIONAL MATCH (u)-[r:RELATED_TO]-()
            RETURN count(DISTINCT u) as total_users,
                   count(r) as total_relationships
            """
            
            basic_stats = session.run(stats_query).single()
            
            # 关系类型统计
            types_query = """
            MATCH ()-[r:RELATED_TO]->()
            RETURN r.relationship_type as type, count(*) as count
            ORDER BY count DESC
            """
            
            types_result = session.run(types_query)
            relationship_types = {record["type"]: record["count"] for record in types_result}
            
            return {
                "total_users": basic_stats["total_users"] or 0,
                "total_relationships": basic_stats["total_relationships"] or 0,
                "shared_memories": len(self.shared_memories),
                "relationship_types": relationship_types,
                "connected_components": 1  # 简化处理
            }
    
    def __del__(self):
        """析构函数：确保连接关闭"""
        self.close()
