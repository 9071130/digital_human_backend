"""
共享记忆向量数据库管理器（基于RAGVectorDatabase重构版本）
通过继承RAGVectorDatabase实现代码复用
"""

import os
import logging
from typing import List, Dict, Any
from datetime import datetime
from RAGVectorDatabase import RAGVectorDatabase

logger = logging.getLogger(__name__)

# 禁用httpx的HTTP请求日志
logging.getLogger("httpx").setLevel(logging.WARNING)

class SharedMemoryVectorDatabase(RAGVectorDatabase):
    """角色级别的共享记忆向量数据库管理器（继承RAG数据库）"""
    
    def __init__(self, character_name: str):
        """
        初始化共享记忆向量数据库管理器
        
        Args:
            character_name: 角色名称（如"朱元璋"）
        """
        self.character_name = character_name
        
        # 将中文字符名转换为安全的目录名（避免编码问题）
        import hashlib
        safe_name = hashlib.md5(character_name.encode('utf-8')).hexdigest()[:12]
        safe_character_dir = f"character_{safe_name}"  # 只使用英文和哈希，避免中文编码问题
        safe_user_id = f"shared_{safe_name}"  # 传给父类的安全user_id
        
        logger.info(f"共享记忆数据库初始化开始 - 角色: {character_name}, 安全用户ID: {safe_user_id}")
        
        # 调用父类初始化，传入安全的user_id（不含中文）
        super().__init__(user_id=safe_user_id, character_name=character_name)
        
        # 父类初始化后，立即覆盖为我们需要的共享记忆路径结构
        old_vector_path = self.vector_db_path
        old_faiss_file = self.faiss_index_file
        old_metadata_file = self.metadata_file
        
        self.vector_db_path = f"shared_memories/{safe_character_dir}/vector_database"
        os.makedirs(self.vector_db_path, exist_ok=True)
        
        self.faiss_index_file = f"{self.vector_db_path}/faiss_index.bin"
        self.metadata_file = f"{self.vector_db_path}/metadata.json"
        
        logger.info(f"路径重定向完成:")
        logger.info(f"   旧路径: {old_vector_path}")
        logger.info(f"   新路径: {self.vector_db_path}")
        logger.info(f"   新FAISS文件: {self.faiss_index_file}")
        logger.info(f"   新元数据文件: {self.metadata_file}")
        
        # 重新初始化FAISS索引和元数据（使用新路径）
        self.faiss_index = None
        self.metadata_list = []
        self._load_faiss_index()
        
        logger.info(f"共享记忆向量数据库已初始化 - 角色: {character_name}, 路径: {self.vector_db_path}")
    
    def add_shared_memory(self, content: str, source_user_id: str, involved_users: List[str],
                         memory_type: str = "conversation",
                         importance: float = 0.5, metadata: Dict = None) -> bool:
        """
        添加共享记忆到向量数据库
        
        Args:
            content: 记忆内容
            source_user_id: 记忆来源用户ID
            involved_users: 涉及的用户ID列表
            memory_type: 记忆类型 (conversation/event/promise等)
            importance: 重要性评分
            metadata: 额外的元数据
        
        Returns:
            bool: 是否成功添加
        """
        try:
            logger.info(f"开始添加共享记忆 - 来源用户: {source_user_id}, 涉及用户: {involved_users}")
            
            # 构建共享记忆专用的元数据
            shared_metadata = {
                "source_user_id": source_user_id,
                "involved_users": involved_users,
                "character_name": self.character_name,
                "tags": self._extract_shared_memory_tags(content),
                "content_length": len(content),
                **(metadata or {})
            }
            
            # 调用父类的添加方法
            logger.info(f"调用父类add_memory_to_vector_db - 内容长度: {len(content)}, 类型: {memory_type}")
            success = self.add_memory_to_vector_db(
                content=content,
                memory_type=memory_type,
                metadata=shared_metadata
            )
            logger.info(f"🔧 父类add_memory_to_vector_db返回结果: {success} (类型: {type(success)})")
            
            if success:
                logger.info(f"共享记忆添加成功 - 重要性: {importance}")
                return True
            else:
                logger.error(f"共享记忆添加失败 - add_memory_to_vector_db返回: {success}")
                # 获取当前数据库状态
                try:
                    stats = self.get_database_stats()
                    logger.error(f"当前数据库状态: {stats}")
                except Exception as stats_e:
                    logger.error(f"获取数据库状态失败: {stats_e}")
                return False
            
        except Exception as e:
            logger.error(f"添加共享记忆异常: {e}")
            import traceback
            logger.error(f"详细异常信息: {traceback.format_exc()}")
            return False
    
    def search_shared_memories(self, query: str, top_k: int = 5, 
                              user_id: str = None) -> List[Dict]:
        """
        搜索共享记忆
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            user_id: 查询用户ID（用于判断涉及的记忆）
        
        Returns:
            List[Dict]: 搜索结果列表
        """
        try:
            logger.info(f"开始搜索共享记忆 - 查询: {query[:50]}, 请求用户: {user_id}")
            
            # 调用父类的语义搜索方法
            # 使用合理的相似度阈值
            raw_results = self.search_similar_memories(query, top_k * 3, min_similarity=0.85)  # 获取更多结果用于过滤
            logger.info(f"父类搜索找到 {len(raw_results)} 条原始结果")
            
            # 重新格式化结果，添加共享记忆专用信息
            results = []
            for result in raw_results[:top_k]:  # 直接取前top_k个结果
                metadata = result.get('metadata', {})
                # 重新格式化结果，添加共享记忆专用信息
                shared_result = {
                    **result,
                    "source_user": metadata.get("source_user_id"),
                    "involved_users": metadata.get("involved_users", []),
                    "search_type": "semantic"
                }
                results.append(shared_result)
                
                # 记录搜索到的记忆
                content_preview = result['content'][:30] + "..." if len(result['content']) > 30 else result['content']
                logger.info(f"找到记忆: {content_preview}")
            
            logger.info(f"共享记忆语义搜索完成 - 返回 {len(results)} 条记忆")
            return results
            
        except Exception as e:
            logger.error(f"共享记忆搜索失败: {e}")
            return []
    
    def hybrid_search_shared_memories(self, query: str, top_k: int = 5,
                                    alpha: float = 0.7, user_id: str = None) -> List[Dict]:
        """
        混合搜索共享记忆（语义+关键词）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            alpha: 语义搜索权重（0-1），关键词权重为1-alpha
            user_id: 查询用户ID（用于判断涉及的记忆）
        
        Returns:
            List[Dict]: 混合搜索结果
        """
        try:
            logger.info(f"开始混合搜索共享记忆 - 查询: {query[:50]}, 请求用户: {user_id}")
            logger.info(f"搜索权重: 语义 {alpha:.1f}, 关键词 {1-alpha:.1f}")
            
            # 调用父类的混合搜索方法
            # min_similarity=0.85 是混合分数的合理阈值
            raw_results = self.hybrid_search(query, top_k * 3, alpha, min_similarity=0.85)  # 获取更多结果用于过滤
            logger.info(f"父类混合搜索找到 {len(raw_results)} 条原始结果")
            
            # 结果格式化
            results = []
            for result in raw_results[:top_k]:  # 直接取前top_k个结果
                metadata = result.get('metadata', {})
                # 重新格式化结果
                shared_result = {
                    **result,
                    "source_user": metadata.get("source_user_id"),
                    "involved_users": metadata.get("involved_users", []),
                    "search_type": "hybrid"
                }
                results.append(shared_result)
                
                # 记录搜索到的记忆
                content_preview = result['content'][:30] + "..." if len(result['content']) > 30 else result['content']
                hybrid_score = result.get('hybrid_score', 0)
                semantic_score = result.get('semantic_score', 0)  
                keyword_score = result.get('keyword_score', 0)
                logger.info(f"找到记忆 - 混合: {hybrid_score:.3f}(语义: {semantic_score:.3f}+关键词: {keyword_score:.3f}) - {content_preview}")
            
            logger.info(f"共享记忆混合搜索完成 - 返回 {len(results)} 条记忆")
            return results
            
        except Exception as e:
            logger.error(f"混合搜索失败: {e}")
            return []
    
    
    def _extract_shared_memory_tags(self, content: str) -> List[str]:
        """从共享记忆内容中提取标签"""
        tags = []
        tag_keywords = {
            "家庭": ["家", "家人", "父", "母", "子", "女", "兄", "弟", "姐", "妹", "皇后", "太子"],
            "朝政": ["朝政", "国事", "政务", "朝廷", "大臣", "奏章"],
            "军事": ["军事", "战争", "军队", "将军", "征战", "边防"],
            "情感": ["爱", "喜欢", "想念", "担心", "开心", "难过"],
            "健康": ["病", "医院", "健康", "身体"],
            "重要事件": ["生日", "纪念日", "节日", "大事"]
        }
        
        for tag, keywords in tag_keywords.items():
            if any(keyword in content for keyword in keywords):
                tags.append(tag)
        
        return tags
    
    def get_database_stats(self) -> Dict:
        """获取数据库统计信息"""
        try:
            # 调用父类的统计方法
            basic_stats = super().get_database_stats()
            
            # 添加共享记忆特有的统计
            type_stats = {}
            user_stats = {}
            
            for metadata in self.metadata_list:
                # 记忆类型统计
                mem_type = metadata.get("memory_type", "unknown")
                type_stats[mem_type] = type_stats.get(mem_type, 0) + 1
                
                # 用户参与统计
                involved_users = metadata.get("involved_users", [])
                for user in involved_users:
                    user_stats[user] = user_stats.get(user, 0) + 1
            
            # 合并统计信息
            shared_stats = {
                **basic_stats,
                "character_name": self.character_name,
                "type_distribution": type_stats,
                "user_participation": user_stats,
            }
            
            return shared_stats
            
        except Exception as e:
            logger.error(f"获取数据库统计失败: {e}")
            return {"error": str(e)}
