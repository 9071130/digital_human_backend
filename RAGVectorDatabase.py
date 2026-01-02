"""
RAG向量数据库管理器
使用豆包在线embedding模型实现向量存储和检索功能
"""

import os
import json
import numpy as np
import logging
import faiss
from typing import List, Dict, Any, Tuple
from datetime import datetime
# from volcenginesdkarkruntime import Ark
from openai import OpenAI
from dotenv import load_dotenv

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 禁用httpx的HTTP请求日志
logging.getLogger("httpx").setLevel(logging.WARNING)

class RAGVectorDatabase:
    """RAG向量数据库管理器"""
    
    def __init__(self, user_id: str, character_name: str):
        """
        初始化向量数据库管理器
        
        Args:
            user_id: 用户ID
            character_name: 角色名称
        """
        self.user_id = user_id
        self.character_name = character_name
        
        # 加载环境变量
        load_dotenv()
        
        # 初始化豆包客户端
        self.client = OpenAI(
            api_key=os.environ.get("DOUBAO_API_KEY"),
            base_url="https://ark.cn-beijing.volces.com/api/v3"
        )
        
        # 创建用户向量数据存储目录
        self.vector_db_path = f"user_memories/{user_id}/vector_database"
        os.makedirs(self.vector_db_path, exist_ok=True)
        
        # FAISS索引和元数据文件路径
        self.faiss_index_file = f"{self.vector_db_path}/faiss_index.bin"
        self.metadata_file = f"{self.vector_db_path}/metadata.json"
        
        # 初始化FAISS索引和元数据
        self.dimension = 2560  # 豆包embedding向量维度 (更新到正确的维度)
        self.faiss_index = None
        self.metadata_list = []  # 存储每个向量对应的元数据
        
        # 加载现有的向量数据和FAISS索引
        self._load_faiss_index()
        
        # 检查是否需要从旧格式迁移数据
        self._migrate_from_old_format()
        
        # 检查和修复数据一致性
        self._check_and_fix_consistency()
        
        logger.info(f"RAG向量数据库已初始化 - 用户: {user_id}, 角色: {character_name}")
    
    def _load_faiss_index(self):
        """加载FAISS索引和元数据"""
        try:
            # 加载FAISS索引
            if os.path.exists(self.faiss_index_file):
                self.faiss_index = faiss.read_index(self.faiss_index_file)
                logger.info(f"已加载FAISS索引，包含 {self.faiss_index.ntotal} 条向量")
            else:
                # 创建新的FAISS索引 (使用内积的平坦索引，配合归一化向量实现余弦相似度)
                self.faiss_index = faiss.IndexFlatIP(self.dimension)
                logger.info("创建新的FAISS索引（内积索引）")
            
            # 加载元数据
            if os.path.exists(self.metadata_file):
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    self.metadata_list = json.load(f)
                    logger.info(f"已加载 {len(self.metadata_list)} 条元数据")
            else:
                self.metadata_list = []
                logger.info("创建新的元数据列表")
                
        except Exception as e:
            logger.error(f"加载FAISS索引失败: {e}")
            # 创建新的索引作为备用
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
            self.metadata_list = []
    
    def _save_faiss_index(self):
        """保存FAISS索引和元数据"""
        try:
            # 保存FAISS索引
            if self.faiss_index is not None:
                faiss.write_index(self.faiss_index, self.faiss_index_file)
                
            # 保存元数据
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata_list, f, ensure_ascii=False, indent=2)
                
            logger.info(f"已保存FAISS索引 ({self.faiss_index.ntotal} 条向量) 和元数据")
            
        except Exception as e:
            logger.error(f"保存FAISS索引失败: {e}")
    
    def _check_and_fix_consistency(self):
        """检查和修复FAISS索引与元数据的一致性"""
        try:
            if self.faiss_index is None:
                return
                
            faiss_count = self.faiss_index.ntotal
            metadata_count = len(self.metadata_list)
            
            if faiss_count == metadata_count:
                logger.info(f"数据一致性检查通过: {faiss_count} 条记录")
                return
            
            logger.warning(f"数据不一致: FAISS索引={faiss_count}, 元数据={metadata_count}")
            
            # 如果元数据比向量多，截断元数据
            if metadata_count > faiss_count:
                logger.info(f"截断元数据: {metadata_count} -> {faiss_count}")
                self.metadata_list = self.metadata_list[:faiss_count]
                self._save_faiss_index()
                
            # 如果向量比元数据多，重建索引（保留有元数据的向量）
            elif faiss_count > metadata_count:
                logger.info(f"重建FAISS索引: {faiss_count} -> {metadata_count}")
                if metadata_count > 0:
                    # 提取前metadata_count个向量
                    vectors_to_keep = []
                    for i in range(metadata_count):
                        try:
                            vector = self.faiss_index.reconstruct(i)
                            vectors_to_keep.append(vector)
                        except Exception as e:
                            logger.error(f"提取向量 {i} 失败: {e}")
                            break
                    
                    if vectors_to_keep:
                        # 重建索引
                        new_index = faiss.IndexFlatIP(self.dimension)
                        vectors_array = np.array(vectors_to_keep, dtype=np.float32)
                        # 归一化向量
                        norms = np.linalg.norm(vectors_array, axis=1, keepdims=True)
                        vectors_array = vectors_array / (norms + 1e-10)  # 避免除零
                        new_index.add(vectors_array)
                        self.faiss_index = new_index
                        self._save_faiss_index()
                        logger.info(f"FAISS索引重建完成: {len(vectors_to_keep)} 条记录")
                else:
                    # 如果没有元数据，清空索引
                    self.faiss_index = faiss.IndexFlatIP(self.dimension)
                    self._save_faiss_index()
                    logger.info("清空FAISS索引")
                    
        except Exception as e:
            logger.error(f"数据一致性检查失败: {e}")
            # 如果检查失败，创建空索引
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
            self.metadata_list = []
    
    def _migrate_from_old_format(self):
        """从旧的JSON格式迁移到FAISS格式"""
        try:
            # 检查是否存在旧的embeddings.json文件
            old_embeddings_file = f"{self.vector_db_path}/embeddings.json"
            
            if not os.path.exists(old_embeddings_file):
                return  # 没有旧文件，无需迁移
            
            # 如果已经有FAISS数据，跳过迁移
            if self.faiss_index.ntotal > 0:
                logger.info("FAISS索引已存在，跳过旧数据迁移")
                return
                
            logger.info("发现旧格式数据，开始迁移到FAISS格式...")
            
            # 加载旧数据
            with open(old_embeddings_file, 'r', encoding='utf-8') as f:
                old_data = json.load(f)
            
            if not old_data:
                logger.info("旧数据为空，跳过迁移")
                return
            
            # 提取向量和元数据
            vectors = []
            metadata_items = []
            
            for item in old_data:
                if 'embedding' in item and 'content' in item:
                    vectors.append(item['embedding'])
                    
                    # 构建新格式的元数据
                    metadata_item = {
                        "content": item['content'],
                        "memory_type": item.get('memory_type', 'unknown'),
                        "timestamp": item.get('timestamp', datetime.now().isoformat()),
                        "metadata": item.get('metadata', {})
                    }
                    metadata_items.append(metadata_item)
            
            if vectors:
                # 转换向量格式
                vectors_array = np.array(vectors, dtype=np.float32)
                
                # 检查并更新维度
                actual_dimension = vectors_array.shape[1]
                if actual_dimension != self.dimension:
                    logger.info(f"更新向量维度: {self.dimension} -> {actual_dimension}")
                    self.dimension = actual_dimension
                    self.faiss_index = faiss.IndexFlatIP(self.dimension)
                
                # 归一化向量
                norms = np.linalg.norm(vectors_array, axis=1, keepdims=True)
                vectors_array = vectors_array / (norms + 1e-10)  # 避免除零
                
                # 添加向量到FAISS索引
                self.faiss_index.add(vectors_array)
                self.metadata_list = metadata_items
                
                # 保存新格式数据
                self._save_faiss_index()
                
                # 备份旧文件
                backup_file = f"{old_embeddings_file}.backup"
                os.rename(old_embeddings_file, backup_file)
                
                logger.info(f"成功迁移 {len(vectors)} 条记录到FAISS格式，旧文件已备份为 {backup_file}")
            else:
                logger.warning("旧数据中没有找到有效的向量数据")
                
        except Exception as e:
            logger.error(f"数据迁移失败: {e}")
            # 迁移失败时不影响正常运行
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        使用豆包模型生成文本向量
        
        Args:
            text: 输入文本
            
        Returns:
            向量列表
        """
        try:
            response = self.client.embeddings.create(
                model="doubao-embedding-text-240715",
                input=[text],
                encoding_format="float"
            )
            embedding = response.data[0].embedding

            return embedding
            
        except Exception as e:
            logger.error(f"生成向量失败: {e}")
            return []
    
    def cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """计算余弦相似度"""
        try:
            a = np.array(a)
            b = np.array(b)
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        except Exception as e:
            logger.error(f"计算余弦相似度失败: {e}")
            return 0.0
    
    def add_memory_to_vector_db(self, content: str, memory_type: str, metadata: Dict = None):
        """
        将记忆内容添加到向量数据库
        
        Args:
            content: 记忆内容文本
            memory_type: 记忆类型 (conversation, event, promise等)
            metadata: 附加元数据
        """
        try:
            # 生成向量
            embedding = self._generate_embedding(content)
            if not embedding:
                logger.error("生成向量失败，跳过添加")
                return False
            
            # 转换为numpy数组并确保维度正确
            embedding_array = np.array(embedding, dtype=np.float32).reshape(1, -1)
            
            # 对向量进行L2归一化（使向量模长为1，这样内积就等于余弦相似度）
            embedding_norm = np.linalg.norm(embedding_array)
            if embedding_norm > 0:
                embedding_array = embedding_array / embedding_norm
            else:
                logger.warning("向量的模为0，跳过归一化")
            
            # 检查维度是否匹配
            if embedding_array.shape[1] != self.dimension:
                logger.warning(f"向量维度不匹配: 期望 {self.dimension}, 实际 {embedding_array.shape[1]}")
                self.dimension = embedding_array.shape[1]
                # 重新创建索引
                old_vectors = []
                if self.faiss_index.ntotal > 0:
                    old_vectors = self.faiss_index.reconstruct_n(0, self.faiss_index.ntotal)
                self.faiss_index = faiss.IndexFlatIP(self.dimension)  # 使用内积索引
                if len(old_vectors) > 0:
                    self.faiss_index.add(old_vectors)
            
            # 添加向量到FAISS索引
            self.faiss_index.add(embedding_array)
            
            # 构建元数据项
            metadata_item = {
                "content": content,
                "memory_type": memory_type,
                "timestamp": datetime.now().isoformat(),
                "metadata": metadata or {}
            }
            
            # 添加元数据
            self.metadata_list.append(metadata_item)
            
            # 保存到文件
            self._save_faiss_index()
            
            logger.info(f"已添加记忆到FAISS向量数据库 - 类型: {memory_type}, 内容长度: {len(content)}")
            return True
            
        except Exception as e:
            logger.error(f"添加记忆到向量数据库失败: {e}")
            return False
    
    def search_similar_memories(self, query: str, top_k: int = 3, min_similarity: float = 0.85) -> List[Dict]:
        """
        搜索相似的记忆
        
        Args:
            query: 查询文本
            top_k: 返回前K个结果
            min_similarity: 最小相似度阈值
            
        Returns:
            相似记忆列表
        """
        try:
            if self.faiss_index is None or self.faiss_index.ntotal == 0:
                logger.info("FAISS向量数据库为空，无法搜索")
                return []
            
            # 生成查询向量
            query_embedding = self._generate_embedding(query)
            if not query_embedding:
                logger.error("生成查询向量失败")
                return []
            
            # 转换为numpy数组
            query_vector = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
            
            # 对查询向量进行L2归一化
            query_norm = np.linalg.norm(query_vector)
            if query_norm > 0:
                query_vector = query_vector / query_norm
            else:
                logger.warning("查询向量的模为0，跳过归一化")
            
            logger.info(f"开始FAISS向量搜索 - 查询: '{query[:50]}...', 数据库大小: {self.faiss_index.ntotal}")
            
            # 使用FAISS搜索最相似的向量
            # 搜索更多结果以便后续过滤
            search_k = min(top_k * 3, self.faiss_index.ntotal)
            scores, indices = self.faiss_index.search(query_vector, search_k)
            
            # 对于归一化向量的内积索引，scores就是余弦相似度
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx == -1:  # FAISS返回-1表示无效索引
                    continue
                    
                # 检查索引是否有效
                if idx >= len(self.metadata_list) or idx >= self.faiss_index.ntotal:
                    logger.warning(f"索引超出范围: idx={idx}, metadata_len={len(self.metadata_list)}, faiss_total={self.faiss_index.ntotal}")
                    continue
                
                try:
                    metadata_item = self.metadata_list[idx]
                    content_preview = metadata_item["content"][:50]
                    
                    # 对于归一化向量的内积索引，score直接就是余弦相似度，无需重新计算
                    similarity = float(score)
                    
                    # 调试日志：显示具体的相似度计算结果
                    logger.debug(f"向量相似度 - 查询: '{query[:30]}...', 内容: '{content_preview}...', 相似度: {similarity:.4f}")
                    
                    # 如果相似度异常高（>0.95），记录警告，可能是模型问题
                    if similarity > 0.95:
                        logger.warning(f"⚠️  异常高相似度 - 查询: '{query}', 内容: '{content_preview}', 相似度: {similarity:.4f}")
                    
                    # 对于短查询（<10个字符），提高相似度要求
                    effective_min_similarity = min_similarity
                    if len(query) < 10:
                        effective_min_similarity = max(min_similarity, 0.8)
                        logger.debug(f"短查询调整阈值: {min_similarity} -> {effective_min_similarity}")
                    
                    if similarity >= effective_min_similarity:
                        results.append({
                            "content": metadata_item["content"],
                            "memory_type": metadata_item["memory_type"],
                            "timestamp": metadata_item["timestamp"],
                            "metadata": metadata_item.get("metadata", {}),
                            "similarity": similarity
                        })
                        
                except Exception as e:
                    logger.error(f"处理索引 {idx} 时出错: {e}")
                    continue
            
            # 按相似度排序
            results.sort(key=lambda x: x["similarity"], reverse=True)
            
            # 返回前K个结果
            final_results = results[:top_k]
            
            logger.info(f"FAISS搜索完成 - 找到 {len(results)} 条相关记忆，返回前 {len(final_results)} 条")
            for i, result in enumerate(final_results, 1):
                logger.info(f"  {i}. 相似度: {result['similarity']:.4f}, 类型: {result['memory_type']}, 内容: {result['content'][:50]}...")
            
            return final_results
            
        except Exception as e:
            logger.error(f"搜索相似记忆失败: {e}")
            return []
    
    def hybrid_search(self, query: str, top_k: int = 3, alpha: float = 0.7, min_similarity: float = 0.85) -> List[Dict]:
        """
        混合搜索：结合向量语义搜索和关键词搜索
        
        Args:
            query: 查询文本
            top_k: 返回前K个结果
            alpha: 语义搜索权重(0-1)，1-alpha为关键词搜索权重
            min_similarity: 最小相似度阈值（默认0.85，确保返回高质量结果）
            
        Returns:
            混合搜索结果列表
        """
        try:
            if self.faiss_index is None or self.faiss_index.ntotal == 0:
                logger.info("FAISS向量数据库为空，无法进行混合搜索")
                return []
            
            logger.info(f"开始混合搜索 - 查询: '{query[:50]}...', 语义权重: {alpha}")
            
            # 1. 获取语义搜索结果（提高初始阈值，过滤掉明显不相关的内容）
            semantic_results = self.search_similar_memories(query, top_k * 10, min_similarity=0.8)
            
            # 2. 为每个语义搜索结果计算关键词分数
            hybrid_results = []
            for semantic_result in semantic_results:
                content = semantic_result['content']
                semantic_score = semantic_result['similarity']
                
                # 计算这个内容的关键词分数
                keyword_score = self._calculate_single_keyword_score(query, content)
                
                # 调试日志
                if keyword_score > 0:
                    logger.info(f"关键词匹配成功 - 查询: '{query}', 内容: '{content[:30]}...', 分数: {keyword_score:.4f}")
                
                # 计算混合分数
                hybrid_score = alpha * semantic_score + (1 - alpha) * keyword_score
                
                # 只有分数足够高的才加入结果
                if hybrid_score >= min_similarity:
                    result_item = semantic_result.copy()
                    result_item.update({
                        "hybrid_score": hybrid_score,
                        "semantic_score": semantic_score,
                        "keyword_score": keyword_score,
                        "search_type": "hybrid"
                    })
                    hybrid_results.append(result_item)
            
            # 3. 检查是否有遗漏的高关键词匹配（语义分数可能很低但关键词匹配很高）
            keyword_only_results = self._keyword_search_in_metadata(query, top_k * 3)
            for kw_result in keyword_only_results:
                # 检查是否已经在结果中
                kw_content = kw_result['content']
                already_included = any(result['content'] == kw_content for result in hybrid_results)
                
                if not already_included and kw_result['keyword_score'] > 0.5:  # 高关键词匹配
                    # 为这个结果计算语义分数（从FAISS搜索中获取）
                    semantic_score = self._get_semantic_score_for_content(query, kw_content)
                    hybrid_score = alpha * semantic_score + (1 - alpha) * kw_result['keyword_score']
                    
                    if hybrid_score >= min_similarity:
                        result_item = {
                            "content": kw_result['content'],
                            "memory_type": kw_result['memory_type'],
                            "timestamp": kw_result['timestamp'],
                            "metadata": kw_result['metadata'],
                            "hybrid_score": hybrid_score,
                            "semantic_score": semantic_score,
                            "keyword_score": kw_result['keyword_score'],
                            "search_type": "hybrid",
                            "similarity": semantic_score
                        }
                        hybrid_results.append(result_item)
            
            # 5. 按混合分数排序
            hybrid_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
            final_results = hybrid_results[:top_k]
            
            logger.info(f"混合搜索完成 - 找到 {len(hybrid_results)} 条相关记忆，返回前 {len(final_results)} 条")
            for i, result in enumerate(final_results, 1):
                logger.info(f"  {i}. 混合分数: {result['hybrid_score']:.4f} "
                          f"(语义: {result['semantic_score']:.4f}, 关键词: {result['keyword_score']:.4f}) "
                          f"类型: {result['memory_type']}, 内容: {result['content'][:50]}...")
            
            return final_results
            
        except Exception as e:
            logger.error(f"混合搜索失败: {e}")
            return []
    
    def _keyword_search_in_metadata(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        在元数据中进行关键词搜索
        
        Args:
            query: 查询文本
            top_k: 返回前K个结果
            
        Returns:
            关键词搜索结果列表
        """
        try:
            query_lower = query.lower().strip()
            if not query_lower:
                return []
            
            query_words = set(query_lower.split())
            results = []
            
            for i, metadata in enumerate(self.metadata_list):
                content = metadata['content'].lower()
                content_words = set(content.split())
                
                # 1. 精确匹配（最高优先级）
                exact_match_score = 0.0
                if query_lower in content:
                    exact_match_score = 1.0
                
                # 2. 词汇重叠度计算
                overlap = len(query_words & content_words)
                overlap_score = overlap / len(query_words) if query_words else 0.0
                
                # 3. 部分匹配加分
                partial_match_score = 0.0
                for word in query_words:
                    if any(word in content_word for content_word in content_words):
                        partial_match_score += 0.1
                
                # 4. 综合关键词分数
                keyword_score = max(exact_match_score, overlap_score + partial_match_score)
                
                # 调试日志
                if overlap_score > 0 or partial_match_score > 0:
                    logger.info(f"关键词匹配 - 内容: {content[:30]}..., 重叠分数: {overlap_score:.3f}, 部分匹配: {partial_match_score:.3f}, 综合分数: {keyword_score:.3f}")
                
                # 5. 只保留有意义的匹配
                if keyword_score > 0.1:  # 降低阈值，提高召回率
                    results.append({
                        'index': i,
                        'content': metadata['content'],
                        'memory_type': metadata['memory_type'],
                        'timestamp': metadata['timestamp'],
                        'metadata': metadata.get('metadata', {}),
                        'keyword_score': min(keyword_score, 1.0),  # 限制最大值为1.0
                        'exact_match': exact_match_score > 0,
                        'overlap_ratio': overlap_score
                    })
            
            # 按关键词分数排序
            results.sort(key=lambda x: (x['exact_match'], x['keyword_score']), reverse=True)
            
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"关键词搜索失败: {e}")
            return []
    
    def _calculate_single_keyword_score(self, query: str, content: str) -> float:
        """
        为单个内容计算关键词匹配分数
        针对中文文本优化的关键词匹配算法
        
        Args:
            query: 查询文本
            content: 内容文本
            
        Returns:
            关键词匹配分数 (0-1)
        """
        try:
            query_lower = query.lower().strip()
            content_lower = content.lower()
            
            if not query_lower:
                return 0.0
            
            # 1. 精确匹配
            if query_lower in content_lower:
                print(f"[DEBUG] 精确匹配成功: '{query_lower}' in '{content_lower[:30]}...'")
                return 1.0
            
            # 2. 通用中文分词 - 使用滑动窗口提取n-gram
            def extract_chinese_ngrams(text):
                import re
                # 移除标点符号和特殊符号，保留中文、数字和字母
                text = re.sub(r'[（）()""''「」『』【】〖〗《》〈〉，。！？；：、\s]', '', text)
                
                if not text:
                    return set()
                
                ngrams = set()
                
                # 提取1-3字的n-gram（适合中文）
                for n in range(1, min(4, len(text) + 1)):
                    for i in range(len(text) - n + 1):
                        gram = text[i:i+n]
                        # 过滤掉纯英文或纯数字的单字符
                        if len(gram) == 1 and (gram.isascii() or gram.isdigit()):
                            continue
                        ngrams.add(gram)
                
                return ngrams
            
            query_ngrams = extract_chinese_ngrams(query_lower)
            content_ngrams = extract_chinese_ngrams(content_lower)
            
            print(f"[DEBUG] 中文N-gram提取 - 查询: {sorted(list(query_ngrams))[:10]}...")  # 只显示前10个避免太长
            print(f"[DEBUG] 中文N-gram提取 - 内容: {sorted(list(content_ngrams))[:10]}...")
            
            # 3. N-gram重叠计算
            if not query_ngrams:
                return 0.0
                
            overlap_ngrams = query_ngrams & content_ngrams
            overlap_score = len(overlap_ngrams) / len(query_ngrams)
            
            print(f"[DEBUG] N-gram重叠: {sorted(list(overlap_ngrams))}, 重叠分数: {overlap_score:.4f}")
            
            # 4. 计算最终分数
            final_score = min(overlap_score, 1.0)
            
            print(f"[DEBUG] 最终关键词分数: {final_score:.4f}")
            print(f"[DEBUG] ============================================")
            
            return final_score
            
        except Exception as e:
            logger.error(f"计算关键词分数失败: {e}")
            return 0.0
    
    def _get_semantic_score_for_content(self, query: str, content: str) -> float:
        """
        为特定内容获取语义相似度分数
        
        Args:
            query: 查询文本
            content: 内容文本
            
        Returns:
            语义相似度分数 (0-1)
        """
        try:
            # 生成查询向量
            query_embedding = self._generate_embedding(query)
            if not query_embedding:
                return 0.0
            
            # 生成内容向量
            content_embedding = self._generate_embedding(content)
            if not content_embedding:
                return 0.0
            
            # 计算余弦相似度
            similarity = self.cosine_similarity(query_embedding, content_embedding)
            return max(0.0, similarity)  # 确保不为负数
            
        except Exception as e:
            logger.error(f"计算语义分数失败: {e}")
            return 0.0
    
    def update_conversation_memories(self, user_input: str, ai_response: str, importance_score: float = 0.5):
        """
        更新对话记忆到向量数据库（仅保存用户输入）
        
        Args:
            user_input: 用户输入
            ai_response: AI回复（保留参数为了兼容性，但不会保存）
            importance_score: 重要性评分
        """
        try:
            # 只将用户输入添加到向量数据库
            user_metadata = {
                "speaker": "user",
                "importance": importance_score,
                "conversation_pair": False  # 不再是对话对，只有用户输入
            }
            self.add_memory_to_vector_db(user_input, "conversation", user_metadata)
            
            # 不再保存AI回复到向量数据库
            logger.info(f"已将用户输入添加到向量数据库 - 重要性: {importance_score}, 内容: {user_input[:50]}...")
            
        except Exception as e:
            logger.error(f"更新用户输入记忆到向量数据库失败: {e}")
    
    def get_database_stats(self) -> Dict:
        """获取向量数据库统计信息"""
        try:
            total_vectors = self.faiss_index.ntotal if self.faiss_index else 0
            
            stats = {
                "total_memories": total_vectors,
                "memory_types": {},
                "latest_update": None,
                "faiss_index_type": str(type(self.faiss_index).__name__) if self.faiss_index else "None",
                "vector_dimension": self.dimension
            }
            
            # 统计不同类型的记忆数量
            for item in self.metadata_list:
                memory_type = item.get("memory_type", "unknown")
                stats["memory_types"][memory_type] = stats["memory_types"].get(memory_type, 0) + 1
                
                # 找到最新的更新时间
                timestamp = item.get("timestamp")
                if timestamp and (not stats["latest_update"] or timestamp > stats["latest_update"]):
                    stats["latest_update"] = timestamp
            
            return stats
            
        except Exception as e:
            logger.error(f"获取数据库统计信息失败: {e}")
            return {}
    
    def cleanup_old_memories(self, keep_count: int = 1000):
        """
        清理旧的记忆，保留最新的N条
        
        Args:
            keep_count: 保留的记忆数量
        """
        try:
            current_count = len(self.metadata_list)
            if current_count <= keep_count:
                logger.info(f"记忆数量 {current_count} 未超过限制 {keep_count}，无需清理")
                return
            
            # 按时间戳排序，保留最新的记忆
            indexed_metadata = [(i, item) for i, item in enumerate(self.metadata_list)]
            sorted_metadata = sorted(
                indexed_metadata,
                key=lambda x: x[1].get("timestamp", ""), 
                reverse=True
            )
            
            # 获取要保留的记忆索引
            keep_indices = [idx for idx, _ in sorted_metadata[:keep_count]]
            keep_metadata = [item for _, item in sorted_metadata[:keep_count]]
            
            # 重建FAISS索引
            logger.info(f"开始重建FAISS索引，保留 {len(keep_indices)} 条记忆")
            
            # 提取要保留的向量
            keep_vectors = []
            for idx in keep_indices:
                if idx < self.faiss_index.ntotal:
                    vector = self.faiss_index.reconstruct(idx)
                    keep_vectors.append(vector)
            
            if keep_vectors:
                # 创建新的FAISS索引
                new_index = faiss.IndexFlatIP(self.dimension)
                vectors_array = np.array(keep_vectors, dtype=np.float32)
                # 归一化向量
                norms = np.linalg.norm(vectors_array, axis=1, keepdims=True)
                vectors_array = vectors_array / (norms + 1e-10)  # 避免除零
                new_index.add(vectors_array)
                
                # 更新索引和元数据
                self.faiss_index = new_index
                self.metadata_list = keep_metadata
                
                # 保存更新后的数据
                self._save_faiss_index()
                
                logger.info(f"已清理旧记忆 - 原有: {current_count}, 保留: {len(self.metadata_list)}")
            else:
                logger.warning("没有找到有效的向量数据，跳过清理")
            
        except Exception as e:
            logger.error(f"清理旧记忆失败: {e}")
