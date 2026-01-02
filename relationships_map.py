"""
朱元璋简化知识图谱系统
只负责初始化图谱和查询关系，不做复杂的增强功能
"""

import os
import json
import pandas as pd
from typing import Dict, List, Optional
import logging
from neo4j import GraphDatabase
from datetime import datetime
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

logger = logging.getLogger(__name__)

# 禁用httpx的HTTP请求日志
logging.getLogger("httpx").setLevel(logging.WARNING)


class SimpleCharacterGraph:
    """通用角色知识图谱管理器"""
    
    def __init__(self, character_name: str = "朱元璋", character_id: str = "CHARACTER_朱元璋"):
        self.character_name = character_name
        self.character_id = character_id
        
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
        
        # 存储角色名称映射 (ID -> 角色名)
        self.character_names = {}
        
        # 存储已知的角色关系 (ID -> 关系)
        self.character_relationships = {}
        
    def _initialize_database(self):
        """初始化Neo4j数据库结构"""
        with self.driver.session(database=self.neo4j_database) as session:
            try:
                # 为角色节点创建唯一约束
                session.run("CREATE CONSTRAINT character_name_unique IF NOT EXISTS FOR (c:Character) REQUIRE c.name IS UNIQUE")
                session.run("CREATE INDEX character_id_index IF NOT EXISTS FOR (c:Character) ON (c.character_id)")
                # 注释掉特定关系类型的索引，因为现在使用动态关系类型
                # session.run("CREATE INDEX relationship_type_index IF NOT EXISTS FOR ()-[r:RELATED_TO]-() ON (r.relationship_type)")
                logger.info("✅ 数据库约束和索引创建完成")
            except Exception as e:
                logger.warning(f"创建约束失败（可能已存在）: {e}")
    
    def initialize_from_files(self, characters_file_path: str, relationships_file_path: str, character_id: str = None, character_name: str = None) -> Dict:
        """
        从两个独立文件初始化知识图谱
        
        Args:
            characters_file_path: 人物信息文件路径 (支持Excel/CSV格式)
            relationships_file_path: 关系信息文件路径 (支持Excel/CSV格式)
            character_id: 数字人角色ID（如果提供，会覆盖初始化时的设置）
            character_name: 数字人角色名（如果提供，会覆盖初始化时的设置）
        
        文件格式要求：
        人物信息文件：
        - 第一列：角色ID
        - 第二列：角色名
        
        关系信息文件：
        - 第一列：起点角色名
        - 第二列：终点角色名  
        - 第三列：关系类型
        """
        # 如果提供了新的角色信息，更新当前实例
        if character_id:
            self.character_id = character_id
        if character_name:
            self.character_name = character_name
            
        try:
            # 读取人物信息文件
            characters_df = self._read_file(characters_file_path)
            
            # 读取关系信息文件
            relationships_df = self._read_file(relationships_file_path)
            
            # 验证表格格式
            if characters_df.shape[1] < 2:
                raise ValueError("人物信息文件至少需要2列：角色ID、角色名")
            
            if relationships_df.shape[1] < 4:
                raise ValueError("关系信息文件至少需要4列：起点角色名、终点角色名、正向关系类型、逆向关系类型")
            
            # 重命名列
            characters_df.columns = ['character_id', 'character_name'] + list(characters_df.columns[2:])
            relationships_df.columns = ['start_character', 'end_character', 'forward_relationship', 'reverse_relationship'] + list(relationships_df.columns[4:])
            
            # 移除空行
            characters_df = characters_df.dropna(subset=['character_id', 'character_name'])
            relationships_df = relationships_df.dropna(subset=['start_character', 'end_character', 'forward_relationship', 'reverse_relationship'])
            
            created_characters = 0
            created_relationships = 0
            
            # 第一步：创建所有角色节点
            character_name_to_id = {}
            logger.info(f"🚀 开始创建角色节点，共{len(characters_df)}个角色")
            
            for index, row in characters_df.iterrows():
                try:
                    character_id = str(row['character_id']).strip()
                    character_name = str(row['character_name']).strip()
                    
                    # 存储角色名称映射
                    self.character_names[character_id] = character_name
                    character_name_to_id[character_name] = character_id
                    
                    # 创建角色节点
                    self._create_character_node(character_id, character_name)
                    created_characters += 1
                    
                    logger.info(f"✅ 已创建角色节点: {character_name} ({character_id})")
                    
                except Exception as e:
                    logger.error(f"❌ 创建角色节点失败 (第{index+2}行): {e}")
                    continue
            
            # 第二步：创建所有关系
            logger.info(f"🔗 开始创建角色关系，共{len(relationships_df)}个关系")
            
            for index, row in relationships_df.iterrows():
                try:
                    start_name = str(row['start_character']).strip()
                    end_name = str(row['end_character']).strip()
                    forward_relationship = str(row['forward_relationship']).strip()
                    reverse_relationship = str(row['reverse_relationship']).strip()
                    
                    # 通过角色名查找角色ID
                    start_id = character_name_to_id.get(start_name)
                    end_id = character_name_to_id.get(end_name)
                    
                    if not start_id:
                        logger.warning(f"⚠️ 未找到起点角色 '{start_name}' 的ID，跳过关系创建 (第{index+2}行)")
                        continue
                        
                    if not end_id:
                        logger.warning(f"⚠️ 未找到终点角色 '{end_name}' 的ID，跳过关系创建 (第{index+2}行)")
                        continue
                    
                    # 创建双向关系
                    actual_created = self._create_bidirectional_relationship(
                        start_id, start_name,
                        end_id, end_name,
                        forward_relationship,
                        reverse_relationship
                    )
                    created_relationships += actual_created  # 使用实际创建的关系数量
                    
                    logger.info(f"✅ 已创建双向关系({actual_created}条): {start_name} -> {end_name} ({forward_relationship}), {end_name} -> {start_name} ({reverse_relationship})")
                    
                except Exception as e:
                    logger.error(f"❌ 创建关系失败 (第{index+2}行): {e}")
                    continue
            
            # 保存角色映射
            self._save_character_mappings()
            
            result = {
                "status": "success",
                "total_characters": len(characters_df),
                "total_relationships": len(relationships_df),
                "created_characters": created_characters,
                "created_relationships": created_relationships,
                "character_names": self.character_names,
                "msg": f"成功初始化{self.character_name}知识图谱：{created_characters}个角色，{created_relationships}个关系"
            }
            
            logger.info(f"🎉 {self.character_name}知识图谱初始化完成: {result['msg']}")
            return result
            
        except Exception as e:
            error_msg = f"❌ 初始化{self.character_name}知识图谱失败: {str(e)}"
            logger.error(error_msg)
            raise Exception(error_msg)
    
    def _read_file(self, file_path: str) -> pd.DataFrame:
        """
        根据文件扩展名读取文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            pandas DataFrame
        """
        file_extension = file_path.split('.')[-1].lower()
        
        if file_extension in ['xlsx', 'xls']:
            return pd.read_excel(file_path)
        elif file_extension == 'csv':
            # 尝试不同的编码
            for encoding in ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']:
                try:
                    return pd.read_csv(file_path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
            raise ValueError(f"无法读取CSV文件 {file_path}，尝试了多种编码都失败")
        else:
            raise ValueError(f"不支持的文件格式: {file_extension}，请使用Excel (.xlsx, .xls) 或 CSV (.csv) 格式")
    
    def _create_character_node(self, character_id: str, character_name: str):
        """创建角色节点"""
        with self.driver.session(database=self.neo4j_database) as session:
            query = """
            MERGE (c:Character {character_id: $character_id})
            SET c.name = $character_name,
                c.created_at = datetime(),
                c.updated_at = datetime()
            """
            session.run(query, character_id=character_id, character_name=character_name)
    
    def _create_bidirectional_relationship(self, 
                                         start_id: str, start_name: str,
                                         end_id: str, end_name: str,
                                         forward_relationship_type: str,
                                         reverse_relationship_type: str):
        """创建双向角色关系"""
        with self.driver.session(database=self.neo4j_database) as session:
            def create_relationship_tx(tx, start_id, end_id, forward_rel_type, reverse_rel_type):
                # 清理关系类型字符串，避免特殊字符问题
                forward_rel_clean = forward_rel_type.strip().replace("'", "").replace("`", "")
                reverse_rel_clean = reverse_rel_type.strip().replace("'", "").replace("`", "")
                
                # 创建正向关系: start -> end
                forward_query = f"""
                MATCH (start:Character {{character_id: $start_id}})
                MATCH (end:Character {{character_id: $end_id}})
                MERGE (start)-[forward_rel:`{forward_rel_clean}`]->(end)
                SET forward_rel.relationship_type = $forward_relationship_type,
                    forward_rel.created_at = datetime(),
                    forward_rel.source = "excel_import",
                    forward_rel.confidence = 1.0,
                    forward_rel.direction = "forward"
                RETURN count(forward_rel) as forward_count
                """
                
                forward_result = tx.run(forward_query, 
                               start_id=start_id, end_id=end_id, 
                               forward_relationship_type=forward_rel_type)
                forward_count = forward_result.single()["forward_count"]
                
                # 创建逆向关系: end -> start  
                reverse_query = f"""
                MATCH (start:Character {{character_id: $start_id}})
                MATCH (end:Character {{character_id: $end_id}})
                MERGE (end)-[reverse_rel:`{reverse_rel_clean}`]->(start)
                SET reverse_rel.relationship_type = $reverse_relationship_type,
                    reverse_rel.created_at = datetime(),
                    reverse_rel.source = "excel_import",
                    reverse_rel.confidence = 1.0,
                    reverse_rel.direction = "reverse"
                RETURN count(reverse_rel) as reverse_count
                """
                
                reverse_result = tx.run(reverse_query, 
                               start_id=start_id, end_id=end_id, 
                               reverse_relationship_type=reverse_rel_type)
                reverse_count = reverse_result.single()["reverse_count"]
                
                return forward_count, reverse_count
            
            try:
                # 使用显式事务执行双向关系创建
                forward_count, reverse_count = session.execute_write(
                    create_relationship_tx, 
                    start_id, end_id, 
                    forward_relationship_type, reverse_relationship_type
                )
                
                logger.info(f"双向关系创建成功: {start_name} <-> {end_name}")
                logger.info(f"   正向: {start_name} -[{forward_relationship_type}]-> {end_name} (创建{forward_count}条)")
                logger.info(f"   逆向: {end_name} -[{reverse_relationship_type}]-> {start_name} (创建{reverse_count}条)")
                
                return forward_count + reverse_count
                
            except Exception as e:
                logger.error(f"创建双向关系失败: {start_name} <-> {end_name}, 错误: {e}")
                raise
    
    def query_character_relationship(self, character1_name: str, character2_name: str) -> Optional[Dict]:
        """
        查询两个角色间的关系（基于角色名查询）
        
        Args:
            character1_name: 角色1的名称
            character2_name: 角色2的名称
            
        Returns:
            关系信息字典或None
        """
        with self.driver.session(database=self.neo4j_database) as session:
            query = """
            MATCH (c1:Character {name: $char1_name})-[r]->(c2:Character {name: $char2_name})
            RETURN c1.name as from_name, 
                   c2.name as to_name,
                   COALESCE(r.relationship_type, type(r)) as relationship, 
                   r.confidence as confidence,
                   r.source as source
            """
            
            result = session.run(query, char1_name=character1_name, char2_name=character2_name)
            record = result.single()
            
            if record:
                return {
                    "from_name": record["from_name"],
                    "to_name": record["to_name"],
                    "relationship": record["relationship"],
                    "confidence": record["confidence"],
                    "source": record["source"]
                }
            return None
    
    def detect_mentioned_characters_by_llm(self, user_input: str, current_character_name: str, user_character_name: str) -> List[str]:
        """
        使用LLM检测用户输入中提到的其他角色名称，并推断与整个关系网络的双向关系
        """
        try:
            from openai import OpenAI
            import json
            import os
            from dotenv import load_dotenv
            
            # 加载环境变量
            load_dotenv()
            api_key = os.getenv('DOUBAO_API_KEY')
            
            if not api_key:
                logger.warning("未找到 DEEPSEEK_API_KEY，角色检测功能不可用")
                return []
            
            # 查询用户角色的所有现有关系
            user_relationships = self._query_user_all_relationships(user_character_name)
            
            # 构建关系网络描述
            relationship_network = []
            related_characters = set()
            if user_relationships:
                relationship_network.append(f"【{user_character_name}的现有关系网络】")
                for rel in user_relationships:
                    related_char = rel['related_character']
                    related_characters.add(related_char)
                    
                    # 描述双向关系
                    if rel['outgoing_relationship']:
                        relationship_network.append(f"- {user_character_name}是{related_char}的{rel['outgoing_relationship']}")
                    if rel['incoming_relationship']:
                        relationship_network.append(f"- {related_char}是{user_character_name}的{rel['incoming_relationship']}")
            else:
                relationship_network.append(f"【{user_character_name}的现有关系网络】")
                relationship_network.append("- 暂无已知关系")
            
            # 创建客户端
            client = OpenAI(
                api_key=api_key,
                base_url="https://ark.cn-beijing.volces.com/api/v3/"
            )
            
            # 构建增强的提示词
            prompt = f"""请分析以下用户输入，识别其中提到的新角色(关系网络中没有的角色)，并推断该新角色与整个关系网络中所有角色的可能双向关系。

【当前对话信息】
- 数字人角色（AI）：{current_character_name}
- 用户角色（对话者）：{user_character_name}

{chr(10).join(relationship_network)}

【用户输入】
{user_input}

【任务要求】
1.如果没有提到新角色，但是有提到除{current_character_name}和{user_character_name}之外的其他角色，返回：{{"mentioned_characters": [{{"name": "其他角色名", "relationships": {{}}}}]}}，不用继续推理，直接返回即可。
2.如果没有提到新角色，返回：{{"mentioned_characters": []}}，不用继续推理，直接返回即可。
3.如果有提到新角色，从用户输入中找出提到的新角色名称
4.基于上述关系网络和语境，推断新角色与所有相关角色的双向关系
5.返回JSON格式：
{{
  "mentioned_characters": [
    {{
      "name": "新角色名",
      "relationships": {{"""

            # 为每个已知角色创建双向关系字段
            relationship_fields = []
            all_characters = set()
            
            # 收集所有需要创建关系的角色（避免重复）
            if user_character_name:
                all_characters.add(user_character_name)
            all_characters.add(current_character_name)
            all_characters.update(related_characters)
            
            # 为所有角色创建双向关系字段
            for character in sorted(all_characters):  # 排序保证一致性
                relationship_fields.append(f'        "{character}_to_new": "{character}是新角色的谁或空字符串"')
                relationship_fields.append(f'        "new_to_{character}": "新角色是{character}谁或空字符串"')
            
            prompt += ',\n'.join(relationship_fields) + """
      }}
    }}
  ]
}}

【关系推断规则】
- 基于已知的关系网络和语境上下文进行逻辑推理
- 关系类型示例：父亲、儿子、母亲、女儿、兄弟、姐妹、朋友、同事、师父、弟子等
- 如果某个关系不存在或无法推断，对应字段填写空字符串""
- 注意关系的方向性，如"父亲"和"儿子"是互逆的

【示例推理】
如果朱棣提到"我的妻子徐氏"，而已知朱元璋是朱棣的父亲：
- 徐氏是朱棣的妻子，朱棣是徐氏的丈夫
- 徐氏是朱元璋的儿媳，朱元璋是徐氏的公公

"""
            
            response = client.chat.completions.create(
                model="doubao-seed-1-6-250615",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # 解析JSON响应
            try:
                result = json.loads(result_text)
                mentioned_characters = result.get("mentioned_characters", [])
                
                logger.info(f"LLM检测到提及角色: {len(mentioned_characters)}个")
                for char in mentioned_characters:
                    char_name = char.get("name", "未知")
                    relationships = char.get("relationships", {})
                    logger.info(f"  - {char_name}: {len(relationships)}个关系")
                
                return mentioned_characters  # 返回新格式的角色信息（包含完整关系网络）
                
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败: {e}, 原文: {result_text}")
                return []
            
        except Exception as e:
            logger.error(f"LLM角色检测失败: {e}")
            return []
    
    def get_character_relationships_context(self, mentioned_characters: List, user_character_name: str = None) -> str:
        """
        获取角色关系上下文，用于拼接到prompt中（优先使用Neo4j关系，未知角色使用LLM推测关系并添加到数据库）
        
        Args:
            mentioned_characters: 被提及的角色信息列表，新格式包含完整关系网络信息
            user_character_name: 用户角色名
            
        Returns:
            关系上下文字符串
        """
        if not mentioned_characters:
            return ""
        
        context_parts = []
        
        # 添加对话角色信息
        if user_character_name:
            context_parts.append(f"当前与你对话的角色是：{user_character_name}")
        
        # 处理新格式的角色信息（包含完整关系网络）
        for mentioned_item in mentioned_characters:
            mentioned_name = mentioned_item.get("name", "")
            relationships = mentioned_item.get("relationships", {})
            
            if not mentioned_name:
                continue
                
            logger.info(f"🔍 处理角色: {mentioned_name}, 关系网络: {len(relationships)}个")
                
            # 检查角色是否已存在
            character_exists = self._character_exists(mentioned_name)
            logger.info(f"角色存在检查: {mentioned_name} 存在={character_exists}")
            
            if not character_exists and relationships:
                logger.info(f"发现新角色: {mentioned_name}，准备添加到数据库")
                self._add_new_character_with_network_relationships(mentioned_name, relationships)
            elif character_exists:
                logger.info(f"角色已存在: {mentioned_name}，跳过添加")
            else:
                logger.info(f"无关系信息: {mentioned_name}，跳过添加")
            
            # 构建关系描述（优先使用数据库中的实际关系）
            mentioned_context = []
            
            # 查询数字人与被提及角色的关系
            ai_to_mentioned = self.query_character_relationship(self.character_name, mentioned_name)
            mentioned_to_ai = self.query_character_relationship(mentioned_name, self.character_name)
            
            if mentioned_to_ai:
                mentioned_context.append(f"{mentioned_name}是你的{mentioned_to_ai['relationship']}")
            elif ai_to_mentioned:
                # 需要从反向关系推断
                reverse_relation = self._infer_reverse_relationship(ai_to_mentioned['relationship']) if hasattr(self, '_infer_reverse_relationship') else ai_to_mentioned['relationship']
                mentioned_context.append(f"{mentioned_name}与你的关系：{reverse_relation}")
            
            # 查询用户角色与被提及角色的关系
            if user_character_name:
                user_to_mentioned = self.query_character_relationship(user_character_name, mentioned_name)
                mentioned_to_user = self.query_character_relationship(mentioned_name, user_character_name)
                
                if mentioned_to_user:
                    mentioned_context.append(f"{mentioned_name}是{user_character_name}的{mentioned_to_user['relationship']}")
                elif user_to_mentioned:
                    # 需要从反向关系推断
                    reverse_relation = self._infer_reverse_relationship(user_to_mentioned['relationship']) if hasattr(self, '_infer_reverse_relationship') else user_to_mentioned['relationship']
                    mentioned_context.append(f"{mentioned_name}与{user_character_name}的关系：{reverse_relation}")
            
            if mentioned_context:
                context_parts.extend(mentioned_context)
        
        # 构建关系上下文
        if len(context_parts) > 1:  # 除了对话角色信息外还有其他关系
            return f"【相关角色关系】\n" + "\n".join(context_parts)
        elif len(context_parts) == 1 and user_character_name:  # 只有对话角色信息
            return f"【对话信息】\n" + context_parts[0]
        
        return ""
    
    def _add_new_character_with_network_relationships(self, new_character_name: str, relationships: Dict[str, str]):
        """
        将新角色添加到数据库中，并根据完整的关系网络信息建立所有相关关系
        
        Args:
            new_character_name: 新角色名称
            relationships: 关系字典，格式为 {"角色1_to_new": "关系类型", "new_to_角色1": "关系类型", ...}
        """
        try:
            import uuid
            
            # 生成新角色的UUID
            new_character_id = f"char_{uuid.uuid4().hex[:8]}"
            
            with self.driver.session(database=self.neo4j_database) as session:
                # 创建新角色节点
                create_character_query = """
                CREATE (c:Character {
                    character_id: $character_id,
                    name: $name,
                    created_at: datetime(),
                    updated_at: datetime(),
                    source: "llm_network_detected"
                })
                """
                
                session.run(create_character_query, 
                           character_id=new_character_id,
                           name=new_character_name)
                logger.info(f"新角色节点已创建: {new_character_name} (ID: {new_character_id})")
                
                # 处理所有关系
                created_relationships = 0
                relationship_summary = []
                
                for rel_key, rel_type in relationships.items():
                    if not rel_type or rel_type.strip() == "":
                        continue  # 跳过空关系
                    
                    rel_type = rel_type.strip()
                    
                    # 解析关系方向
                    if "_to_new" in rel_key:
                        # 其他角色 -> 新角色的关系
                        from_character = rel_key.replace("_to_new", "")
                        to_character = new_character_name
                        logger.info(f"创建关系: {from_character} -[{rel_type}]-> {to_character}")
                        
                    elif f"new_to_" in rel_key:
                        # 新角色 -> 其他角色的关系
                        to_character = rel_key.replace("new_to_", "")
                        from_character = new_character_name
                        logger.info(f"🔗 创建关系: {from_character} -[{rel_type}]-> {to_character}")
                        
                    else:
                        logger.warning(f"无法解析关系键: {rel_key}")
                        continue
                    
                    # 检查目标角色是否存在
                    target_character = to_character if from_character == new_character_name else from_character
                    if not self._character_exists(target_character):
                        logger.warning(f"目标角色不存在: {target_character}，跳过关系创建")
                        continue
                    
                    # 创建关系
                    try:
                        self._create_relationship_by_name(from_character, to_character, rel_type)
                        created_relationships += 1
                        relationship_summary.append(f"{from_character} -[{rel_type}]-> {to_character}")
                        logger.info(f"关系创建成功: {from_character} -[{rel_type}]-> {to_character}")
                        
                    except Exception as rel_error:
                        logger.error(f"关系创建失败: {from_character} -[{rel_type}]-> {to_character}, 错误: {rel_error}")
                        continue
                
                logger.info(f"🎉 新角色完全添加成功: {new_character_name} (ID: {new_character_id})")
                logger.info(f"   📊 关系统计: 成功创建{created_relationships}个关系")
                for summary in relationship_summary:
                    logger.info(f"      - {summary}")
                
                # 更新本地映射
                self.character_names[new_character_id] = new_character_name
                
        except Exception as e:
            logger.error(f"添加新角色与网络关系失败: {new_character_name}, 错误: {e}")
            logger.error(f"关系信息: {relationships}")
    
    def _create_relationship_by_name(self, from_name: str, to_name: str, relationship_type: str):
        """基于角色名创建关系"""
        with self.driver.session(database=self.neo4j_database) as session:
            # 清理关系类型字符串
            relationship_clean = relationship_type.strip().replace("'", "").replace("`", "")
            
            query = f"""
            MATCH (from:Character {{name: $from_name}})
            MATCH (to:Character {{name: $to_name}})
            MERGE (from)-[r:`{relationship_clean}`]->(to)
            SET r.relationship_type = $relationship_type,
                r.created_at = datetime(),
                r.source = "llm_inferred",
                r.confidence = 0.7
            """
            
            session.run(query, 
                       from_name=from_name, 
                       to_name=to_name, 
                       relationship_type=relationship_type)
    
    def _infer_reverse_relationship(self, relationship_type: str) -> str:
        """推测反向关系类型"""
        reverse_mapping = {
            "朋友": "朋友",
            "同事": "同事", 
            "师父": "弟子",
            "弟子": "师父",
            "老师": "学生",
            "学生": "老师",
            "父亲": "儿子",
            "儿子": "父亲",
            "母亲": "儿子",  # 简化处理
            "兄弟": "兄弟",
            "姐妹": "姐妹",
            "丈夫": "妻子",
            "妻子": "丈夫"
        }
        
        return reverse_mapping.get(relationship_type, relationship_type)
    
    def _character_exists(self, character_name: str) -> bool:
        """检查角色是否已存在于数据库中"""
        try:
            with self.driver.session(database=self.neo4j_database) as session:
                query = "MATCH (c:Character {name: $name}) RETURN c LIMIT 1"
                result = session.run(query, name=character_name)
                return result.single() is not None
        except Exception as e:
            logger.error(f"检查角色存在性失败: {character_name}, 错误: {e}")
            return False
    
    def _query_user_all_relationships(self, user_character_name: str) -> List[Dict]:
        """
        查询用户角色在数据库中的所有现有关系
        
        Args:
            user_character_name: 用户角色名称
            
        Returns:
            关系信息列表，每个元素包含：
            {
                'related_character': '相关角色名',
                'outgoing_relationship': '用户->相关角色的关系',  
                'incoming_relationship': '相关角色->用户的关系'
            }
        """
        if not user_character_name:
            return []
            
        try:
            with self.driver.session(database=self.neo4j_database) as session:
                # 查询用户角色的所有双向关系
                query = """
                MATCH (user:Character {name: $user_name})
                MATCH (related:Character)
                WHERE user <> related AND (user)-[]-(related)
                OPTIONAL MATCH (user)-[r_out]->(related)
                OPTIONAL MATCH (related)-[r_in]->(user)
                RETURN DISTINCT related.name as related_character,
                       COALESCE(r_out.relationship_type, type(r_out)) as outgoing_relationship,
                       COALESCE(r_in.relationship_type, type(r_in)) as incoming_relationship
                ORDER BY related.name
                """
                
                result = session.run(query, user_name=user_character_name)
                relationships = []
                
                for record in result:
                    relationship_info = {
                        'related_character': record['related_character'],
                        'outgoing_relationship': record['outgoing_relationship'],  # 用户->相关角色
                        'incoming_relationship': record['incoming_relationship']   # 相关角色->用户
                    }
                    relationships.append(relationship_info)
                
                logger.info(f"查询到{user_character_name}的{len(relationships)}个相关角色关系")
                return relationships
                
        except Exception as e:
            logger.error(f"查询{user_character_name}的关系失败: {e}")
            return []

    
    def _save_character_mappings(self):
        """保存角色映射信息到文件"""
        mappings = {
            "character_names": self.character_names,
            "character_relationships": self.character_relationships,
            "character_id": self.character_id,
            "character_name": self.character_name,
            "last_updated": datetime.now().isoformat()
        }
        
        # 基于角色名创建目录
        character_dir = f"memory_storage/{self.character_name}"
        os.makedirs(character_dir, exist_ok=True)
        
        mapping_file = f"{character_dir}/character_mappings.json"
        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mappings, f, ensure_ascii=False, indent=2)
        
        logger.info(f"{self.character_name}角色映射信息已保存")
    
    def _load_character_mappings(self):
        """从文件加载角色映射信息"""
        try:
            # 基于角色名查找文件
            character_dir = f"memory_storage/{self.character_name}"
            mapping_file = f"{character_dir}/character_mappings.json"
            
            with open(mapping_file, 'r', encoding='utf-8') as f:
                mappings = json.load(f)
                self.character_names = mappings.get("character_names", {})
                self.character_relationships = mappings.get("character_relationships", {})
                logger.info(f"已加载{self.character_name}的{len(self.character_names)}个角色映射")
        except FileNotFoundError:
            logger.info(f"未找到{self.character_name}的角色映射文件，将使用空映射")
        except Exception as e:
            logger.error(f"加载{self.character_name}的角色映射失败: {e}")
    
    def query_character_graph(self, character_id: str, character_name: str) -> Dict:
        """
        查询指定数字人角色的完整关系图谱
        
        Args:
            character_id: 数字人角色ID
            character_name: 数字人角色名
            
        Returns:
            包含角色信息和关系的完整图谱数据
        """
        with self.driver.session(database=self.neo4j_database) as session:
            # 查询主角色信息
            main_character_query = """
            MATCH (main:Character {character_id: $character_id})
            RETURN main.character_id as character_id, 
                   main.name as character_name,
                   main.created_at as created_at,
                   main.updated_at as updated_at
            """
            
            main_result = session.run(main_character_query, character_id=character_id)
            main_record = main_result.single()
            
            if not main_record:
                raise ValueError(f"未找到角色: {character_id} ({character_name})")
            
            # 查询双向关系（先找所有相关角色，再查双向关系）
            relationships_query = """
            MATCH (main:Character {character_id: $character_id})
            MATCH (related:Character)
            WHERE (main)-[]-(related)
            OPTIONAL MATCH (main)-[r_out]->(related)
            OPTIONAL MATCH (related)-[r_in]->(main)
            RETURN DISTINCT related.character_id as related_character_id,
                   related.name as related_character_name,
                   COALESCE(r_out.relationship_type, type(r_out)) as relationship_type_forward,
                   COALESCE(r_in.relationship_type, type(r_in)) as relationship_type_reverse,
                   COALESCE(r_out.confidence, r_in.confidence) as confidence,
                   COALESCE(r_out.source, r_in.source) as source,
                   COALESCE(r_out.created_at, r_in.created_at) as relationship_created_at
            ORDER BY related.name
            """
            
            relationships_result = session.run(relationships_query, character_id=character_id)
            
            # 处理合并的双向关系数据
            relationships = []
            forward_relationship_stats = {}
            reverse_relationship_stats = {}
            total_relationships = 0
            
            for record in relationships_result:
                forward_rel = record["relationship_type_forward"]
                reverse_rel = record["relationship_type_reverse"]
                
                relationship_data = {
                    "related_character_id": record["related_character_id"],
                    "related_character_name": record["related_character_name"],
                    "relationship_type_forward": forward_rel,  # 朱元璋对此人的关系
                    "relationship_type_reverse": reverse_rel,  # 此人对朱元璋的关系
                    "confidence": record["confidence"],
                    "source": record["source"],
                    "created_at": record["relationship_created_at"].isoformat() if record["relationship_created_at"] else None
                }
                relationships.append(relationship_data)
                
                # 统计关系类型
                if forward_rel:
                    forward_relationship_stats[forward_rel] = forward_relationship_stats.get(forward_rel, 0) + 1
                    total_relationships += 1
                if reverse_rel:
                    reverse_relationship_stats[reverse_rel] = reverse_relationship_stats.get(reverse_rel, 0) + 1
                    total_relationships += 1
            
            # 构建返回结果
            graph_data = {
                "main_character": {
                    "character_id": main_record["character_id"],
                    "character_name": main_record["character_name"],
                    "created_at": main_record["created_at"].isoformat() if main_record["created_at"] else None,
                    "updated_at": main_record["updated_at"].isoformat() if main_record["updated_at"] else None
                },
                "relationships": relationships,
                "statistics": {
                    "total_relationship_edges": total_relationships,
                    "unique_related_characters": len(relationships),
                    "forward_relationship_types": forward_relationship_stats,  # 朱元璋对其他人的关系统计
                    "reverse_relationship_types": reverse_relationship_stats,  # 其他人对朱元璋的关系统计
                    "forward_relationships_count": len(forward_relationship_stats),
                    "reverse_relationships_count": len(reverse_relationship_stats)
                }
            }
            
            return graph_data


# 全局实例字典，按角色名存储
character_graphs = {}

def get_relationships_graph(character_name: str = "朱元璋", character_id: str = None):
    """
    获取指定角色的知识图谱实例（单例模式）
    
    Args:
        character_name: 角色名称
        character_id: 角色ID（可选，如果不提供会自动生成）
        
    Returns:
        SimpleCharacterGraph实例
    """
    global character_graphs
    
    # 如果没有提供character_id，根据角色名自动生成
    if character_id is None:
        character_id = f"CHARACTER_{character_name}"
    
    # 使用角色名作为key
    if character_name not in character_graphs:
        character_graphs[character_name] = SimpleCharacterGraph(character_name, character_id)
        character_graphs[character_name]._load_character_mappings()
        
    return character_graphs[character_name]
