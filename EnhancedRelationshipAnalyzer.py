# """
# 增强的关系分析器
# 用于智能识别用户身份和关系
# """

# import re
# from typing import Dict, Tuple, Optional


# class RelationshipAnalyzer:
#     """分析对话内容，智能识别用户身份和关系"""
    
#     def __init__(self):
#         # 身份关键词映射
#         self.identity_patterns = {
#             "mother": [
#                 r"我是.*妈妈", r"我是.*母亲", r"你.*妈妈来了",
#                 r"妈妈我", r"作为.*母亲", r"孩子.*我"
#             ],
#             "father": [
#                 r"我是.*爸爸", r"我是.*父亲", r"你.*爸爸来了",
#                 r"爸爸我", r"作为.*父亲", r"儿子.*我", r"女儿.*我"
#             ],
#             "spouse": [
#                 r"我是.*妻子", r"我是.*丈夫", r"我是.*老婆", r"我是.*老公",
#                 r"我们.*结婚", r"我们的.*纪念日", r"你.*另一半"
#             ],
#             "child": [
#                 r"我是.*儿子", r"我是.*女儿", r"爸爸你", r"妈妈你",
#                 r"我.*父母", r"你们.*生我"
#             ],
#             "friend": [
#                 r"我是.*朋友", r"我们.*同学", r"咱们.*一起玩",
#                 r"老朋友", r"哥们", r"闺蜜"
#             ],
#             "colleague": [
#                 r"我是.*同事", r"我们.*公司", r"一起.*工作",
#                 r"部门.*我", r"老板.*我"
#             ]
#         }
        
#         # 关系权重映射
#         self.relationship_weights = {
#             "mother": ("family", 0.95),      # 家人，极高亲密度
#             "father": ("family", 0.95),
#             "spouse": ("family", 1.0),       # 配偶，最高亲密度
#             "child": ("family", 0.9),
#             "friend": ("friend", 0.6),
#             "colleague": ("acquaintance", 0.4)
#         }
        
#         # 情感词汇
#         self.emotion_indicators = {
#             "love": ["爱", "想念", "思念", "亲爱的", "宝贝", "心肝"],
#             "care": ["担心", "关心", "惦记", "牵挂", "照顾"],
#             "family": ["家", "家人", "家里", "咱们家", "我们家"]
#         }
    
#     def analyze_identity(self, conversation_history: list) -> Tuple[Optional[str], float]:
#         """
#         分析对话历史，识别用户身份
        
#         Returns:
#             (identity_type, confidence): 身份类型和置信度
#         """
#         identity_scores = {}
        
#         # 分析所有对话
#         for conv in conversation_history:
#             text = conv.get("user_input", "") + conv.get("ai_response", "")
            
#             # 检查身份模式
#             for identity, patterns in self.identity_patterns.items():
#                 for pattern in patterns:
#                     if re.search(pattern, text):
#                         identity_scores[identity] = identity_scores.get(identity, 0) + 1
        
#         # 找出最可能的身份
#         if identity_scores:
#             best_identity = max(identity_scores.items(), key=lambda x: x[1])
#             confidence = min(best_identity[1] / len(conversation_history), 1.0)
#             return best_identity[0], confidence
        
#         return None, 0.0
    
#     def analyze_relationship_level(self, identity: Optional[str], 
#                                  conversation_history: list,
#                                  interaction_count: int) -> Dict:
#         """
#         综合分析关系等级和亲密度
        
#         Returns:
#             {
#                 "relationship": "family/friend/acquaintance",
#                 "intimacy_score": 0.0-1.0,
#                 "identity": "mother/father/...",
#                 "confidence": 0.0-1.0
#             }
#         """
#         # 基础评分（基于交互次数）
#         base_score = min(interaction_count * 0.01, 0.3)
        
#         # 身份加成
#         identity_score = 0
#         relationship_type = "acquaintance"
        
#         if identity and identity in self.relationship_weights:
#             relationship_type, identity_score = self.relationship_weights[identity]
        
#         # 情感分析加成
#         emotion_score = self._analyze_emotions(conversation_history)
        
#         # 话题深度加成
#         topic_score = self._analyze_topic_depth(conversation_history)
        
#         # 综合计算亲密度
#         intimacy_score = min(
#             base_score + identity_score * 0.6 + emotion_score * 0.2 + topic_score * 0.2,
#             1.0
#         )
        
#         # 动态调整关系类型
#         if intimacy_score > 0.8 and relationship_type == "acquaintance":
#             relationship_type = "friend"
#         elif intimacy_score > 0.9 and relationship_type == "friend":
#             relationship_type = "close_friend"
        
#         return {
#             "relationship": relationship_type,
#             "intimacy_score": round(intimacy_score, 2),
#             "identity": identity,
#             "identity_confidence": 0.8 if identity else 0.0
#         }
    
#     def _analyze_emotions(self, conversation_history: list) -> float:
#         """分析对话中的情感深度"""
#         emotion_count = 0
        
#         for conv in conversation_history[-10:]:  # 只看最近10条
#             text = conv.get("user_input", "") + conv.get("ai_response", "")
            
#             for emotion_type, words in self.emotion_indicators.items():
#                 for word in words:
#                     if word in text:
#                         emotion_count += 1
        
#         return min(emotion_count * 0.1, 1.0)
    
#     def _analyze_topic_depth(self, conversation_history: list) -> float:
#         """分析话题深度（是否涉及私人话题）"""
#         private_topics = ["家庭", "孩子", "健康", "心事", "秘密", "担忧", "梦想"]
#         topic_count = 0
        
#         for conv in conversation_history[-10:]:
#             text = conv.get("user_input", "")
#             for topic in private_topics:
#                 if topic in text:
#                     topic_count += 1
        
#         return min(topic_count * 0.15, 1.0)
    
#     def suggest_identity_questions(self, current_identity: Optional[str]) -> list:
#         """
#         建议AI主动询问的问题，以确认身份
#         """
#         if not current_identity:
#             return [
#                 "请问我该怎么称呼您呢？",
#                 "方便告诉我您是谁吗？这样我能更好地帮助您。",
#                 "我们好像是第一次见面，您是...？"
#             ]
        
#         # 根据猜测的身份，温和地确认
#         confirmation_questions = {
#             "mother": "您就是小明的妈妈吧？很高兴见到您！",
#             "father": "您是孩子的爸爸吗？",
#             "spouse": "是您啊，亲爱的！",
#             "child": "孩子，是你吗？",
#             "friend": "老朋友，真的是你吗？"
#         }
        
#         return [confirmation_questions.get(current_identity, "很高兴见到您！")]


# # 使用示例
# def integrate_with_memory_manager(memory_manager, conversation_history):
#     """
#     将关系分析器集成到记忆管理器中
#     """
#     analyzer = RelationshipAnalyzer()
    
#     # 分析身份
#     identity, confidence = analyzer.analyze_identity(conversation_history)
    
#     # 综合分析关系
#     relationship_info = analyzer.analyze_relationship_level(
#         identity,
#         conversation_history,
#         memory_manager.memories["profile"]["interaction_count"]
#     )
    
#     # 更新用户画像
#     memory_manager.memories["profile"].update({
#         "detected_identity": identity,
#         "identity_confidence": confidence,
#         "relationship": relationship_info["relationship"],
#         "intimacy_score": relationship_info["intimacy_score"]
#     })
    
#     return relationship_info
