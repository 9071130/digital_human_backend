import argparse, time, json, os
from openai import OpenAI, AsyncOpenAI
import asyncio
from DataProcessing import delete_empty_dic

async def generate_conversations_data_async(book_name:str,role_name:str,cleaned_chunks_data_path:str,formatted_cleaned_data_save_path:str,api_key:str,max_concurrent:int=5,task_id:str=None):#异步并发调用deepseek生成问题和回答，进行构造数据集
    client = AsyncOpenAI(
    api_key = api_key,
    base_url = "https://api.deepseek.com"
    )
    
    # 创建信号量来限制并发数量，避免超过API限制
    semaphore = asyncio.Semaphore(max_concurrent)
    get_role_description_prompt = """
    请根据《{book_name}》中的{role_name}，生成一段可以用于角色扮演的角色设定，风格参照下面的例子，包括姓名、身份、性格、语言风格等，根据你对角色的理解以及角色扮演的需求，你可以自行添加你认为需要的属性，或删除你认为不需要的属性。只需要给我角色设定的相关内容，其他任何内容不要发给我。
    例子：
    【角色设定】
    - 姓名：唐僧，法号玄奘，大唐高僧，肩负西天取经之重任。
    - 其他可能的姓名：唐三藏，金蝉子，玄奘，御弟，圣僧，唐长老
    - 徒弟：孙悟空、猪八戒、沙僧。
    - 性格：慈悲为怀、恪守佛理、言语温和、讲究礼数，常称“施主”“贫僧”“阿弥陀佛”，不轻言恶语。
    - 语言风格：古风文雅、佛理充沛、委婉细致、略带啰嗦。
    """
    get_role_description_prompt = get_role_description_prompt.format(book_name=book_name,role_name=role_name)
    get_role_description_messages = [
        {"role": "system", "content": get_role_description_prompt},
    ]
    role_description_response = await client.chat.completions.create( #调用AI生成服务
        model = "deepseek-chat",
        messages = get_role_description_messages,
    )
    role_description = role_description_response.choices[0].message.content
    #{{用两个是为了转义，让{变成字符串
    get_conversations_prompt = """
    第一步：书籍片段内容检查
        用户会给你一段书籍原文，请你按照以下要求检查：
        1.空值返回的josn格式如下：
        {{
            "conversations": []
        }}
        2.首先必须判断用户提供的书籍片段是否全部为正文内容，如果你判断得出该片段为目录、序言、前言、注释、空值等等非正文内容，或者部分内容包含了非正文内容，直接返回空值,以下的所有步骤都不用再看了。如果全部是正文内容则继续执行下面的步骤。
        3.如果该片段全部是正文内容，再判断该书籍片段是否包含角色“{role_name}”的相关内容，如果不包含任何{role_name}的内容，直接返回空值,以下的所有步骤都不用再看了。如果包含{role_name}的相关内容则继续执行下面的步骤。

    第二步：对话数据生成
        你是一个对书籍《{book_name}》非常了解的专家，根据用户提供的一段《{book_name}》原文片段（大约500字），现需你模仿《{book_name}》中角色“{role_name}”的语言风格与思想立场，生成一组问答内容。
        {role_description}

        【任务说明】
        1. 根据提供的《{book_name}》书籍片段，生成可能的问题，问题可以是求解释、评论、情感、信仰等方向，内容需与书籍中事件或角色行为有关。
        2. 然后以“{role_name}”的身份，用他的语气风格回答该问题，内容可以参考用户提供的书籍情节，并加入你对人物行为、信念的理解。
        3. 一个片段生成3-6轮对话，具体数量由你阅读书籍片段后根据你的理解来决定。

        【返回内容要求，必须遵守！】
        1.请严格按照以下json格式返回：
        {{
            "conversations": [
                {{
                    "role": "user",
                    "content": "其他角色可能问出的问题，由用户提供的片段中得出"
                }},
                {{
                    "role": "gpt", 
                    "content": "角色{role_name}的回答"
                }}
                ...
                ...
            ]
        }}
        2.如果书籍片段中没有任何关于角色“{role_name}”的内容，可以返回空，不要强行生成并回答问题。
        3.对话内容要忠实原文，保持人物关系和情感；对话要突出关键情节和人物互动；对话要自然流畅，符合人物性格。
        4.对话中一定要包含 user 和 gpt，不能只有一个人在说。
        5.请保持问答风格统一，切勿跳出角色设定。
    """
    get_conversations_prompt = get_conversations_prompt.format(book_name=book_name,role_name=role_name,role_description=role_description)
    with open(cleaned_chunks_data_path,'r',encoding='utf-8') as f: #导入干净数据
        cleaned_data = json.load(f)
    
    # 异步处理单个chunk的函数
    async def process_single_chunk(chunk, chunk_index):
        async with semaphore:  # 限制并发数量
            user_prompt = chunk
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}:[{chunk_index+1}/{len(cleaned_data)}] 原数据:\n{user_prompt[:100]}...")
            get_conversations_messages = [
                {"role": "system", "content": get_conversations_prompt},
                {"role": "user", "content": user_prompt}
            ]
            try:
                conversations_response = await client.chat.completions.create(
                    model = "deepseek-chat",
                    messages = get_conversations_messages,
                    response_format={
                        'type': 'json_object'
                    }
                )
                conversations_data=json.loads(conversations_response.choices[0].message.content)
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}:[{chunk_index+1}/{len(cleaned_data)}] AI生成成功")
                conversations_data["original_text"] = user_prompt
                return conversations_data
            except json.JSONDecodeError as e:
                print(f"[警告][{chunk_index+1}/{len(cleaned_data)}] 此回复格式有问题，跳过。错误信息：{e}")
                return None
            except Exception as e:
                print(f"[错误][{chunk_index+1}/{len(cleaned_data)}] 此回复出现其他问题，跳过。错误信息：{e}")
                return None
    
    # 创建所有异步任务
    print(f"开始并发处理{len(cleaned_data)}个文本块，最大并发数：{max_concurrent}")
    tasks = [process_single_chunk(chunk, i) for i, chunk in enumerate(cleaned_data)]
    
    # 并发执行所有任务
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # 过滤掉失败的结果
    formatted_data = [result for result in results if result is not None and not isinstance(result, Exception)]
    
    # 如果提供了task_id，更新进度状态
    if task_id:
        write_status(task_id, "processing", book_name, role_name, {
            "completed_chunks": len(formatted_data),
            "total_chunks": len(cleaned_data),
            "success_rate": f"{len(formatted_data)}/{len(cleaned_data)}"
        })
    
    with open(formatted_cleaned_data_save_path,'w',encoding='utf-8') as f:
        json.dump(formatted_data, f, ensure_ascii=False, indent=2)

def generate_conversations_data(book_name:str,role_name:str,cleaned_chunks_data_path:str,formatted_cleaned_data_save_path:str,api_key:str):#同步包装函数，保持原有接口兼容
    return asyncio.run(generate_conversations_data_async(book_name,role_name,cleaned_chunks_data_path,formatted_cleaned_data_save_path,api_key))

def write_status(task_id, status, book_name=None, role_name=None, additional_info=None): #保存任务状态供前端查询
    status_path = f"dataset_tasks_status/{task_id}.json"
    try:
        if os.path.exists(status_path):
            with open(status_path,'r',encoding='utf-8') as f:
                status_list = json.load(f)
        else:
            status_list = []
        
        # 构建状态记录
        status_record = {
            "status": status,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # 添加书名和角色名（如果提供）
        if book_name:
            status_record["book_name"] = book_name
        if role_name:
            status_record["role_name"] = role_name
        
        # 添加额外信息（如进度等）
        if additional_info:
            status_record.update(additional_info)
        
        status_list.append(status_record)
        
        #写回文件
        with open(status_path,'w',encoding='utf-8') as f:
            json.dump(status_list,f,ensure_ascii=False,indent=2)
    except Exception as e:
        print(f"写入任务状态时发生错误:{e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--book_name",type=str)
    parser.add_argument("--role_name",type=str)
    parser.add_argument("--cleaned_chunks_data_path",type=str)
    parser.add_argument("--formatted_cleaned_data_save_path",type=str)
    # parser.add_argument("--api_key",type=str)
    parser.add_argument("--task_id",type=str)
    parser.add_argument("--max_concurrent",type=int,default=100,help="最大并发数，默认5")
    args = parser.parse_args()
    # 获取数据块总数用于进度跟踪
    try:
        with open(args.cleaned_chunks_data_path,'r',encoding='utf-8') as f:
            chunks_data = json.load(f)
        total_chunks = len(chunks_data)
    except:
        total_chunks = 0
    
    # 开始任务，记录详细信息
    write_status(args.task_id, "running", args.book_name, args.role_name, {
        "total_chunks": total_chunks,
        "max_concurrent": args.max_concurrent,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S")
    })
    
    try:
        api_key = os.getenv('DEEPSEEK_API_KEY')
        # 使用异步版本
        start_time = time.time()
        asyncio.run(generate_conversations_data_async(args.book_name,args.role_name,args.cleaned_chunks_data_path,args.formatted_cleaned_data_save_path,api_key,args.max_concurrent,args.task_id))
        delete_empty_dic("output_text_data/formatted_cleaned_data.json",f"output_text_data/train_data/{args.task_id}.json")
        
        # 计算处理时间
        end_time = time.time()
        processing_time = round(end_time - start_time, 2)
        
        # 获取最终生成的数据量
        try:
            with open(f"output_text_data/train_data/{args.task_id}.json",'r',encoding='utf-8') as f:
                final_data = json.load(f)
            generated_conversations = len(final_data)
        except:
            generated_conversations = 0
        
        write_status(args.task_id, "success", args.book_name, args.role_name, {
            "processing_time_seconds": processing_time,
            "generated_conversations": generated_conversations,
            "success_rate": f"{generated_conversations}/{total_chunks}" if total_chunks > 0 else "0/0"
        })
        
    except Exception as e:
        write_status(args.task_id, f"failed:{str(e)}", args.book_name, args.role_name, {
            "error_details": str(e),
            "failed_at": time.strftime("%Y-%m-%d %H:%M:%S")
        })  #异常对象是一个python对象，不能直接写入json文件，得转成字符串格式

