from ...smp import *
import re

def build_chartqa_judge_prompt(line):
    question = line['question']
    gt = str(line['answer'])
    prediction = str(line['prediction'])

    prompt = (
        "You are an objective judge evaluating a VQA model's performance on ChartQA.\n"
        "Your task is to analyze the Model Prediction, extract the key answer, and then determine if it matches the Ground Truth.\n\n"
        f"Question: {question}\n"
        f"Ground Truth: {gt}\n"
        f"Model Prediction: {prediction}\n\n"
        "Evaluation Criteria:\n"
        "1. Ignore minor formatting differences (e.g., '10%' vs '0.1', '$100' vs '100').\n"
        "2. Ignore case sensitivity and extra punctuation.\n"
        "Response Format:\n"
        "1. First, extract the final answer from the Model Prediction and enclose it in <answer>...</answer> tags. If the prediction is wrong or irrelevant, extract what the model thought the answer was.\n"
        "2. Then, compare your extracted answer with the Ground Truth. Output <judge>1</judge> for Match or <judge>0</judge> for Mismatch.\n\n"
        "Output Example:\n"
        "<answer>42.5</answer>\n"
        "<judge>1</judge>"
    )
    return prompt

def ChartQA_auxeval(model, line):
    prompt = build_chartqa_judge_prompt(line)
    log = ''
    retry = 5
    
    for i in range(retry):
        res = model.generate(prompt, temperature=0)
        
        # 1. 解析 Judge (0 或 1)
        judge_match = re.search(r'<judge>(0|1)</judge>', res)
        
        # 2. 解析 Answer (提取中间的内容)
        # re.DOTALL 允许 . 匹配换行符，防止答案跨行提取失败
        extract_match = re.search(r'<answer>(.*?)</answer>', res, re.DOTALL)
        
        if judge_match:
            score = int(judge_match.group(1))
            extracted_ans = extract_match.group(1).strip() if extract_match else ""
            
            log += f'Succeed: {res}'
            
            # 返回字典：包含分数、提取出的答案、以及原始日志
            return dict(log=log, res=score, extract=extracted_ans)
        else:
            log += f'Try {i}: output is "{res}", failed to parse <judge> tag.\n'
    
    log += 'All retries failed to produce valid tags.\n'
    # 失败时 extract 为空字符串，res 为 0
    return dict(log=log, res=0, extract="")

def ChartQA_acc(result_file):
    data = load(result_file)
    # data['res'] 里现在存的是 0 或 1
    
    # 简单的准确率计算
    total = len(data)
    correct = sum(data['res'])
    acc = (correct / total) * 100 if total > 0 else 0
    
    # 创建结果 DataFrame
    res = pd.DataFrame({
        'Subject': ['ChartQA_TEST'],
        'tot': [total],
        'correct': [correct],
        'acc': [acc]
    })
    
    return res

def ChartQA_row_eval(result_file):
    """
    逐行评估 ChartQA 结果
    返回 DataFrame，包含：
    - correct: 布尔值 (True/False)
    - extracted_answer: Judge 模型提取出的答案字符串
    """
    data = load(result_file)
    lt = len(data)
    
    correct_list = []
    extracted_list = []
    
    for i in range(lt):
        item = data.iloc[i]
        
        # 处理正确性
        if 'res' in item:
            # 兼容 res 是 0/1 整数 或 '0'/'1' 字符串的情况
            res_val = item['res']
            try:
                correct = bool(int(res_val))
            except:
                correct = False
        else:
            correct = False
        
        # 处理提取出的答案
        if 'extract' in item and pd.notna(item['extract']):
            extracted = str(item['extract'])
        else:
            # 兼容旧文件没有 extract 列的情况
            extracted = None
        
        correct_list.append(correct)
        extracted_list.append(extracted)
    
    # 此时 data 应该包含原始的所有列 (question, answer, prediction 等)
    # 我们只追加我们计算出的列
    data = data.copy()
    data['correct'] = correct_list
    data['extracted_answer'] = extracted_list
    
    return data