from ...smp import *
import re

def MMMU_Pro_row_eval(result_file):
    """
    逐行评估 ChartQA 结果
    返回 DataFrame，包含：
    - correct: 布尔值 (True/False)
    - extracted_answer: Judge 模型提取出的答案字符串
    """
    orig_output_file = re.sub(r'_cotpost.*\.xlsx$', '.xlsx', result_file)
    print(f"orig_output_file: {orig_output_file}")
    orig_data = load(orig_output_file)

    data = load(result_file)
    data = data.set_index('index')
    data = data.reindex(orig_data['index'])
    data = data.reset_index()
    lt = len(data)
    
    correct_list = []
    extracted_list = []
    
    for i in range(lt):
        item = data.iloc[i]
        correct = bool(item['hit'])
        extracted = str(item['prediction'])     
        correct_list.append(correct)
        extracted_list.append(extracted)

    data = data.copy()
    data['correct'] = correct_list
    data['extracted_answer'] = extracted_list
    
    return data