from ...smp import *

def DynaMath_row_eval(result_file):
    """
    逐行评估 DynaMath 结果，返回每一行的正确/错误状态
    
    Args:
        result_file: 结果文件路径
    
    Returns:
        pd.DataFrame: 原始数据添加 'correct' 和 'extracted_answer' 列
    """
    data = load(result_file)
    lt = len(data)
    
    correct_list = []
    extracted_list = []
    
    for i in range(lt):
        item = data.iloc[i]

        if 'extracted' in item:
            extracted = item['extracted']
        else:
            raise ValueError("No column named 'extracted'")
        
        if 'correct' in item:
            correct = bool(item['correct'])
        else:
            raise ValueError("No column named 'correct'")
        
        correct_list.append(correct)
        extracted_list.append(extracted)
    
    data = data.copy()
    data['correct'] = correct_list
    data['extracted_answer'] = extracted_list
    
    return data