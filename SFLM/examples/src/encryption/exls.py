import pandas as pd
import re

file_path = './gpt2sm-dp2.xlsx'  # 请替换为你的文件路径
df = pd.read_excel(file_path)
# 读取Excel文件
# file_path = './gpt8md.xlsx'  # 请替换为你的文件路径
# df = pd.read_excel(file_path)

# 定义一个函数来提取ppl值
# def extract_ppl(text):
#     match = re.search(r'ppl (\d+\.\d+)', text)
#     if match:
#         return float(match.group(1))
#     return None

# # 假设数据在名为'Log'的列中
# df['ppl'] = df['Log'].apply(extract_ppl)

# # 过滤掉NaN值
# valid_ppl_values = df['ppl'].dropna()

# # 输出所有ppl值
# for value in valid_ppl_values:
#     print(value)


# import pandas as pd
# import re


# 读取Excel文件
# file_path = './gpt2smc2s.xlsx'  # 请替换为你的文件路径
# df = pd.read_excel(file_path)


# # 定义一个函数来提取avg loss值
def extract_avg_loss(text):
    match = re.search(r'avg loss\s+(\d+\.\d+)', text)
    if match:
        return float(match.group(1))
    return None


# 从Log列中提取avg loss值，并创建新列avg loss
df['avg loss'] = df['Log'].apply(extract_avg_loss)

# 输出avg loss列的值，不包含行号
avg_loss_values = df['avg loss'].dropna().tolist()
for value in avg_loss_values:
    print(value)




# {
#             "transformer.h.0.attn.lora_A":np.random.random((2,1024)),
#             "transformer.h.0.attn.lora_B": np.random.random((2048, 1)),
#         },
#         {
#             "transformer.h.0.attn.lora_A": np.random.random((2,1024)),
#             "transformer.h.0.attn.lora_B": np.random.random((2048 ,1)),
#         },
#         {
#             "transformer.h.0.attn.lora_A": np.random.random((8,1024)),
#             "transformer.h.0.attn.lora_B": np.random.random((2048 ,4)),
#         },