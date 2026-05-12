import os
import numpy as np
from utils import log_utils
import logging
import tenseal as ts
from ckks import ckks_enc,ckks_dec
import time
import numpy as np
import torch
from collections import OrderedDict
import copy
from functools import reduce
from css import GradientCompressor

def ckks_init(data_dir):
    """
    Initialize and write context in CKKS encryption mode.

    Args:
        data_dir (`str`):
            Directory for data to store.

    Returns:
        None.
    """  
    ckks_ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
    ckks_ctx.global_scale=2**40  
    ckks_ctx.generate_galois_keys()
    params = ckks_ctx.serialize(save_secret_key=True)
    ckks_file = os.path.join(data_dir +'context_params')
    with open(ckks_file, "wb") as f:
        f.write(params)

# 读取上下文参数
def read_context(data_dir):
    ckks_file = os.path.join('data_dir/', 'context_params')
    with open(ckks_file, "rb") as f:
        params = f.read()
    return ts.context_from(params)

def enc_params(params_list):
    ckks_file = os.path.join('data_dir/' , 'context_params')
    with open(ckks_file, "rb") as f:
        params = f.read()
    ckks_ctx = ts.context_from(params) 
    return ckks_enc(params_list,ckks_ctx,isBatch=True,batch_size=10)
        
# Decrypt all parameters of a client
def dec_params(cipher_list):
    ckks_file = os.path.join('data_dir/' , 'context_params')
    with open(ckks_file, "rb") as f:
        params = f.read()
    ckks_ctx = ts.context_from(params) 
    sk = ckks_ctx.secret_key()
    return ckks_dec(cipher_list,ckks_ctx,sk,isBatch=True,sum_masks = [],batch_size=4096)

#### 转换为列表，加密，记录参数形状
def params_tolist_enc(params_dict,ckks_ctx):
    """
    Model parameters converted to list

    Args:
        model:
            Model to be converted.
    Returns:
        params_list
            The converted parameter list.
        params_num
            The amount of parameters for each layer.
        layer_shape
            Shape of each layer.
            
    # model.to('cpu')
    # ckks_file = os.path.join('data_dir/' , 'context_params')
    # with open(ckks_file, "rb") as f:
    #     params = f.read()
    # ckks_ctx = ts.context_from(params)
    """ 
    encrypted_pararms_list = []
    layer_shape = {}
    params_num = {}
    for idx,params_dict in enumerate(params_dict):
        encrypted_params_dict = {}
        for key in params_dict.keys():
            params_array=(params_dict[key])
            if idx == 0:
                layer_shape[key] = params_array.shape
            params_num[key] = int(np.prod(layer_shape[key]))
            ###encryption operation###
            flat_params = params_array.flatten()
            #################################################################################
            encrypted_params = ckks_enc(flat_params,ckks_ctx,isBatch=True,batch_size=4096)
            encrypted_params_dict[key] = encrypted_params
        encrypted_pararms_list.append(encrypted_params_dict)
    return encrypted_pararms_list, params_num, layer_shape

#### 解密并恢复原始形状
def params_dec_tomodel(params_list, layer_shape,ckks_ctx):
    """
    Recovers the original shape of the parameters from the list.

    Args:
        params_list (list of dict):
            List of dictionaries, each containing the converted parameter list for a layer.
        layer_shape (dict):
            Shape of each layer.
    
    Returns:
        recovered_params (list of dict):
            List of dictionaries, each containing the parameters reshaped to their original shape.
    # model.to('cpu')
    # ckks_file = os.path.join('data_dir/' , 'context_params')
    # with open(ckks_file, "rb") as f:
    #     params = f.read()
    # ckks_ctx = ts.context_from(params)
    """
    sk = ckks_ctx.secret_key()
    ###########
    ######解密并恢复原始形状
    decrypted_params_dict = {}
    for key ,encrypt_data in params_list.items():
        decrypted_flat=[]
        for block in encrypt_data:
            block = ts.CKKSVector.load(ckks_ctx, block).decrypt(sk)
            decrypted_flat.extend(block)
        reshaped_params = torch.tensor(decrypted_flat).reshape(layer_shape[key])
        decrypted_params_dict[key] = reshaped_params
    return decrypted_params_dict

#########同态聚合
def ckks_aggregate(w, ckks_ctx):
    '''
    # 加载CKKS上下文
    # ckks_file = os.path.join('data_dir/', 'context_params')
    # with open(ckks_file, "rb") as f:
    #     params = f.read()
    # ckks_ctx = ts.context_from(params)  
    '''
    # 深拷贝第一个客户端的参数字典
    w_avg = copy.deepcopy(w[0])
    # 遍历所有参数键
    for key in w_avg.keys():
        aggregated_blocks = []
        for i in range(len(w_avg[key])):
        # 使用第一个客户端的加密参数创建CKKSVector对象
            block = ts.CKKSVector.load(ckks_ctx, w_avg[key][i])
        # 遍历后续客户端，累加同态加密参数
            for j in range(1, len(w)):
                client_block = ts.CKKSVector.load(ckks_ctx, w[j][key][i])
                block += client_block
            block *= (1.0 / len(w))
            aggregated_blocks.append(block.serialize())
    # 将聚合后的密文序列化为字节流（便于传输或存储）
        w_avg[key] = aggregated_blocks
    return w_avg

if __name__ == '__main__':
    ckks_init('data_dir/')
    ckks_ctx=read_context('data_dir/')
    w=[
        {
            "transformer.h.0.attn.lora_A":np.random.rand(2, 2),
            "transformer.h.0.attn.lora_B":np.random.rand(2, 2),
            # "transformer.h.1.attn.lora_A":[[0.01,0.02,0.3,0.4,0.5,0.8,0.9,0.6],[0.01,0.2,0.3,0.4,0.5,0.8,0.9,0.6,]],
            # "transformer.h.1.attn.lora_B":[[0.01,0.02,0.3,0.4,0.5,0.8,0.9,0.6],[0.01,0.2,0.3,0.4,0.5,0.8,0.9,0.6,]],
        },
       {
           "transformer.h.0.attn.lora_A":np.random.rand(2, 2),
            "transformer.h.0.attn.lora_B":np.random.rand(2, 2),
            # "transformer.h.1.attn.lora_A":[[0.01,0.02,0.3,0.4,0.5,0.8,0.9,0.6],[0.01,0.2,0.3,0.4,0.5,0.8,0.9,0.6,]],
            # "transformer.h.1.attn.lora_B":[[0.01,0.02,0.3,0.4,0.5,0.8,0.9,0.6],[0.01,0.2,0.3,0.4,0.5,0.8,0.9,0.6,]],
        }
       ]
   
    
    ## 加密  
    encrypted_params_list, params_num,layer_shape=params_tolist_enc(w, ckks_ctx)
    # print("加密后的参数：",encrypted_params_list)
    # print('加密时间：', end_time - start_time)
    
    ##聚合
    
    w_avg=ckks_aggregate(encrypted_params_list,ckks_ctx)
   
    ### 解密
    decrypted_dicts=params_dec_tomodel(w_avg,layer_shape,ckks_ctx)
    print((decrypted_dicts))
                                                                    
                                                                                                 

    
    

   
    