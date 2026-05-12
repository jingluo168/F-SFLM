import os
import numpy as np
import tenseal as ts
import torch
import scipy.fftpack as spfft
import math
import copy
from  ckks import ckks_dec,ckks_enc
import pickle
import time
# 二维离散余弦变换
def dct_2d(x):
    return torch.tensor(spfft.dct(spfft.dct(x.numpy().T, norm='ortho').T, norm='ortho'))

# 二维逆离散余弦变换
def idct_2d(x):
    return torch.tensor(spfft.idct(spfft.idct(x.numpy().T, norm='ortho').T, norm='ortho'))

# 定义 GradientCompressor 类，用于梯度的压缩、解压缩等操作
class GradientCompressor:
    def __init__(self, shape=(2, 4), r=1):
        self.gradient_shape = shape
        self.gradient_size = np.prod(shape)
        self.r = r
        self.compressed_gradient = None
        self.original_size = None
        self.compressed_size = None

    def compress(self, gradient):
        self.original_size = gradient.numel()
        dct_gradient = dct_2d(gradient)
        num_elements = math.ceil(self.gradient_size * self.r)
        self.compressed_gradient = dct_gradient.view(-1)[:num_elements]
        self.compressed_size = self.compressed_gradient.numel()
        return self.compressed_gradient

    def decompress(self):
        temp = torch.zeros(self.gradient_shape, dtype=torch.float64)
        temp.view(-1)[:self.compressed_size] = self.compressed_gradient.view(-1)
        return idct_2d(temp)


def ckks_init(data_dir):
    """
    Initialize and write context in CKKS encryption mode.

    Args:
        data_dir (`str`):
            Directory for data to store.

    Returns:
        None.[60, 40, 40, 60]
    """
    ckks_ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=32768,coeff_mod_bit_sizes=[60, 40, 40, 60])
    ckks_ctx.global_scale = (2 ** 40)
    ckks_ctx.generate_galois_keys()
    ckks_ctx.generate_relin_keys()
    params = ckks_ctx.serialize(save_secret_key=True)
    ckks_file = os.path.join(data_dir, 'context_params')
    with open(ckks_file, "wb") as f:
        f.write(params)


# 读取上下文参数
def read_context(data_dir):
    ckks_file = os.path.join(data_dir, 'context_params')
    with open(ckks_file, "rb") as f:
        params = f.read()
    return ts.context_from(params)



#### 转换为列表，压缩，加密
def params_tolist_enc(params_dict, ckks_ctx, r=1):
    encrypted_pararms_list = []
    compressors = {}
    for idx, single_params_dict in enumerate(params_dict):
        encrypted_params_dict = {}
        for key in single_params_dict.keys():
            params_array = torch.tensor(single_params_dict[key])
            compressor = GradientCompressor(shape=params_array.shape, r=r)
            compressed_params = compressor.compress(params_array)
            encrypted_params = ckks_enc(compressed_params, ckks_ctx,isBatch=True,batch_size=4096)
            encrypted_params_dict[key] = encrypted_params
            if idx == 0:
                compressors[key] = compressor
        encrypted_pararms_list.append(encrypted_params_dict)
    return encrypted_pararms_list, compressors


#### 解密，解压缩并恢复原始形状
def params_dec_tomodel(params_dict, ckks_ctx, compressors):
    decrypted_params_dict = {}
    sk = ckks_ctx.secret_key()
    for key, encrypted_data in params_dict.items():
        decrypted_flat=[]
        for block in encrypted_data:
            cipher = ts.CKKSVector.load(ckks_ctx, block).decrypt(sk)
            decrypted_flat.extend(cipher)
        compressor = compressors[key]
        compressor.compressed_gradient = torch.tensor(decrypted_flat)
        decompressed_params = compressor.decompress()
        decrypted_params_dict[key] = decompressed_params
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
    client_num = len(w)
    reciprocal = 1.0 / client_num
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
    ckks_ctx = read_context('data_dir/')
    torch.set_printoptions(precision=8)
    # w = [
    #     {
    #       "transformer.h.0.attn.lora_A":np.random.random((54,2048)),
    #         "transformer.h.0.attn.lora_B": np.random.random((4096, 34)),
    #     },
    #     {
    #     "transformer.h.0.attn.lora_A":np.random.random((54,2048)),
    #         "transformer.h.0.attn.lora_B": np.random.random((4096, 34)),
    #     },
    #     {
    #     "transformer.h.0.attn.lora_A":np.random.random((54,2048)),
    #         "transformer.h.0.attn.lora_B": np.random.random((4096, 34)),
    #     },
        
    # ]
    w = [
        {
          "transformer.h.0.attn.lora_A":[[0.1,0.2,0.3,0.4],[0.3,0.4,0.5,0.6]],
            "transformer.h.0.attn.lora_B":[[0.2,0.3,0.4,0.5],[0.3,0.4,0.5,0.6]] ,
        },
        {
         "transformer.h.0.attn.lora_A":[[0.2,0.3,0.4,0.5],[0.4,0.5,0.6,0.7]],
            "transformer.h.0.attn.lora_B":[[0.2,0.3,0.4,0.5],[0.3,0.4,0.5,0.6]] ,
        },
        {
         "transformer.h.0.attn.lora_A":[[0.3,0.4,0.5,0.6],[0.5,0.6,0.7,0.8]],
            "transformer.h.0.attn.lora_B":[[0.2,0.3,0.4,0.5],[0.3,0.4,0.5,0.6]] ,
        },
        
    ]
    ###测量明文尺寸：
    # total_size = 0
    # for dictionary in w:
    #     for key in dictionary:
    #         array = dictionary[key]
    #         total_size += array.size
    # kb=total_size/1024
    # mb=kb/1024
    # print('明文尺寸：',mb,'MB')
    # if kb >= 1024:
    #     mb=kb/1024
    #     print("明文尺寸：",mb,"MB")
    #     if mb >= 1024:
    #         gb=mb/1024
    #         print("明文尺寸：",gb,"GB")
    #     else:
    #         print("明文尺寸：",mb,"MB")
    # else:
    #     print("明文尺寸：",kb,"KB")
    ## 压缩并加密
    start_time = time.time()
    encrypted_params_list, compressors = params_tolist_enc(w, ckks_ctx)
    end_time = time.time()
    print("压缩+加密时间：",end_time-start_time)
    size_ciphe=pickle.dumps(encrypted_params_list)
    size_ciphe=len(size_ciphe)
    kb=size_ciphe/1024
    if kb >= 1024:
        mb=kb/1024
        print("加密后的尺寸：",mb,"MB")
        if mb >= 1024:
            gb=mb/1024
            print("加密后的尺寸：",gb,"GB")
        else:
            print("加密后的尺寸：",mb,"MB")
    else:
        print("加密后的尺寸：",kb,"KB")
    
    # print("加密后的尺寸：",size_ciphe)
    ## 聚合
    w_avg = ckks_aggregate(encrypted_params_list, ckks_ctx)
    print(w_avg)
    ### 解密和解压缩
    start_time = time.time()
    decrypted_dicts = params_dec_tomodel(w_avg, ckks_ctx, compressors)
    end = time.time()
    print("解密+解压缩时间：",end-start_time)
    # print(decrypted_dicts)
    print(decrypted_dicts)
    
    
    
    
    
    # {
    #         "transformer.h.0.attn.lora_A":np.random.random((57,2048)),
    #         "transformer.h.0.attn.lora_B": np.random.random((4096, 32)),
    #     },