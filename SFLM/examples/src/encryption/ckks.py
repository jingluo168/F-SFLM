from utils import log_utils
# from federatedml.secureprotol.encrypt import Encrypt
from encrypt import Encrypt
import tenseal as ts
import numpy as np
from functools import reduce
import torch.nn.functional as F
import time
LOGGER = log_utils.getLogger()
import os

class CKKSCipher(Encrypt):
    def __init__(self, poly_modulus_degree=8192,
                 coeff_mod_bit_sizes=None,
                 global_scale=2**40):
        super(CKKSCipher, self).__init__()
        self.context = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
        self.context.global_scale=2**40
        # self.poly_modulus_degree = poly_modulus_degree
        # if coeff_mod_bit_sizes:
        #     self.coeff_mod_bit_sizes = coeff_mod_bit_sizes
        # else:
        #     self.coeff_mod_bit_sizes = []  # should be this since we do no do any multiplication
        # self.global_scale = global_scale

        # self.context = ts.context(
        #     scheme=ts.SCHEME_TYPE.CKKS,
        #     poly_modulus_degree=self.poly_modulus_degree,
        #     coeff_mod_bit_sizes=self.coeff_mod_bit_sizes,
        #     encryption_type=ts.ENCRYPTION_TYPE.SYMMETRIC
        # )
        # self.context.generate_galois_keys()
        # self.context.global_scale = self.global_scale

    def from_bytes(self, arr):
        if isinstance(arr, list):
            ret = []
            for e in arr:
                ret.append(self.from_bytes(e))
            return ret
        else:
            c = ts.CKKSVector.load(self.context, arr)
            return c

    def to_bytes(self, arr):
        if isinstance(arr, list):
            ret = []
            for e in arr:
                ret.append(self.to_bytes(e))
            return ret
        else:
            return arr.serialize()

    def encrypt(self, value):
        # value should be a 1-d np.array
        return ts.ckks_vector(self.context, value).serialize()

    def sum(self, arr):
        loaded = [ts.CKKSVector.load(self.context, e) for e in arr]
        res = reduce(lambda x, y: x + y, loaded)
        return res.serialize()

    def decrypt(self, value):
        return np.array(ts.CKKSVector.load(self.context, value).decrypt())

    def encrypt_no_batch(self, value):
         return [ts.ckks_vector(self.context, [i]).serialize() for i in value]

    def sum_no_batch(self, arr):
        l = len(arr[0])
        result = []
        for i in range(l):
            scalars = [ts.CKKSVector.load(self.context, e[i]) for e in arr]
            result.append(reduce(lambda x, y: x + y, scalars).serialize())
        return result

    def decrypt_no_batch(self, value):
        return np.array([ts.CKKSVector.load(self.context, i).decrypt() for i in value])

    def set_context(self, bytes):
        context = ts.Context.load(bytes)
        self.context = context

    def get_context(self, save_secret_key=False):
        return self.context.serialize(save_secret_key=save_secret_key,
                                      save_galois_keys=False,
                                      save_relin_keys=False)
#############
def ckks_enc(plain_list,ckks_ctx,isBatch,batch_size):
    orgin_len = len(plain_list)
    batch_num = int(np.ceil(len(plain_list) / batch_size))
    # print(len(plain_list))
    if isBatch:
        # padding
        if len(plain_list) %  batch_num != 0:
            padding_num = batch_num * batch_size - len(plain_list)
            # plain_list=F.pad(plain_list, (0,padding_num), "constant", 0)
        cipher_list = []
        for i in range(batch_num):
            cipher = ts.ckks_vector(ckks_ctx, plain_list[i * batch_size : (i + 1) * batch_size])
            cipher_list.append(cipher.serialize())
        return cipher_list
    else:
        cipher = [ts.ckks_vector(ckks_ctx, [i]).serialize() for i in plain_list]
        return cipher
    
###解密
def ckks_dec(cipher_list, ckks_ctx, sk, isBatch=True, sum_masks=[], batch_size=0):
    if isBatch:
        plain_list = []
        for idx,cipher_data in enumerate(cipher_list):
            if cipher_data == 0:
                zero_pad = [0] * batch_size
                plain_list.extend(zero_pad) 
            else:
                plain=ts.CKKSVector.load(ckks_ctx, cipher_data).decrypt(sk)
                if sum_masks and idx < len(sum_masks):
                    plain = np.array(plain/sum_masks[idx])
                plain_list.extend(plain)
    return plain_list
    


if __name__ == "__main__":
    # 初始化
    ckks = CKKSCipher(8192,None, 2 ** 40)
    # 加密测试
    start_time=time.time()
    data1 = [1.13137085e+00,-3.15432203e-01,1.11022302e-16, -2.24170765e-02]
    ct = ckks.encrypt(data1)
    print(ct)
    
    # data2 = [0.11, 0.32, 0.33,0.86,0.12,0.54,0.23,0.45,0.11, 0.32, 0.33,0.86]
    # ct1 = ckks.encrypt(data2)
    # print(ct1)
    # end_time=time.time()
    # print("加密时间：",end_time-start_time)
    # 聚合测试
#     start_agg_time=time.time()
#     ct_list = [ct, ct1]  # 模拟两个客户端
#     sum_ct = ckks.sum(ct_list)
#     end_agg_time=time.time()
#     print("聚合时间：",end_agg_time-start_agg_time)
#     # 解密验证
    # start_de_time=time.time()
    decrypted = ckks.decrypt(ct)
    # print(decrypted)
    # end_de_time=time.time()
    # print("解密时间：",end_de_time-start_de_time)
    print(f"{decrypted[1]}, {decrypted[2]}, {decrypted[3]}")  # 应输出[2,4,6]
