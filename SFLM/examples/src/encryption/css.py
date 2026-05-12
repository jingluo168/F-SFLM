import numpy as np
import math
import torch
import scipy.fftpack as spfft

# 二维离散余弦变换
def dct_2d(x):
    return torch.tensor(spfft.dct(spfft.dct(x.numpy().T, norm='ortho').T, norm='ortho'))

# 二维逆离散余弦变换
def idct_2d(x):
    return torch.tensor(spfft.idct(spfft.idct(x.numpy().T, norm='ortho').T, norm='ortho'))

# 定义 GradientCompressor 类，用于梯度的压缩、解压缩等操作
class GradientCompressor:
    def __init__(self, shape=(2, 8), r=0.6):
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

if __name__ == "__main__":
    # 设置打印精度为 8 位小数
    torch.set_printoptions(precision=8)

    gradient = torch.tensor([[0.1,0.2,0.3,0.4],[0.4,0.5,0.6,0.7]],dtype=torch.float64)
    compressor = GradientCompressor(shape=gradient.shape, r=0.6)
    compressed_gradient = compressor.compress(gradient)
    print("压缩后的梯度:", compressed_gradient)
    decompressed_gradient = compressor.decompress()
    print("解压缩后的梯度:", decompressed_gradient)