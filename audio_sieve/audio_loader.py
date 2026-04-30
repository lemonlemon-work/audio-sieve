"""
音频加载模块
负责音频文件的加载、播放和基本信息获取
"""

import numpy as np
import librosa
import soundfile as sf
import os


class AudioLoader:
    """音频加载器类"""
    
    def __init__(self, sr: int = 44100):
        """
        初始化音频加载器
        
        Args:
            sr: 采样率，默认44100Hz
        """
        self.sr = sr
        self.audio_data = None
        self.duration = 0.0
        self.file_path = None
        self.file_name = None
    
    def load(self, file_path: str) -> bool:
        """
        加载音频文件
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            是否加载成功
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"文件不存在: {file_path}")
            
            self.file_path = file_path
            self.file_name = os.path.basename(file_path)
            
            self.audio_data, self.sr = librosa.load(
                file_path, 
                sr=self.sr, 
                mono=True
            )
            self.duration = len(self.audio_data) / self.sr
            
            return True
            
        except Exception as e:
            print(f"加载音频失败: {e}")
            return False
    
    def get_audio_data(self) -> np.ndarray:
        """获取音频数据"""
        return self.audio_data
    
    def get_sample_rate(self) -> int:
        """获取采样率"""
        return self.sr
    
    def get_duration(self) -> float:
        """获取音频时长（秒）"""
        return self.duration
    
    def get_file_info(self) -> dict:
        """获取文件信息"""
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "sample_rate": self.sr,
            "duration": self.duration,
            "samples": len(self.audio_data) if self.audio_data is not None else 0
        }
    
    def save_audio(self, audio_data: np.ndarray, output_path: str, sr: int = None) -> bool:
        """
        保存音频到文件
        
        Args:
            audio_data: 音频数据
            output_path: 输出文件路径
            sr: 采样率，默认使用实例的采样率
            
        Returns:
            是否保存成功
        """
        try:
            if sr is None:
                sr = self.sr
            
            audio_data = librosa.util.normalize(audio_data)
            
            sf.write(output_path, audio_data, sr)
            return True
            
        except Exception as e:
            print(f"保存音频失败: {e}")
            return False
