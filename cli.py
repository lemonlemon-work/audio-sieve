"""
Audio Sieve - 音频处理工具
命令行入口
"""

import argparse
import os
import sys

from audio_sieve.audio_loader import AudioLoader
from audio_sieve.separation import HPSSSeparator, VocalSeparator
from audio_sieve.rhythm import RhythmDetector


def run_separation(args):
    """执行音频分离命令"""
    if not os.path.exists(args.input):
        print(f"错误: 文件不存在 - {args.input}")
        sys.exit(1)
    
    print(f"加载音频: {args.input}")
    loader = AudioLoader()
    if not loader.load(args.input):
        print("错误: 无法加载音频文件")
        sys.exit(1)
    
    audio_data = loader.get_audio_data()
    sr = loader.get_sample_rate()
    
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    output_dir = args.output if args.output else os.path.dirname(args.input)
    
    if args.method == 'hpss' or args.method == 'all':
        print("\n执行 HPSS 分离...")
        separator = HPSSSeparator(n_fft=args.n_fft)
        result = separator.separate(
            audio_data, 
            sr, 
            kernel_size=args.kernel_size
        )
        
        harmonic_path = os.path.join(output_dir, f"{base_name}_harmonic.wav")
        percussive_path = os.path.join(output_dir, f"{base_name}_percussive.wav")
        
        loader.save_audio(result['harmonic'], harmonic_path, sr)
        loader.save_audio(result['percussive'], percussive_path, sr)
        
        print(f"  已保存: {harmonic_path}")
        print(f"  已保存: {percussive_path}")
        
        metrics = separator.get_separation_metrics()
        print(f"  分离质量 - 谐波占比: {metrics['harmonic_ratio']:.1%}, 打击乐占比: {metrics['percussive_ratio']:.1%}")
    
    if args.method == 'vocal' or args.method == 'all':
        print("\n执行 人声分离...")
        separator = VocalSeparator(n_fft=args.n_fft)
        
        if args.use_hpss:
            result = separator.separate_with_hpss(audio_data, sr)
        else:
            result = separator.separate(
                audio_data, 
                sr,
                freq_min=args.vocal_min,
                freq_max=args.vocal_max
            )
        
        vocals_path = os.path.join(output_dir, f"{base_name}_vocals.wav")
        accompaniment_path = os.path.join(output_dir, f"{base_name}_accompaniment.wav")
        
        loader.save_audio(result['vocals'], vocals_path, sr)
        loader.save_audio(result['accompaniment'], accompaniment_path, sr)
        
        print(f"  已保存: {vocals_path}")
        print(f"  已保存: {accompaniment_path}")
    
    print("\n分离完成!")


def run_rhythm(args):
    """执行节奏检测命令"""
    if not os.path.exists(args.input):
        print(f"错误: 文件不存在 - {args.input}")
        sys.exit(1)
    
    print(f"加载音频: {args.input}")
    loader = AudioLoader()
    if not loader.load(args.input):
        print("错误: 无法加载音频文件")
        sys.exit(1)
    
    audio_data = loader.get_audio_data()
    sr = loader.get_sample_rate()
    
    print("\n检测节奏...")
    detector = RhythmDetector()
    rhythm_info = detector.detect(
        audio_data, 
        sr,
        time_signature=(args.beats_per_bar, 4),
        start_bpm=args.initial_bpm
    )
    
    print(f"\n{'='*50}")
    print("节奏检测结果")
    print(f"{'='*50}")
    print(f"速度 (Tempo): {rhythm_info.tempo:.1f} BPM")
    print(f"拍号: {rhythm_info.time_signature[0]}/{rhythm_info.time_signature[1]}")
    print(f"总节拍数: {len(rhythm_info.beats)}")
    print(f"起始点数: {len(rhythm_info.onsets)}")
    print(f"音频时长: {rhythm_info.duration:.2f} 秒")
    
    if args.estimate_key:
        print("\n估计调式...")
        key_note, mode = detector.estimate_key(audio_data, sr)
        print(f"估计调性: {key_note} {'大调' if mode == 'major' else '小调'}")
    
    if args.output:
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        output_path = os.path.join(args.output, f"{base_name}_rhythm.txt")
        
        print(f"\n保存节奏标注到: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("Audio Sieve - 节奏标注报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"文件: {os.path.basename(args.input)}\n")
            f.write(f"时长: {rhythm_info.duration:.2f} 秒\n")
            f.write(f"速度: {rhythm_info.tempo:.1f} BPM\n")
            f.write(f"拍号: {rhythm_info.time_signature[0]}/{rhythm_info.time_signature[1]}\n")
            f.write(f"总节拍数: {len(rhythm_info.beats)}\n")
            f.write(f"起始点数: {len(rhythm_info.onsets)}\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("节拍详情\n")
            f.write("-" * 60 + "\n")
            f.write(f"{'序号':<6} {'时间(秒)':<12} {'小节':<8} {'节拍':<8} {'强度':<10}\n")
            f.write("-" * 60 + "\n")
            
            for i, beat in enumerate(rhythm_info.beats):
                f.write(f"{i+1:<6} {beat.time:<12.3f} {beat.bar_number:<8} "
                       f"{beat.beat_number:<8} {beat.strength:<10.3f}\n")
        
        print(f"已保存: {output_path}")
    
    print(f"\n{'='*50}")


def run_gui(args):
    """启动GUI界面"""
    from main import main as gui_main
    print("启动 Audio Sieve GUI...")
    gui_main()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='Audio Sieve - 音频处理工具\n'
                   '支持音频分离和节奏检测',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    gui_parser = subparsers.add_parser('gui', help='启动图形界面')
    
    separate_parser = subparsers.add_parser('separate', help='执行音频分离')
    separate_parser.add_argument('input', help='输入音频文件路径')
    separate_parser.add_argument('-o', '--output', help='输出目录（默认为输入文件所在目录）')
    separate_parser.add_argument('-m', '--method', choices=['hpss', 'vocal', 'all'], 
                                default='all', help='分离方法（默认: all）')
    separate_parser.add_argument('--n-fft', type=int, default=2048, help='FFT窗口大小（默认: 2048）')
    separate_parser.add_argument('--kernel-size', type=int, default=31, help='HPSS中值滤波核大小（默认: 31）')
    separate_parser.add_argument('--vocal-min', type=int, default=80, help='人声最小频率Hz（默认: 80）')
    separate_parser.add_argument('--vocal-max', type=int, default=1100, help='人声最大频率Hz（默认: 1100）')
    separate_parser.add_argument('--no-hpss', dest='use_hpss', action='store_false',
                                help='人声分离不结合HPSS')
    separate_parser.set_defaults(use_hpss=True)
    
    rhythm_parser = subparsers.add_parser('rhythm', help='执行节奏检测')
    rhythm_parser.add_argument('input', help='输入音频文件路径')
    rhythm_parser.add_argument('-o', '--output', help='输出目录（保存节奏标注文件）')
    rhythm_parser.add_argument('--initial-bpm', type=float, default=120.0, 
                              help='初始BPM估计值（默认: 120）')
    rhythm_parser.add_argument('--beats-per-bar', type=int, default=4,
                              help='每小节拍数（默认: 4）')
    rhythm_parser.add_argument('--estimate-key', action='store_true',
                              help='估计调式（大调/小调）')
    
    args = parser.parse_args()
    
    if args.command is None or args.command == 'gui':
        run_gui(args)
    elif args.command == 'separate':
        run_separation(args)
    elif args.command == 'rhythm':
        run_rhythm(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
