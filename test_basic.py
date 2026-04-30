"""
Audio Sieve Basic Function Test Script
Verify modules can be imported and basic functionality
"""

import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports():
    """Test module imports"""
    print("=" * 50)
    print("Testing module imports...")
    print("=" * 50)
    
    try:
        from audio_sieve.audio_loader import AudioLoader
        print("[OK] AudioLoader imported successfully")
    except ImportError as e:
        print(f"[FAIL] AudioLoader import failed: {e}")
        return False
    
    try:
        from audio_sieve.separation import HPSSSeparator, VocalSeparator
        print("[OK] HPSSSeparator imported successfully")
        print("[OK] VocalSeparator imported successfully")
    except ImportError as e:
        print(f"[FAIL] Separation module import failed: {e}")
        return False
    
    try:
        from audio_sieve.rhythm import RhythmDetector, BeatInfo, RhythmInfo
        print("[OK] RhythmDetector imported successfully")
        print("[OK] BeatInfo, RhythmInfo dataclasses imported successfully")
    except ImportError as e:
        print(f"[FAIL] Rhythm module import failed: {e}")
        return False
    
    try:
        from audio_sieve import __version__, __author__
        print(f"[OK] Package metadata: version={__version__}, author={__author__}")
    except ImportError as e:
        print(f"[FAIL] Package metadata import failed: {e}")
        return False
    
    return True


def test_dependencies():
    """Test dependency libraries"""
    print("\n" + "=" * 50)
    print("Testing dependency libraries...")
    print("=" * 50)
    
    deps = {
        'numpy': 'Numerical computing',
        'librosa': 'Audio processing',
        'soundfile': 'Audio file I/O',
        'matplotlib': 'Visualization',
        'scipy': 'Scientific computing',
        'customtkinter': 'GUI framework'
    }
    
    all_ok = True
    for dep, desc in deps.items():
        try:
            __import__(dep)
            print(f"[OK] {dep} ({desc}) - installed")
        except ImportError:
            print(f"[FAIL] {dep} ({desc}) - not installed")
            all_ok = False
    
    if not all_ok:
        print("\nTip: Run the following command to install dependencies:")
        print("  pip install -r requirements.txt")
    
    return all_ok


def test_audio_loader():
    """Test AudioLoader basic functionality"""
    print("\n" + "=" * 50)
    print("Testing AudioLoader basic functionality...")
    print("=" * 50)
    
    try:
        from audio_sieve.audio_loader import AudioLoader
        
        loader = AudioLoader(sr=44100)
        print(f"[OK] AudioLoader instance created, sample rate: {loader.sr}")
        
        info = loader.get_file_info()
        print(f"[OK] get_file_info() is available")
        
        return True
    except Exception as e:
        print(f"[FAIL] AudioLoader test failed: {e}")
        return False


def test_separation():
    """Test separation module basic functionality"""
    print("\n" + "=" * 50)
    print("Testing separation module basic functionality...")
    print("=" * 50)
    
    try:
        from audio_sieve.separation import HPSSSeparator, VocalSeparator
        
        hpss = HPSSSeparator(n_fft=2048, hop_length=512)
        print(f"[OK] HPSSSeparator instance created")
        print(f"  - n_fft: {hpss.n_fft}")
        print(f"  - hop_length: {hpss.hop_length}")
        
        vocal = VocalSeparator(n_fft=2048)
        print(f"[OK] VocalSeparator instance created")
        print(f"  - Default vocal frequency range: {vocal.vocal_freq_min}-{vocal.vocal_freq_max} Hz")
        
        return True
    except Exception as e:
        print(f"[FAIL] Separation module test failed: {e}")
        return False


def test_rhythm_detector():
    """Test rhythm detector basic functionality"""
    print("\n" + "=" * 50)
    print("Testing rhythm detector basic functionality...")
    print("=" * 50)
    
    try:
        from audio_sieve.rhythm import RhythmDetector, BeatInfo, RhythmInfo
        
        detector = RhythmDetector(hop_length=512)
        print(f"[OK] RhythmDetector instance created")
        print(f"  - hop_length: {detector.hop_length}")
        
        beat = BeatInfo(
            time=1.0,
            frame=86,
            sample=44100,
            strength=0.85,
            beat_number=1,
            bar_number=1
        )
        print(f"[OK] BeatInfo dataclass available: time={beat.time}, beat_number={beat.beat_number}")
        
        return True
    except Exception as e:
        print(f"[FAIL] Rhythm detector test failed: {e}")
        return False


def show_usage():
    """Show usage instructions"""
    print("\n" + "=" * 50)
    print("Audio Sieve Usage Instructions")
    print("=" * 50)
    
    print("""
1. Start GUI interface:
   python main.py
   or
   python cli.py gui

2. Command line audio separation:
   python cli.py separate input.wav -o output_dir
   python cli.py separate input.wav -m hpss
   python cli.py separate input.wav -m vocal

3. Command line rhythm detection:
   python cli.py rhythm input.wav
   python cli.py rhythm input.wav -o output_dir --estimate-key

4. Parameter description:
   --n-fft: FFT window size, default 2048
   --kernel-size: HPSS filter kernel size, default 31
   --vocal-min/--vocal-max: Vocal frequency range, default 80-1100Hz
   --initial-bpm: Initial BPM estimate, default 120
   --beats-per-bar: Beats per bar, default 4
""")


def main():
    """Main test function"""
    print("\n" + "#" * 60)
    print("#           Audio Sieve - Audio Processing Tool")
    print("#" * 60)
    
    imports_ok = test_imports()
    deps_ok = test_dependencies()
    
    if imports_ok:
        test_audio_loader()
        test_separation()
        test_rhythm_detector()
    
    show_usage()
    
    print("\n" + "#" * 60)
    if imports_ok and deps_ok:
        print("# Tests passed! All modules are ready.")
    else:
        print("# Tests not fully passed, please check dependency installation.")
    print("#" * 60 + "\n")


if __name__ == "__main__":
    main()
