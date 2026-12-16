"""Điểm vào cho PyInstaller / chạy trực tiếp: python run_ip_analyzer.py"""
import multiprocessing

from ip_analyzer.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
