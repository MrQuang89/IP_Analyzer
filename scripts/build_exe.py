"""Đóng gói phần mềm độc lập bằng PyInstaller:  python scripts/build_exe.py
Kết quả: dist/IP_Analyzer/ (Windows: IP_Analyzer.exe). Đã kèm thư mục data/ và docs/."""
import os
import subprocess
import sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(root)
sep = ";" if os.name == "nt" else ":"
excl = ["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQml", "PySide6.QtQuick",
        "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtSql", "PySide6.QtNetwork", "tkinter"]
cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
       "--name", "IP_Analyzer", "--add-data", f"data{sep}data", "--add-data", f"docs{sep}docs"]
for m in excl:
    cmd += ["--exclude-module", m]
cmd.append("run_ip_analyzer.py")
print(" ".join(cmd))
sys.exit(subprocess.call(cmd))
