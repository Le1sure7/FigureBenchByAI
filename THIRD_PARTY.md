# 第三方组件

附带的 LGPL-3.0.txt、GPL-3.0.txt 为第三方组件许可参考文本，不指定本应用源代码的许可。Qt 动态库版本与 PySide6 Essentials 锁定版本相同，可从 [Qt 历史版本](https://download.qt.io/archive/qt/) 获取对应源码。请保留随附的版权、许可声明及替换动态库的能力。

- 主体显著性网络来自 Xuebin Qin 等的 [U²-Net](https://github.com/xuebinqin/U-2-Net)，上游项目提供 Apache-2.0 许可文本，见 [模型目录](models/LICENSE-U2Net.txt)。原始 ONNX 文件来自 [rembg 发布资产](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx)，保留原权重，未改动或重新训练。应用本地校验哈希。
- Python、NumPy、Pillow、pillow-heif、OpenCV、psd-tools、attrs、PySide6 Essentials 和 shiboken6 按各自分发条款提供。精确版本和下载哈希见源码包 uv.lock。Windows 版 licenses 目录包含随 Python 及各依赖分发的许可、版权和第三方声明。
- Windows 构建使用 PyInstaller 的目录模式。Qt / PySide6 使用单独的动态库，随应用提供的动态库可替换为兼容版本。[Qt 源码与存档](https://download.qt.io/archive/qt/) · [Qt for Python](https://code.qt.io/cgit/pyside/pyside-setup.git/) · [Python 包索引](https://pypi.org/)。
- Photoshop 为用户单独安装的可选软件，发行包不包含 Adobe 软件或用户照片。Photoshop、Apple、iPhone 等名称属于各自权利人。本项目与这些厂商没有隶属关系。
- 模型文件在源码版的 models 目录，免安装版在 _internal/models 目录。
