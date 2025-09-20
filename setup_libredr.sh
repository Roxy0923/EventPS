#!/bin/bash

echo "=== 🚀 LibreDR自动配置脚本 ==="
echo "版本: LibreDR-v0.0.21"
echo "开始时间: $(date)"
echo

# 设置路径
LIBREDR_DIR="/root/cxz/LibreDR"
LIBREDR_TAR="LibreDR-v0.0.21.tar.gz"
EVENTPS_DIR="/root/cxz/EventPS"

echo "=== 第1步: 检查文件 ==="
if [ ! -f "$LIBREDR_DIR/$LIBREDR_TAR" ]; then
    echo "❌ 错误: 找不到 $LIBREDR_DIR/$LIBREDR_TAR"
    echo "请先上传LibreDR-v0.0.21.tar.gz到 $LIBREDR_DIR/"
    exit 1
fi
echo "✅ 找到LibreDR压缩包"

echo "=== 第2步: 解压LibreDR ==="
cd "$LIBREDR_DIR"
tar -xzf "$LIBREDR_TAR"
echo "✅ 解压完成"

echo "=== 第3步: 查找LibreDR目录 ==="
EXTRACTED_DIR=$(find . -maxdepth 1 -type d -name "LibreDR*" | head -1)
if [ -z "$EXTRACTED_DIR" ]; then
    echo "❌ 错误: 找不到解压后的LibreDR目录"
    ls -la
    exit 1
fi
echo "✅ 找到目录: $EXTRACTED_DIR"

echo "=== 第4步: 准备构建环境 ==="
cd "$EXTRACTED_DIR"
echo "当前目录: $(pwd)"
echo "目录内容:"
ls -la

echo "=== 第5步: 检查构建依赖 ==="
# 检查Rust
if ! command -v cargo &> /dev/null; then
    echo "❌ 错误: 需要Rust环境"
    exit 1
fi
echo "✅ Rust环境正常"

# 检查CMake（如果需要）
if command -v cmake &> /dev/null; then
    echo "✅ CMake可用"
else
    echo "⚠️  CMake不可用，可能需要安装"
fi

echo "=== 第6步: 构建LibreDR服务器 ==="
if [ -f "Cargo.toml" ]; then
    echo "使用Rust构建..."
    cargo build --release
    BUILD_STATUS=$?
else
    echo "⚠️  未找到Cargo.toml，检查其他构建方式..."
    if [ -f "CMakeLists.txt" ]; then
        echo "使用CMake构建..."
        mkdir -p build
        cd build
        cmake ..
        make -j$(nproc)
        BUILD_STATUS=$?
    else
        echo "❌ 错误: 找不到构建配置文件"
        exit 1
    fi
fi

if [ $BUILD_STATUS -eq 0 ]; then
    echo "✅ LibreDR构建成功"
else
    echo "❌ LibreDR构建失败"
    exit 1
fi

echo "=== 第7步: 启动LibreDR服务器 ==="
echo "准备启动LibreDR服务器..."
echo "Socket路径: /tmp/libredr_client.sock"

# 查找可执行文件
SERVER_BIN=$(find . -name "*server*" -type f -executable | head -1)
if [ -z "$SERVER_BIN" ]; then
    echo "⚠️  未找到server可执行文件，列出所有可执行文件:"
    find . -type f -executable -ls
else
    echo "找到服务器: $SERVER_BIN"
fi

echo "=== 第8步: 重新构建EventPS ==="
cd "$EVENTPS_DIR"
echo "重新构建EventPS支持LibreDR..."
cargo build --release --features loader_render

echo "=== 🎉 LibreDR配置完成 ==="
echo "下一步: 手动启动LibreDR服务器并运行评测"
echo "结束时间: $(date)"