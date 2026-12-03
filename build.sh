#!/bin/bash
set -eu

export amd_comgr_DIR=${ROCM_PATH}/lib64/cmake
llvm15_path=${ROCM_PATH}/llvm/lib/clang/15.0.0
llvm17_path=${ROCM_PATH}/llvm/lib/clang/17.0.0
llvm18_path=${ROCM_PATH}/llvm/lib/clang/18

if [ -d "${llvm15_path}" ]; then
    echo "llvm version is 15.0.0"
    llvm_path=${llvm15_path}
fi
if [ -d "${llvm17_path}" ]; then
    echo "llvm version is 17.0.0"
    llvm_path=${llvm17_path}
fi
if [ -d "${llvm18_path}" ]; then
    echo "llvm version is 18"
    llvm_path=${llvm18_path}
fi

src_path=$(dirname "$(realpath $0)")

if [ ! -d "build_" ]; then
    mkdir -p build_
fi

PYTHON_INCLUDE=$(python3 -c "from sysconfig import get_paths; print(get_paths()['include'])")
PYTHON_PLATLIB=$(python3 -c "from sysconfig import get_paths; print(get_paths()['platlib'])")

USE_NVSHMEM=OFF
USE_ROCSHMEM=OFF
BUILD_SHCA=OFF # if set, compile u17 shca, else compile u16 lid for mlx and shca.
BUILD_XSC=OFF  # if set, compile rocshmem for Yunsilicon xscale (MS200s) NIC, which has no RDMA atomics.
BUILD_BNXT=OFF  # if set, compile rocshmem for BNXT NIC, need compile with ROCM_DISABLE_CTX=OFF and ROCM_DISABLE_MULTIQP=OFF.
BUILD_ALL_NIC=OFF  # if set, compile mlx5 + shca(u16 lid) + xsc in one package, select by ROCSHMEM_GDA_PROVIDER at runtime.
ROCM_DISABLE_CTX=OFF
ROCM_DISABLE_MULTIQP=OFF
# 解析命令行参数
for arg in "$@"; do
    case $arg in
        rocshmem)
            USE_ROCSHMEM=ON
            ;;
        nvshmem|dushmem)
            USE_NVSHMEM=ON
            ;;
        BUILD_SHCA=ON)
            BUILD_SHCA=ON
            ;;
        BUILD_XSC=ON)
            BUILD_XSC=ON
            ;;
        BUILD_BNXT=ON)
            BUILD_BNXT=ON
            ;;
        BUILD_ALL_NIC=ON)
            BUILD_ALL_NIC=ON
            ;;
        ROCM_DISABLE_CTX=ON)
            ROCM_DISABLE_CTX=ON
            ;;
        ROCM_DISABLE_MULTIQP=ON)
            ROCM_DISABLE_MULTIQP=ON
            ;;
        *)
            echo "Usage: ./build.sh rocshmem [BUILD_SHCA=ON|BUILD_XSC=ON|BUILD_BNXT=ON|BUILD_ALL_NIC=ON] [ROCM_DISABLE_CTX=ON] [ROCM_DISABLE_MULTIQP=ON] / ./build.sh dushmem"
            exit 1
            ;;
    esac
done

detect_offload_arch() {
    # 支持多个架构，分隔符可以是 ; , 或空格，例如 export DEEPEP_GPU_TARGET="gfx936;gfx938;gfx92a"
    if [ -n "${DEEPEP_GPU_TARGET:-}" ]; then
        local arch user_archs=""
        for arch in $(echo "$DEEPEP_GPU_TARGET" | tr ';,' '  '); do
            if [[ ! "$arch" =~ ^gfx[0-9a-z]+$ ]]; then
                echo "Invalid DEEPEP_GPU_TARGET: '$arch' in '$DEEPEP_GPU_TARGET'" >&2
                return 1
            fi
            # 去重
            [[ " $user_archs " == *" --offload-arch=$arch "* ]] || user_archs="$user_archs --offload-arch=$arch"
        done
        if [ -z "$user_archs" ]; then
            echo "Invalid DEEPEP_GPU_TARGET: '$DEEPEP_GPU_TARGET'" >&2
            return 1
        fi
        echo "${user_archs# }"
        return 0
    fi

    # e.g. export AMDGPU_TARGETS="gfx906;gfx926;gfx928;gfx936;gfx938;gfx92a;gfx946"
    if [ -z "${AMDGPU_TARGETS:-}" ]; then
        return 1
    fi

    supported_archs=$(echo "$AMDGPU_TARGETS" | tr ';' '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | grep -E '^gfx[0-9a-z]+$')
    [ -z "$supported_archs" ] && return 1

    last3_gfx=$(echo "$supported_archs" | tail -n3 | sed 's/^/--offload-arch=/' | tr '\n' ' ')
    current_gfx=$(rocminfo 2>/dev/null | grep -Eo 'gfx[0-9a-z]+' | head -n1)

    if [ -n "$current_gfx" ] && ! echo "$last3_gfx" | grep -qw -- "--offload-arch=$current_gfx"; then
        last3_gfx="$last3_gfx --offload-arch=$current_gfx"
    fi
    echo "$last3_gfx"
}
DETECTED_ARCH=$(detect_offload_arch)
echo "Current $DETECTED_ARCH"

echo "USE_NVSHMEM=$USE_NVSHMEM"
echo "USE_ROCSHMEM=$USE_ROCSHMEM"
echo "BUILD_SHCA=$BUILD_SHCA"
echo "BUILD_XSC=$BUILD_XSC"
echo "BUILD_BNXT=$BUILD_BNXT"
echo "BUILD_ALL_NIC=$BUILD_ALL_NIC"
if [ "$BUILD_ALL_NIC" == "ON" ] && { [ "$BUILD_XSC" == "ON" ] || [ "$BUILD_SHCA" == "ON" ] || [ "$BUILD_BNXT" == "ON" ]; }; then
    echo "BUILD_ALL_NIC=ON cannot be combined with BUILD_XSC=ON / BUILD_SHCA=ON / BUILD_BNXT=ON" >&2
    exit 1
fi
echo "ROCM_DISABLE_CTX=$ROCM_DISABLE_CTX"
echo "ROCM_DISABLE_MULTIQP=$ROCM_DISABLE_MULTIQP"

# -------------------------- With rocSHMEM -------------------------- #
build_rocshmem()
{
    cd third-party/rocshmem/
    git config --global --add safe.directory .
    if [ ! -d "build" ]; then
        mkdir -p build
    fi
    cd build || {
        echo "错误: 无法进入构建目录 '$build_dir'"
        cd "$src_path"
        return 1
    }
    echo "cd third-party/rocshmem/build"
    # 复用 detect_offload_arch 的结果: "--offload-arch=gfxA --offload-arch=gfxB" -> "gfxA;gfxB"
    rocshmem_gpu_targets=$(echo "${DETECTED_ARCH:-}" | grep -Eo 'gfx[0-9a-z]+' | awk '!seen[$0]++' | paste -sd ';')
    rocshmem_target_args=()
    if [ -n "$rocshmem_gpu_targets" ]; then
        echo "rocshmem GPU_TARGETS=$rocshmem_gpu_targets"
        rocshmem_target_args=(
            "-DDEFAULT_GPU_TARGETS=$rocshmem_gpu_targets"
            "-DGPU_TARGETS=$rocshmem_gpu_targets"
        )
    fi
    if [ "$BUILD_ALL_NIC" == "ON" ]; then
        bash ../scripts/build_configs/gda_mlx5_shca_xsc "${rocshmem_target_args[@]}"
        echo "编译MLX+SHCA+XSC rocshmem 成功（运行时用 ROCSHMEM_GDA_PROVIDER 选择）"
    elif [ "$BUILD_XSC" == "ON" ]; then
        bash ../scripts/build_configs/gda_xsc "${rocshmem_target_args[@]}"
        echo "编译XSC rocshmem 成功"
    elif [ "$BUILD_BNXT" == "ON" ]; then
        bash ../scripts/build_configs/gda_bnxt "${rocshmem_target_args[@]}"
        echo "编译BNXT rocshmem 成功"
    elif [ "$BUILD_SHCA" == "ON" ]; then
        bash ../scripts/build_configs/gda_shca "${rocshmem_target_args[@]}"
        echo "编译SHCA rocshmem 成功"
    else
        bash ../scripts/build_configs/gda_mlx5 "${rocshmem_target_args[@]}"
        echo "编译MLX rocshmem 成功"
    fi
    cd "$src_path"
}

if [ "$USE_ROCSHMEM" == "ON" ]; then
    if [ ! -d "third-party/rocshmem/src/" ]; then
        echo "download submodule..."
        git submodule update --init third-party/rocshmem
    fi

    if [ ! -d "third-party/rocshmem_install" ]; then
        mkdir -p third-party/rocshmem_install
    fi

    build_rocshmem
    SHMEM_INSTALL_PREFIX=$(pwd)/third-party/rocshmem_install
    COMPILE_OPTIONS=${COMPILE_OPTIONS:= -fPIC -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1 -O3 -fgpu-rdc -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1014"' -DTORCH_EXTENSION_NAME=deep_ep_cpp -D_GLIBCXX_USE_CXX11_ABI=1 ${DETECTED_ARCH}  -std=c++17 -Wno-return-type}
    if [ "$ROCM_DISABLE_CTX" == "ON" ]; then
        COMPILE_OPTIONS="-DROCM_DISABLE_CTX $COMPILE_OPTIONS"
    fi
    if [ "$ROCM_DISABLE_MULTIQP" == "ON" ]; then
        COMPILE_OPTIONS="-DROCM_DISABLE_MULTIQP $COMPILE_OPTIONS"
    fi
    if [ "$BUILD_XSC" == "ON" ]; then
        # 只编 xsc：MS200s 无 RDMA atomic，normal 模式 head/tail 固定写累计值。
        # BUILD_ALL_NIC 不加该宏：由 Buffer 在 rocSHMEM init 后按实际 provider 决定（见 Buffer::rdma_atomic_set）
        COMPILE_OPTIONS="-DDEEPEP_NO_RDMA_ATOMIC $COMPILE_OPTIONS"
    fi
    SHMEM_LINK_OPTIONS=${SHMEM_LINK_OPTIONS:="-Wl,-rpath,${SHMEM_INSTALL_PREFIX}/lib/ -l:librocshmem.a"}
fi
# -------------------------- rocSHMEM END -------------------------- #
# -------------------------- With duSHMEM -------------------------- #
build_dushmem()
{
    cd third-party/dushmem-hip/
    source env.build.sh
    export CMAKE_PREFIX_PATH=${ROCM_PATH}/lib/cmake/amd_comgr:${ROCM_PATH}/lib64/cmake/amd_comgr:${CMAKE_PREFIX_PATH:-}
    export NVSHMEM_PREFIX=$src_path/third-party/dushmem_install
    if [ ! -d "build" ]; then
        mkdir -p build
    fi
    cd build || {
        echo "错误: 无法进入构建目录 '$build_dir'"
        cd "$src_path"
        return 1
    }
    echo "cd third-party/dushmem-hip/build"
    cmake ../
    make -j64
    make install
    echo "编译dushmem-hip成功"
    cd "$src_path"
}
if [ "$USE_NVSHMEM" == "ON" ]; then
    # if [ ! -d "third-party/dushmem-hip/src/" ]; then
    #     echo "download submodule..."
    #     git submodule update --init third-party/dushmem-hip
    # fi

    # if [ ! -d "third-party/dushmem_install" ]; then
    #     mkdir -p third-party/dushmem_install
    # fi
    # build_dushmem
    # SHMEM_INSTALL_PREFIX=$(pwd)/third-party/dushmem_install
    SHMEM_INSTALL_PREFIX=${ROCM_PATH}/dushmem
    COMPILE_OPTIONS=${COMPILE_OPTIONS:= -fPIC -DFORCE_DUSHMEM_API -DHIP_ENABLE_WARP_SYNC_BUILTINS -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1 -O3 -fgpu-rdc -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1014"' -DTORCH_EXTENSION_NAME=deep_ep_cpp -D_GLIBCXX_USE_CXX11_ABI=1 ${DETECTED_ARCH} -std=c++17 -Wno-return-type}
    SHMEM_LINK_OPTIONS="-Wl,-rpath,${SHMEM_INSTALL_PREFIX}/lib/ -l:libdushmem_device.a -ldushmem_host"
fi
# -------------------------- duSHMEM END -------------------------- #

INCLUDE_PATHS=${INCLUDE_PATHS:=-Icsrc/ -I${SHMEM_INSTALL_PREFIX}/include/ -I/opt/mpi/include -I${PYTHON_PLATLIB}/torch/include -I${PYTHON_PLATLIB}/torch/include/torch/csrc/api/include -I${PYTHON_PLATLIB}/torch/include/TH -I${PYTHON_PLATLIB}/torch/include/THC -I${PYTHON_PLATLIB}/torch/include/THH -I/opt/dtk/include -I${PYTHON_INCLUDE}}

# 定义源文件列表（相对路径）
SOURCES=(
    "csrc/deep_ep.cu"
    "csrc/p2p_internode.cpp"
    "csrc/kernels/runtime.cu"
    "csrc/kernels/layout.cu"
    "csrc/kernels/intranode.cu"
    "csrc/kernels/internode.cu"
    "csrc/kernels/internode_ll.cu"
    "csrc/kernels/internode_ll_develop.cu"
)

# 初始化对象文件列表
OBJECTS=()

# 检查是否需要强制重新编译（如果 shmem 库有更新）
FORCE_REBUILD=true

# 编译每个源文件（并行：机器有大量核，hipcc 每个文件单进程，串行浪费 ~7x）
pids=()
for src in "${SOURCES[@]}"; do
    # 生成对应的 .o 文件名（保留目录结构或扁平化）
    obj="build_/$(basename "${src%.cu}.o")"
    OBJECTS+=("$obj")

    # 检查是否需要重新编译
    if [[ "$FORCE_REBUILD" == true ]] || [[ ! -f "$obj" ]] || [[ "$src" -nt "$obj" ]]; then
        echo "Compiling $src -> $obj"
        hipcc ${INCLUDE_PATHS} -c "$src" -o "$obj" ${COMPILE_OPTIONS} &
        pids+=("$!")
    else
        echo "Skipping $src (up to date)"
    fi
done
for pid in "${pids[@]}"; do
    wait "$pid" || exit 1
done

# 链接阶段
ext_suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
OUTPUT="deep_ep/deep_ep_cpp$ext_suffix"

# 检查是否需要重新链接
need_link=false
if [[ "$FORCE_REBUILD" == true ]] || [[ ! -f "$OUTPUT" ]]; then
    need_link=true
else
    for obj in "${OBJECTS[@]}"; do
        if [[ "$obj" -nt "$OUTPUT" ]]; then
            need_link=true
            break
        fi
    done
fi

if [[ "$need_link" == true ]]; then
    echo "Linking -> $OUTPUT"
    hipcc -Wno-unused-result -Wsign-compare -DNDEBUG -g -fwrapv -O2 -Wall -g -fstack-protector-strong -Wformat -Werror=format-security -g -fwrapv -O2 -shared -Wl,-O1 -Wl,-Bsymbolic-functions "${OBJECTS[@]}" -L${SHMEM_INSTALL_PREFIX}/lib/ -L/opt/mpi/lib -L/opt/dtk/hip/lib -L/usr/lib/x86_64-linux-gnu -lhipblaslt -lamdhip64 -o "$OUTPUT" -Wl,-rpath,/opt/dtk/lib -fgpu-rdc --hip-link ${DETECTED_ARCH} -shared -Wl,-soname,"$(basename "$OUTPUT")" -L"${llvm_path}/include/../lib/linux" -lclang_rt.builtins-x86_64 /opt/dtk/hip/lib/libgalaxyhip.so ${llvm_path}/lib/linux/libclang_rt.builtins-x86_64.a /opt/hyhal/lib/libhsa-runtime64.so -L${PYTHON_PLATLIB}/torch/lib -L/opt/dtk/lib -L/opt/dtk/hip/lib -L/usr/local/lib -lc10 -ltorch -ltorch_cpu -ltorch_python -lamdhip64 -lc10_hip -ltorch_hip -lrocm-core -lrocm_smi64 ${SHMEM_LINK_OPTIONS} -fgpu-rdc --hip-link -lamdhip64 -lhsa-runtime64 -l:libmpi.so -Wl,-rpath,/opt/mpi/lib/ -libverbs
    echo "Successfully built $OUTPUT"
else
    echo "Skipping linking ($OUTPUT is up to date)"
fi

# build whl
echo "Using Python: $(which python3)"
python3 --version
if [ "$USE_NVSHMEM" == "ON" ]; then
    if [ "$BUILD_SHCA" == "ON" ]; then
        python setup.py bdist_wheel --shmem=nv --build_shca
    else
        python setup.py bdist_wheel --shmem=nv
    fi
fi
if [ "$USE_ROCSHMEM" == "ON" ]; then
    if [ "$BUILD_SHCA" == "ON" ]; then
        python setup.py bdist_wheel --shmem=rocm --build_shca
    else
        python setup.py bdist_wheel --shmem=rocm
    fi
fi
echo "✅ Build complete:"
ls -lh dist/
